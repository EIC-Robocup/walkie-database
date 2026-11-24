"""The node in memory mode merges arrays into objects, stores them and draws them."""

import json
import time
import uuid

import numpy as np
import pytest
from memory_helpers import MAP, call_service, camera_transform, detection, memory_node, memory_store, observation
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from seed_helpers import write_map_folder
from sensor_msgs.msg import PointCloud2
from std_msgs.msg import String
from test_object_memory_fusion import blob, embedding_near, unit
from visualization_msgs.msg import Marker, MarkerArray
from walkie_database.maps import MapGateError
from walkie_database_msgs.msg import ModelVector, ObjectQuery, OperationStatus
from walkie_database_msgs.srv import FindObjects, GetObject, GetStoreStatus, SearchObjects, SetObjectState

MODEL = "clip_vit_b16"


@pytest.fixture
def folder(tmp_path):
    return write_map_folder(tmp_path / "map")


@pytest.fixture
def store(tmp_path, folder):
    return memory_store(tmp_path, folder)


@pytest.fixture
def node(ros, store, folder):
    node = memory_node(store, folder, confirm_views=2)
    yield node
    node.destroy_node()


@pytest.fixture
def cup_vector():
    return unit(np.random.default_rng(42).normal(size=512))


def wall_now(node) -> float:
    return node.get_clock().now().nanoseconds / 1e9


def cup_array(node, stamp, vector, seed, center=(0.1, 0.2, 1.0)):
    """An array with one cup at *center* in the camera's frame, by default 1 m in front of it.

    The camera sits at (1, 2, 0.5) in the map, turned as the map is.
    """
    built = observation(stamp, [])
    built.detections = [
        detection(built.header, label="cup",
                  points=blob(center, (0.08, 0.08, 0.1), count=200, seed=seed),
                  embedding_model=MODEL, embedding=embedding_near(vector, seed).astype(np.float32).tolist())
    ]
    return built


def feed(node, vector, views=2):
    for seed in range(views):
        stamp = wall_now(node)
        node._frames.buffer.set_transform(camera_transform(stamp), "test")
        node._on_objects(cup_array(node, stamp, vector, seed))
    node._maintain_objects()


def test_arrays_with_tf_become_a_stored_object_that_search_finds(node, cup_vector):
    feed(node, cup_vector)

    # The test seed's measured anchor is in the store too, so ask for movable objects.
    request = SearchObjects.Request(
        query=ObjectQuery(layer="movable"), use_embedding=True,
        vector=ModelVector(model=MODEL, embedding=cup_vector.astype(np.float32).tolist()), max_results=5,
    )
    response = node.search_objects(request, SearchObjects.Response())
    assert response.status.code == OperationStatus.OK
    [match] = response.matches
    cup = match.object
    assert cup.labels[0] == "cup"
    assert cup.geometry_valid
    position = cup.pose.pose.position
    assert (position.x, position.y, position.z) == pytest.approx((1.1, 2.2, 1.5), abs=0.03)
    assert cup.pose.header.frame_id == MAP


def merged(node):
    """The tracks the memory made, without the seed's fixed anchors."""
    return [t for t in node._memory.tracks if not t.fixed]


def test_an_array_with_no_transform_is_counted_and_not_merged(node, cup_vector):
    node._on_objects(cup_array(node, wall_now(node), cup_vector, 0))
    assert node.tf_misses == 1
    assert merged(node) == []


@pytest.mark.parametrize("thickness", [-0.1, float("nan"), float("inf")])
def test_a_slab_thickness_out_of_range_stops_the_start(ros, store, folder, thickness):
    with pytest.raises(MapGateError, match="slab_thickness must be finite and at least 0"):
        memory_node(store, folder, slab_thickness=thickness)


def test_a_negative_recent_views_stops_the_start(ros, store, folder):
    with pytest.raises(MapGateError, match="recent_views must be at least 0"):
        memory_node(store, folder, recent_views=-1)


def test_recent_views_zero_starts_the_memory_with_whole_cloud_boxes(ros, store, folder):
    node = memory_node(store, folder, recent_views=0)
    try:
        assert node._memory.config.recent_views == 0
    finally:
        node.destroy_node()


def test_one_view_is_not_enough_to_store_an_object(node, cup_vector):
    feed(node, cup_vector, views=1)
    [track] = merged(node)
    assert track.object_id is None
    response = node.get_store_status(GetStoreStatus.Request(), GetStoreStatus.Response())
    assert response.ingest_enabled


def test_markers_and_cloud_reach_a_late_subscriber(node, cup_vector):
    feed(node, cup_vector)
    helper = Node("object_markers_listener")
    latched = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                         durability=DurabilityPolicy.TRANSIENT_LOCAL)
    got = {}
    helper.create_subscription(MarkerArray, "/walkie_database/objects/markers",
                               lambda m: got.setdefault("markers", m), latched)
    helper.create_subscription(PointCloud2, "/walkie_database/objects/cloud",
                               lambda m: got.setdefault("cloud", m), latched)
    executor = SingleThreadedExecutor()
    executor.add_node(helper)
    executor.add_node(node)
    try:
        deadline = time.monotonic() + 10.0
        while len(got) < 2 and time.monotonic() < deadline:
            executor.spin_once(timeout_sec=0.05)
    finally:
        executor.remove_node(node)
        executor.shutdown()
        helper.destroy_node()

    [cup_id] = [t.object_id for t in merged(node)]
    markers = got["markers"].markers
    assert markers[0].action == Marker.DELETEALL
    [box] = [m for m in markers if m.ns == "objects" and m.id == cup_id]
    [text] = [m for m in markers if m.ns == "labels" and m.id == cup_id]
    assert box.header.frame_id == MAP and box.type == Marker.CUBE
    assert text.text.startswith(f"#{cup_id} cup")
    cloud = got["cloud"]
    assert cloud.header.frame_id == MAP and cloud.width > 0
    assert [f.name for f in cloud.fields] == ["x", "y", "z", "rgb", "object_id"]


def test_a_restarted_node_keeps_merging_into_the_same_object(ros, store, folder, cup_vector):
    first = memory_node(store, folder, confirm_views=2)
    try:
        feed(first, cup_vector)
        [object_id] = [t.object_id for t in merged(first)]
    finally:
        first.destroy_node()
    second = memory_node(store, folder, confirm_views=2)
    try:
        assert [t.object_id for t in merged(second)] == [object_id]
        feed(second, cup_vector, views=1)
        [track] = merged(second)
        assert (track.object_id, track.n_detections) == (object_id, 3)
    finally:
        second.destroy_node()


# SetObjectState ---------------------------------------------------------------

HAND = "openarm_right_hand_tcp"
OTHER_HAND = "openarm_left_hand_tcp"
OK = OperationStatus.OK


def stored_cup(node, vector) -> int:
    feed(node, vector)
    [track] = merged(node)
    return track.object_id


def read_object(node, object_id):
    response = node.get_object(GetObject.Request(object_id=object_id), GetObject.Response())
    assert response.status.code == OK, response.status.message
    return response.object


def state_request(node, object_id, operation, *, hand=HAND, revision=None, request_id=None, map_id="",
                  has_pose=False):
    """A request as the agent sends it: the revision from GetObject, a fresh request id."""
    if revision is None:
        revision = read_object(node, object_id).revision
    return SetObjectState.Request(
        request_id=request_id or uuid.uuid4().hex, task_id="", cause="walkie-agent", map_id=map_id,
        object_id=object_id, expected_revision=revision, operation=operation, gripper_frame=hand,
        has_pose=has_pose,
    )


def change_state(node, object_id, operation, **fields):
    return node.set_object_state(state_request(node, object_id, operation, **fields), SetObjectState.Response())


def search_ids(node, *states):
    request = SearchObjects.Request(query=ObjectQuery(states=list(states), layer="movable"), text="")
    response = node.search_objects(request, SearchObjects.Response())
    assert response.status.code == OK, response.status.message
    return [match.object.id for match in response.matches]


def test_a_grasp_answers_the_held_object_and_search_finds_it_held_at_once(node, cup_vector):
    cup_id = stored_cup(node, cup_vector)
    revision = read_object(node, cup_id).revision

    response = call_service(node, SetObjectState, "set_object_state",
                            state_request(node, cup_id, "grasp_succeeded"))

    assert response.status.code == OK, response.status.message
    held = response.object
    assert (held.id, held.state, held.revision, held.geometry_valid) == (cup_id, "held", revision + 1, False)
    assert search_ids(node, "held") == [cup_id]
    assert search_ids(node, "present") == []
    found = node.find_objects(FindObjects.Request(label="cup"), FindObjects.Response())
    assert found.success and found.objects == []
    [track] = merged(node)
    assert (track.state, track.gripper_frame) == ("held", HAND)


def test_each_operation_moves_the_object_on_and_a_hand_over_takes_it_out_of_the_memory(node, cup_vector):
    cup_id = stored_cup(node, cup_vector)
    for operation, state in (("grasp_succeeded", "held"), ("grip_lost", "missing"),
                             ("grasp_succeeded", "held"), ("place_succeeded", "missing"),
                             ("grasp_succeeded", "held"), ("hand_over_succeeded", "handed_over")):
        response = change_state(node, cup_id, operation)
        assert (response.status.code, response.object.state) == (OK, state), (operation, response.status.message)
    assert read_object(node, cup_id).state == "handed_over"
    assert search_ids(node) == []
    assert merged(node) == []
    # A save after all that keeps the state the service set.
    node._maintain_objects()
    assert read_object(node, cup_id).state == "handed_over"


def test_another_hand_is_invalid_and_the_object_stays_held(node, cup_vector):
    cup_id = stored_cup(node, cup_vector)
    change_state(node, cup_id, "grasp_succeeded")
    for operation in ("grip_lost", "place_succeeded", "hand_over_succeeded"):
        response = change_state(node, cup_id, operation, hand=OTHER_HAND)
        assert response.status.code == OperationStatus.INVALID, operation
    held = read_object(node, cup_id)
    assert held.state == "held"
    assert search_ids(node, "held") == [cup_id]


@pytest.mark.parametrize("hand", ["", "base_link"])
def test_a_grasp_needs_one_of_the_gripper_frames(node, cup_vector, hand):
    cup_id = stored_cup(node, cup_vector)
    assert change_state(node, cup_id, "grasp_succeeded", hand=hand).status.code == OperationStatus.INVALID
    assert read_object(node, cup_id).state == "present"


@pytest.mark.parametrize(("operation", "has_pose"), [
    ("begin_grasp", False), ("grasp_failed", False), ("prepare_place", False), ("place_succeeded", True),
])
def test_what_it_does_not_do_yet_is_unsupported(node, cup_vector, operation, has_pose):
    cup_id = stored_cup(node, cup_vector)
    change_state(node, cup_id, "grasp_succeeded")
    response = change_state(node, cup_id, operation, has_pose=has_pose)
    assert response.status.code == OperationStatus.UNSUPPORTED
    assert read_object(node, cup_id).state == "held"


def test_an_unknown_object_another_map_and_a_stale_revision_change_nothing(node, cup_vector):
    cup_id = stored_cup(node, cup_vector)
    revision = read_object(node, cup_id).revision
    assert change_state(node, 999_999, "grasp_succeeded", revision=1).status.code == OperationStatus.NOT_FOUND
    assert change_state(node, cup_id, "grasp_succeeded", map_id="another-map").status.code == (
        OperationStatus.WRONG_MAP)
    stale = change_state(node, cup_id, "grasp_succeeded", revision=revision - 1)
    assert stale.status.code == OperationStatus.CONFLICT
    assert (read_object(node, cup_id).state, read_object(node, cup_id).revision) == ("present", revision)


def test_a_retry_answers_ok_and_a_reused_request_id_is_a_conflict(node, cup_vector):
    cup_id = stored_cup(node, cup_vector)
    request = state_request(node, cup_id, "grasp_succeeded", request_id="grasp-1")
    first = node.set_object_state(request, SetObjectState.Response())
    again = node.set_object_state(request, SetObjectState.Response())
    assert (again.status.code, again.object.state, again.object.revision) == (
        OK, "held", first.object.revision)
    other = change_state(node, cup_id, "grip_lost", request_id="grasp-1")
    assert other.status.code == OperationStatus.CONFLICT
    assert read_object(node, cup_id).state == "held"


def latest(node, topics):
    """The latched message on each of *topics*, a map of topic name to type."""
    helper = Node("object_state_listener")
    qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL)
    got = {}
    for name, message_type in topics.items():
        helper.create_subscription(message_type, name, lambda m, name=name: got.__setitem__(name, m), qos)
    executor = SingleThreadedExecutor()
    executor.add_node(helper)
    executor.add_node(node)
    try:
        deadline = time.monotonic() + 10.0
        while len(got) < len(topics) and time.monotonic() < deadline:
            executor.spin_once(timeout_sec=0.05)
    finally:
        executor.remove_node(node)
        executor.shutdown()
        helper.destroy_node()
    return got


def test_a_state_change_publishes_the_markers_cloud_and_snapshot_at_once(node, cup_vector):
    cup_id = stored_cup(node, cup_vector)
    assert change_state(node, cup_id, "grasp_succeeded").status.code == OK
    got = latest(node, {"/walkie_database/objects/markers": MarkerArray,
                        "/walkie_database/objects/cloud": PointCloud2,
                        "/walkie_database/objects/snapshot": String})
    assert [m for m in got["/walkie_database/objects/markers"].markers if m.id == cup_id] == []
    assert got["/walkie_database/objects/cloud"].width == 0  # the cup had the only points
    snapshot = json.loads(got["/walkie_database/objects/snapshot"].data)
    assert snapshot["sequence"] == 1
    [cup] = [o for o in snapshot["objects"] if o["id"] == cup_id]
    assert (cup["state"], cup["geometry_valid"]) == ("held", False)


def test_a_held_cup_takes_its_detections_near_the_hand_and_without_the_hands_transform_it_does_not(
    node, cup_vector
):
    cup_id = stored_cup(node, cup_vector)
    [cup] = merged(node)
    box = cup.box
    assert change_state(node, cup_id, "grasp_succeeded").status.code == OK
    # Lifted 0.1 m: (1.1, 2.2, 1.6) in the map, with the hand 0.05 m above it.
    stamp = wall_now(node)
    node._frames.buffer.set_transform(camera_transform(stamp), "test")
    node._frames.buffer.set_transform(camera_transform(stamp, (1.1, 2.2, 1.65), child=HAND), "test")
    node._on_objects(cup_array(node, stamp, cup_vector, seed=5, center=(0.1, 0.2, 1.1)))
    node._maintain_objects()

    assert len(merged(node)) == 1 and merged(node)[0] is cup
    assert (cup.state, cup.n_detections, cup.box) == ("held", 3, box)
    assert read_object(node, cup_id).state == "held"
    assert search_ids(node, "present") == []

    # At a stamp with no transform of the hand, the cup in the hand is a new object.
    later = wall_now(node)
    node._frames.buffer.set_transform(camera_transform(later), "test")
    node._on_objects(cup_array(node, later, cup_vector, seed=6, center=(0.1, 0.2, 1.1)))
    assert cup.n_detections == 3 and len(merged(node)) == 2


def test_a_blank_gripper_frame_parameter_stops_the_start(ros, store, folder):
    with pytest.raises(MapGateError, match="gripper_frames"):
        memory_node(store, folder, gripper_frames=[HAND, " "])


def test_the_gripper_frames_parameter_names_the_hands_a_grasp_may_name(ros, store, folder, cup_vector):
    node = memory_node(store, folder, confirm_views=2, gripper_frames=["tool0"])
    try:
        cup_id = stored_cup(node, cup_vector)
        assert change_state(node, cup_id, "grasp_succeeded").status.code == OperationStatus.INVALID
        assert change_state(node, cup_id, "grasp_succeeded", hand="tool0").status.code == OK
    finally:
        node.destroy_node()


# Missing from view -------------------------------------------------------------


def empty_array(node):
    """An array that shows nothing, from the camera that saw the cup."""
    stamp = wall_now(node)
    node._frames.buffer.set_transform(camera_transform(stamp), "test")
    node._on_objects(observation(stamp, []))


def test_empty_arrays_turn_a_cup_no_longer_there_missing_and_two_sightings_bring_it_back(
    ros, store, folder, cup_vector
):
    # missing_min_s 0, so that the test need not wait 2 s of wall time.
    node = memory_node(store, folder, confirm_views=2, missing_min_s=0.0)
    try:
        assert node._memory.config.missing_min_s == 0.0
        cup_id = stored_cup(node, cup_vector)
        [cup] = merged(node)
        for _ in range(4):
            empty_array(node)
        assert cup.state == "present"
        empty_array(node)
        assert (cup.state, cup.p_exist) == ("missing", 0.1)

        node._maintain_objects()
        missing = read_object(node, cup_id)
        assert (missing.state, missing.geometry_valid) == ("missing", True)
        assert search_ids(node, "present") == []

        for seed in (7, 8):
            stamp = wall_now(node)
            node._frames.buffer.set_transform(camera_transform(stamp), "test")
            node._on_objects(cup_array(node, stamp, cup_vector, seed))
        node._maintain_objects()
        assert len(merged(node)) == 1 and merged(node)[0] is cup
        assert read_object(node, cup_id).state == "present"
        assert search_ids(node, "present") == [cup_id]
    finally:
        node.destroy_node()


def test_an_empty_array_with_no_transform_is_counted(node):
    node._on_objects(observation(wall_now(node), []))
    assert node.tf_misses == 1


def test_only_an_array_with_detections_waits_for_the_cameras_transform(node, monkeypatch):
    """An empty array that TF has not caught up with costs one clear view, so the executor does not wait for it."""
    buffer = node._frames.buffer
    waits = []
    original = buffer.lookup_transform

    def recording(target, source, time, timeout=None):
        if source == "head_camera_optical":
            waits.append(timeout.nanoseconds / 1e9)
        return original(target, source, time, timeout)

    monkeypatch.setattr(buffer, "lookup_transform", recording)
    node._on_objects(observation(wall_now(node), []))
    assert (waits, node.tf_misses) == ([0.0], 1)
    node._on_objects(observation(wall_now(node), [np.full((40, 3), 0.5)]))
    assert (waits, node.tf_misses) == ([0.0, 0.05], 2)


@pytest.mark.parametrize(("parameters", "match"), [
    ({"missing_views": 0}, "missing_views and revive_views must be at least 1"),
    ({"revive_views": 0}, "missing_views and revive_views must be at least 1"),
    ({"missing_min_s": -1.0}, "missing_min_s must be finite and at least 0"),
    ({"min_clear_range_m": 0.0}, "min_clear_range_m must be above 0"),
    ({"min_clear_range_m": 3.0}, "min_clear_range_m must be above 0"),
    ({"max_clear_range_m": float("inf")}, "min_clear_range_m must be above 0"),
    ({"frustum_margin_px": -1}, "frustum_margin_px and hand_occlusion_px must be at least 0"),
    ({"hand_occlusion_px": -1}, "frustum_margin_px and hand_occlusion_px must be at least 0"),
    ({"max_camera_speed_mps": -0.1}, "seen_from_radius_m must be finite and at least 0"),
    ({"max_camera_turn_radps": float("inf")}, "seen_from_radius_m must be finite and at least 0"),
    ({"seen_from_radius_m": float("nan")}, "seen_from_radius_m must be finite and at least 0"),
])
def test_a_missing_from_view_parameter_out_of_range_stops_the_start(ros, store, folder, parameters, match):
    with pytest.raises(MapGateError, match=match):
        memory_node(store, folder, **parameters)


def test_the_missing_from_view_parameters_reach_the_memory(ros, store, folder):
    values = {"missing_views": 7, "missing_min_s": 3.5, "revive_views": 3, "min_clear_range_m": 0.5,
              "max_clear_range_m": 1.8, "frustum_margin_px": 20, "hand_occlusion_px": 60,
              "max_camera_speed_mps": 0.05, "max_camera_turn_radps": 0.1, "seen_from_radius_m": 0.5}
    node = memory_node(store, folder, **values)
    try:
        assert {name: getattr(node._memory.config, name) for name in values} == values
    finally:
        node.destroy_node()
