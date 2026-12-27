"""The object memory's merge rules, with no ROS and no store."""

import math

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from walkie_database.object_memory.fusion import (
    ANCHOR,
    HANDED_OVER,
    HELD,
    MISSING,
    MOVABLE,
    PRESENT,
    Box,
    CameraView,
    ImageBox,
    MapDetection,
    MergeConfig,
    ObjectMemory,
    StateChange,
    Track,
    View,
    largest_cluster,
    surface_height,
    upright_box,
    voxel_downsample,
)

MODEL = "clip_vit_b16"


def blob(center, size, count=400, seed=0) -> np.ndarray:
    """Points spread evenly through a box."""
    rng = np.random.default_rng(seed)
    return np.asarray(center) + (rng.random((count, 3)) - 0.5) * np.asarray(size)


def unit(vector) -> np.ndarray:
    vector = np.asarray(vector, dtype=np.float64)
    return vector / np.linalg.norm(vector)


def embedding_near(base, seed, spread=0.2) -> np.ndarray:
    """A unit vector close to *base*: another view of the same thing."""
    rng = np.random.default_rng(seed)
    return unit(base + spread * unit(rng.normal(size=base.size)))


def seen(points, label="cup", stamp=1.0, embedding=None, score=0.9, camera=None) -> MapDetection:
    return MapDetection(
        label=label, score=score, points=points, stamp=stamp, view_quality=0.5,
        model=MODEL if embedding is not None else "", embedding=embedding, camera_position=camera,
    )


@pytest.fixture
def cup_vector():
    return unit(np.random.default_rng(42).normal(size=512))


# Building blocks ---------------------------------------------------------------


def test_downsampling_keeps_one_mean_point_per_voxel():
    points = np.array([[0.001, 0.001, 0.001], [0.003, 0.002, 0.004], [0.5, 0.5, 0.5]])
    kept = voxel_downsample(points, 0.025)
    assert len(kept) == 2
    assert np.allclose(sorted(kept[:, 0]), [0.002, 0.5])


def test_the_box_follows_the_main_horizontal_direction():
    yaw = math.radians(30)
    rng = np.random.default_rng(1)
    local = (rng.random((2000, 3)) - 0.5) * [1.2, 0.4, 0.1]
    c, s = math.cos(yaw), math.sin(yaw)
    points = np.column_stack(
        (c * local[:, 0] - s * local[:, 1] + 2.0, s * local[:, 0] + c * local[:, 1] - 1.0, local[:, 2] + 0.7)
    )
    box = upright_box(points, percentile=0.0, minimum=0.01)
    assert box.yaw == pytest.approx(yaw, abs=0.03)
    assert box.size == pytest.approx((1.2, 0.4, 0.1), abs=0.03)
    assert box.center == pytest.approx((2.0, -1.0, 0.7), abs=0.02)


def test_a_box_with_few_points_is_aligned_with_the_map_and_never_flat():
    box = upright_box(np.array([[1.0, 1.0, 1.0]]), percentile=2.0, minimum=0.025)
    assert box.yaw == 0.0
    assert box.size == (0.025, 0.025, 0.025)


def test_the_largest_cluster_drops_stray_points():
    cup = blob((1.0, 1.0, 0.8), (0.08, 0.08, 0.1), count=300)
    stray = blob((1.6, 1.0, 0.8), (0.02, 0.02, 0.02), count=12, seed=3)
    kept = largest_cluster(np.vstack((cup, stray)), eps=0.08, min_points=8)
    assert len(kept) == len(cup)


def test_a_box_knows_which_points_it_holds():
    box = Box((0.0, 0.0, 0.5), (2.0, 1.0, 1.0), yaw=math.pi / 2)
    inside = box.contains(np.array([[0.0, 0.9, 0.5], [0.9, 0.0, 0.5]]))
    assert inside.tolist() == [True, False]


# Matching ----------------------------------------------------------------------


def test_two_views_of_one_cup_make_one_object(cup_vector):
    memory = ObjectMemory()
    memory.add([seen(blob((1.0, 1.0, 0.8), (0.08, 0.08, 0.1)), embedding=embedding_near(cup_vector, 1))])
    memory.add([seen(blob((1.01, 1.0, 0.8), (0.08, 0.08, 0.1), seed=5), stamp=2.0,
                     embedding=embedding_near(cup_vector, 2))])
    [track] = memory.tracks
    assert track.n_detections == 2
    assert track.n_views == 2


def test_two_cups_apart_stay_two_objects(cup_vector):
    memory = ObjectMemory()
    memory.add([seen(blob((1.0, 1.0, 0.8), (0.08, 0.08, 0.1)), embedding=embedding_near(cup_vector, 1))])
    memory.add([seen(blob((1.3, 1.0, 0.8), (0.08, 0.08, 0.1), seed=5), stamp=2.0,
                     embedding=embedding_near(cup_vector, 2))])
    assert len(memory.tracks) == 2


def test_without_embeddings_a_small_object_named_otherwise_joins_where_it_overlaps():
    memory = ObjectMemory()
    memory.add([seen(blob((1.0, 1.0, 0.8), (0.08, 0.08, 0.1)), label="cup")])
    memory.add([seen(blob((1.0, 1.0, 0.8), (0.08, 0.08, 0.1), seed=5), label="bowl", stamp=2.0)])
    memory.add([seen(blob((1.0, 1.0, 0.8), (0.08, 0.08, 0.1), seed=6), label="cup", stamp=3.0)])
    [track] = memory.tracks
    assert track.labels == {"cup": 2, "bowl": 1}


def test_without_embeddings_another_label_needs_more_overlap_than_the_same_label():
    """A view 0.15 m off overlaps the cup a little: enough for a cup, not for a bowl."""
    cup = blob((1.0, 1.0, 0.8), (0.08, 0.08, 0.1))
    beside = blob((1.15, 1.0, 0.8), (0.08, 0.08, 0.1), seed=5)
    named_alike, named_otherwise = ObjectMemory(), ObjectMemory()
    for memory, label in ((named_alike, "cup"), (named_otherwise, "bowl")):
        memory.add([seen(cup, label="cup")])
        memory.add([seen(beside, label=label, stamp=2.0)])
    assert len(named_alike.tracks) == 1
    assert len(named_otherwise.tracks) == 2


def test_with_no_other_label_similarity_only_the_same_label_joins():
    memory = ObjectMemory(MergeConfig(other_label_similarity=0.0))
    memory.add([seen(blob((1.0, 1.0, 0.8), (0.08, 0.08, 0.1)), label="cup")])
    memory.add([seen(blob((1.0, 1.0, 0.8), (0.08, 0.08, 0.1), seed=5), label="bowl", stamp=2.0)])
    assert sorted(t.label for t in memory.tracks) == ["bowl", "cup"]


def test_an_anchor_answers_only_to_its_main_label():
    """A table once seen as a chair must not pull in the stool against it."""
    table = Track(key=1, layer=ANCHOR, points=voxel_downsample(blob((1.0, 0.0, 0.75), (1.0, 0.8, 0.03), 800), 0.025),
                  labels={"table": 3, "chair": 1}, first_seen=1.0, last_seen=1.0)
    memory = ObjectMemory(tracks=[table])
    # The stool's mask takes in a strip of the table's edge, as YOLOE masks do.
    stool = blob((1.0, 0.55, 0.45), (0.3, 0.3, 0.1), count=400, seed=3)
    edge = blob((1.0, 0.42, 0.74), (0.3, 0.05, 0.02), count=100, seed=4)
    memory.add([seen(np.vstack((stool, edge)), label="chair", stamp=2.0)])
    assert sorted((t.label, t.n_detections) for t in memory.tracks) == [("chair", 1), ("table", 0)]
    memory.add([seen(blob((1.2, 0.0, 0.75), (0.6, 0.6, 0.03), 400, seed=6), label="table", stamp=3.0)])
    assert table.n_detections == 1


def test_parts_of_the_building_are_dropped():
    memory = ObjectMemory()
    memory.add([seen(blob((1.0, 1.0, 1.2), (2.0, 0.05, 2.4), count=800), label="wall")])
    assert memory.tracks == []


def test_an_alike_embedding_lets_another_label_join_and_the_majority_names_it(cup_vector):
    memory = ObjectMemory()
    for stamp, label in ((1.0, "cup"), (2.0, "bowl"), (3.0, "cup")):
        points = blob((1.0, 1.0, 0.8), (0.08, 0.08, 0.1), seed=int(stamp))
        memory.add([seen(points, label=label, stamp=stamp, embedding=embedding_near(cup_vector, int(stamp)))])
    [track] = memory.tracks
    assert track.labels == {"cup": 2, "bowl": 1}
    assert track.label == "cup"


def test_a_cup_in_a_shelf_never_joins_the_shelf(cup_vector):
    """The cup lies inside the shelf's box. Only the layers keep them apart."""
    memory = ObjectMemory()
    shelf_vector = embedding_near(cup_vector, 9, spread=0.5)
    shelf = np.vstack([blob((2.0, 0.0, z), (0.8, 0.4, 0.02), count=300, seed=int(z * 10)) for z in (0.3, 0.7, 1.1)])
    memory.add([seen(shelf, label="shelf", embedding=shelf_vector)])
    memory.add([seen(blob((2.0, 0.0, 0.76), (0.06, 0.06, 0.1)), label="cup", stamp=2.0, embedding=cup_vector)])
    assert sorted((t.label, t.layer) for t in memory.tracks) == [("cup", MOVABLE), ("shelf", ANCHOR)]


def test_partial_views_of_a_table_join():
    memory = ObjectMemory()
    memory.add([seen(blob((1.0, 0.0, 0.75), (1.0, 0.8, 0.03), count=800), label="table")])
    memory.add([seen(blob((1.6, 0.0, 0.75), (1.0, 0.8, 0.03), count=800, seed=2), label="table", stamp=2.0)])
    [table] = memory.tracks
    assert table.layer == ANCHOR
    assert table.n_views == 2


def test_two_detections_in_one_array_are_one_view():
    memory = ObjectMemory()
    points = blob((1.0, 1.0, 0.8), (0.08, 0.08, 0.1))
    memory.add([seen(points, label="cup"), seen(points, label="cup")])
    [track] = memory.tracks
    assert (track.n_detections, track.n_views) == (2, 1)


# Upkeep ------------------------------------------------------------------------


def test_a_track_is_confirmed_after_enough_views():
    memory = ObjectMemory(MergeConfig(confirm_views=3))
    for stamp in (1.0, 2.0):
        memory.add([seen(blob((1.0, 1.0, 0.8), (0.08, 0.08, 0.1), seed=int(stamp)), stamp=stamp)])
    assert memory.confirmed() == []
    memory.add([seen(blob((1.0, 1.0, 0.8), (0.08, 0.08, 0.1), seed=3), stamp=3.0)])
    assert len(memory.confirmed()) == 1


def test_an_unconfirmed_ghost_is_dropped_and_a_confirmed_object_is_kept():
    memory = ObjectMemory(MergeConfig(confirm_views=2, ghost_age_s=10.0))
    memory.add([seen(blob((5.0, 5.0, 0.8), (0.08, 0.08, 0.1)), stamp=1.0)])
    for stamp in (1.0, 2.0):
        memory.add([seen(blob((1.0, 1.0, 0.8), (0.08, 0.08, 0.1), seed=int(stamp)), stamp=stamp)])
    result = memory.maintain(now=12.0)
    assert result.dropped == 1
    [kept] = memory.tracks
    assert kept.box.center == pytest.approx((1.0, 1.0, 0.8), abs=0.02)


def test_an_anchors_top_surface_lies_under_the_things_on_it():
    table = blob((1.0, 0.0, 0.75), (1.0, 0.8, 0.01), count=4000)
    bottle = blob((1.2, 0.1, 0.86), (0.07, 0.07, 0.22), count=600, seed=2)
    memory = ObjectMemory()
    memory.add([seen(np.vstack((table, bottle)), label="table")])
    memory.maintain(now=1.0)
    [track] = memory.tracks
    assert track.box.top > 0.85
    assert track.surface_z == pytest.approx(0.75, abs=0.01)


def test_the_surface_of_a_flat_anchor_is_its_only_layer():
    """All points in one or two height bins: no neighbours to count."""
    assert surface_height(np.array([[0.0, 0.0, 0.4]]), bin_size=0.02, min_share=0.3) == pytest.approx(0.4)
    two = np.array([[0.0, 0.0, 0.40], [0.1, 0.0, 0.425], [0.2, 0.0, 0.425]])
    assert surface_height(two, bin_size=0.02, min_share=0.3) == pytest.approx(0.425)
    assert surface_height(np.zeros((0, 3)), bin_size=0.02, min_share=0.3) is None


def test_a_movable_tracks_surface_is_not_measured():
    memory = ObjectMemory()
    memory.add([seen(blob((1.0, 1.0, 0.8), (0.08, 0.08, 0.1)))])
    memory.maintain(now=1.0)
    [track] = memory.tracks
    assert track.surface_z is None


def test_upkeep_boxes_a_changed_track():
    memory = ObjectMemory()
    memory.add([seen(blob((1.0, 1.0, 0.8), (0.3, 0.1, 0.2), count=2000))])
    memory.maintain(now=1.0)
    [track] = memory.tracks
    assert sorted(track.box.size[:2]) == pytest.approx([0.1, 0.3], abs=0.03)
    assert track.box.size[2] == pytest.approx(0.2, abs=0.03)


# A movable object's box ------------------------------------------------------------

CAMERA = (0.4, -0.1, 1.2)
HERE = (1.8, -1.3, 0.9)
# Detections a second apart that show a moved bottle at its new place for settle_s,
# after which its cloud forgets the place it left.
SETTLED = int(MergeConfig().settle_s) + 1


def bottle(center, seed=0) -> np.ndarray:
    return blob(center, (0.07, 0.07, 0.2), count=300, seed=seed)


def watch(memory, centers, *, camera=CAMERA, start=1.0):
    """One detection of a bottle at each centre, a second apart, from one camera."""
    for i, center in enumerate(centers):
        memory.add([seen(bottle(center, seed=int(start) + i), label="bottle", stamp=start + i, camera=camera)])
    return start + len(centers)


def box_of(memory) -> Box:
    memory.maintain(now=max(t.last_seen for t in memory.tracks))
    [track] = memory.tracks
    return track.box


def views(center, stamps, camera=CAMERA) -> list[View]:
    """A movable track's recent views of a bottle at *center*, one per stamp."""
    downsampled = [voxel_downsample(bottle(center, seed=int(s)), 0.025) for s in stamps]
    return [View(s, p.mean(axis=0), np.asarray(camera), p) for s, p in zip(stamps, downsampled)]


def movable(key, recent) -> Track:
    """A bottle's track whose cloud holds the points of its recent views."""
    stamps = [view.stamp for view in recent]
    return Track(key=key, layer=MOVABLE, points=np.vstack([view.points for view in recent]),
                 labels={"bottle": len(stamps)}, first_seen=min(stamps), last_seen=max(stamps),
                 n_detections=len(stamps), n_views=len(stamps), recent=list(recent))


def test_a_moved_object_moves_its_box_once_three_detections_agree():
    memory = ObjectMemory()
    there = (1.8, -1.42, 0.9)
    stamp = watch(memory, [HERE] * 6)
    stamp = watch(memory, [there] * 2, start=stamp)
    assert box_of(memory).center[:2] == pytest.approx(HERE[:2], abs=0.015)
    stamp = watch(memory, [there], start=stamp)
    box = box_of(memory)
    assert box.center[:2] == pytest.approx(there[:2], abs=0.015)
    assert max(box.size[:2]) < 0.1
    # One camera saw it at both places. The cloud keeps the one it left until the
    # bottle has stood settle_s at the new one, and then forgets it.
    [track] = memory.tracks
    assert track.points[:, 1].max() > -1.3
    watch(memory, [there] * (SETTLED - 3), start=stamp)
    box_of(memory)
    assert track.points[:, 1].min() < -1.4 and track.points[:, 1].max() < -1.37


def test_an_object_moved_past_its_cluster_keeps_its_new_spot_in_its_cloud():
    """A move that still joins the track, with a gap to the old spot wider than dbscan_eps."""
    memory = ObjectMemory()
    there = (1.8, -1.45, 0.9)
    stamp = watch(memory, [HERE] * 10)
    stamp = watch(memory, [there] * 3, start=stamp)
    box = box_of(memory)
    assert box.center[:2] == pytest.approx(there[:2], abs=0.015)
    [track] = memory.tracks
    assert box.contains(track.points).sum() >= 50
    stamp = watch(memory, [there] * (SETTLED - 3), start=stamp)
    box = box_of(memory)
    assert box.contains(track.points, 0.0).mean() > 0.7
    assert track.points[:, 1].max() < -1.4
    # The cloud knows the new spot, so a nudge further on still joins the track.
    watch(memory, [(1.8, -1.51, 0.9)] * 3, start=stamp)
    assert box_of(memory).center[:2] == pytest.approx((1.8, -1.51), abs=0.015)


def walk(memory, places, *, start, cameras=None, count=3):
    """The bottle set down at each place in turn and seen *count* times there, then an upkeep."""
    merged = []
    for i, place in enumerate(places):
        start = watch(memory, [place] * count, camera=CAMERA if cameras is None else cameras[i], start=start)
        merged += memory.maintain(now=start).merged
    return start, merged


# Each move seen by the camera that saw the bottle before it, or each from a new viewpoint.
SEEN_FROM = {"one camera": None, "a new viewpoint each move": [(0.6 + 0.2 * i, -0.1, 1.2) for i in range(4)]}


@pytest.mark.parametrize("seen_from", SEEN_FROM)
def test_a_bottle_set_down_between_the_places_of_a_moved_one_is_another_object(seen_from):
    """A track never matches by the empty space between the places it stood."""
    memory = ObjectMemory()
    stamp = watch(memory, [HERE] * 10)
    memory.maintain(now=stamp)
    stamp, _ = walk(memory, [(1.8, -1.45, 0.9), (1.8, -1.6, 0.9), (1.8, -1.75, 0.9)], start=stamp,
                    cameras=SEEN_FROM[seen_from])
    [moved] = memory.tracks
    memory.add([seen(bottle((1.8, -1.525, 0.9), seed=99), label="bottle", stamp=stamp, camera=(1.5, -0.1, 1.2))])
    assert len(memory.tracks) == 2 and moved.n_detections == 19
    assert moved.box.center[:2] == pytest.approx((1.8, -1.75), abs=0.015)


@pytest.mark.parametrize("seen_from", SEEN_FROM)
def test_a_moved_object_never_swallows_a_stored_object_between_its_places(seen_from):
    """Bottle 1 walks around stored bottle 2 and never comes within match_distance of it."""
    memory = ObjectMemory()
    stamp = watch(memory, [HERE] * 10)
    memory.maintain(now=stamp)
    [first] = memory.tracks
    stamp = watch(memory, [(2.05, -1.4, 0.9)] * 10, start=stamp)
    memory.maintain(now=stamp)
    [second] = [track for track in memory.tracks if track is not first]
    first.object_id, second.object_id = 10, 20  # as a save leaves them
    _, merged = walk(memory, [(1.8, -1.45, 0.9), (1.8, -1.6, 0.9), (1.95, -1.6, 0.9), (2.1, -1.6, 0.9)],
                     start=stamp, cameras=SEEN_FROM[seen_from])
    assert merged == [] and memory.tracks == [first, second]
    assert first.box.center[:2] == pytest.approx((2.1, -1.6), abs=0.015)
    assert second.box.center[:2] == pytest.approx((2.05, -1.4), abs=0.015)


def test_a_moved_object_forgets_the_place_it_left():
    """After one move, the old place weighs no more than beside a bottle that never stood there."""
    there = (1.8, -1.45, 0.9)
    moved, still = ObjectMemory(), ObjectMemory()
    stamp = watch(moved, [HERE] * 10 + [there] * SETTLED)
    watch(still, [there] * (10 + SETTLED))
    for memory in (moved, still):
        memory.maintain(now=stamp)
    [track] = moved.tracks
    assert np.linalg.norm(track.points[:, :2] - np.asarray(HERE[:2]), axis=1).min() > 0.1
    # A second bottle at the old spot meets the same track either way. It lies 0.15 m from
    # the first, which match_distance takes as one object (see the cup beside a cup above).
    for memory in (moved, still):
        watch(memory, [HERE] * 3, start=stamp)
        memory.maintain(now=stamp + 3)
    assert len(moved.tracks) == len(still.tracks)
    assert moved.tracks[0].box.center == pytest.approx(still.tracks[0].box.center, abs=0.005)


@pytest.mark.parametrize("value", [-1.0, math.nan, math.inf])
@pytest.mark.parametrize("name", ["move_gap_s", "settle_s", "missing_min_s", "held_timeout_s",
                                  "max_camera_speed_mps", "max_camera_turn_radps", "seen_from_radius_m"])
def test_a_negative_or_non_finite_time_rule_or_camera_limit_is_refused(name, value):
    with pytest.raises(ValueError, match=f"{name} must be finite and at least 0"):
        MergeConfig(**{name: value})


@pytest.mark.parametrize(
    ("settings", "views_there", "keeps_old_place"),
    [({}, SETTLED, False), ({"move_gap_s": 0.0}, SETTLED, True), ({}, 3, True), ({"settle_s": 0.0}, 3, False)],
    ids=["settled", "no move gap", "not settled yet", "no settle time"],
)
def test_no_move_gap_never_sees_a_move_and_no_settle_time_forgets_at_once(settings, views_there, keeps_old_place):
    memory = ObjectMemory(MergeConfig(**settings))
    there = (1.8, -1.42, 0.9)
    stamp = watch(memory, [HERE] * 6)
    watch(memory, [there] * views_there, start=stamp)
    box = box_of(memory)
    assert box.center[:2] == pytest.approx(there[:2], abs=0.015)
    [track] = memory.tracks
    assert (track.points[:, 1].max() > -1.3) == keeps_old_place


def test_a_bottle_set_down_where_a_moved_one_stood_is_another_object():
    """The moved bottle stood settle_s at each new place, so its cloud forgot the places it left."""
    memory = ObjectMemory()
    stamp = watch(memory, [HERE] * 10)
    memory.maintain(now=stamp)
    stamp, _ = walk(memory, [(1.8, -1.45, 0.9), (1.8, -1.6, 0.9)], start=stamp, count=SETTLED)
    [moved] = memory.tracks
    walk(memory, [HERE], start=stamp)
    assert len(memory.tracks) == 2 and moved.n_detections == 10 + 2 * SETTLED
    assert moved.box.center[:2] == pytest.approx((1.8, -1.6), abs=0.015)


@pytest.mark.xfail(strict=True, reason="the moved bottle stood less than settle_s (5 s) at each new place, so its cloud "
                                       "still holds where it stood first, and a bottle set down there joins it")
def test_a_bottle_set_down_where_a_moved_one_stood_moments_ago_is_another_object():
    memory = ObjectMemory()
    stamp = watch(memory, [HERE] * 10)
    memory.maintain(now=stamp)
    stamp, _ = walk(memory, [(1.8, -1.45, 0.9), (1.8, -1.6, 0.9)], start=stamp)
    walk(memory, [HERE], start=stamp)
    assert len(memory.tracks) == 2


@pytest.mark.parametrize(
    ("recent_views", "places", "last"),
    [
        (10, [HERE] * 3 + [(1.8, -1.24, 0.9)] * 2 + [(1.86, -1.3, 0.9)] * 2 + [(1.8, -1.45, 0.9)] * 2
         + [(1.74, -1.3, 0.9)], (1.74, -1.24, 0.9)),
        (5, [HERE] * 3 + [(1.8, -1.45, 0.9)] * 2, (1.8, -1.2, 0.9)),
    ],
    ids=["an older view leaves", "a view elsewhere ties the groups"],
)
def test_the_box_stands_in_the_cloud_when_the_spot_goes_back_to_views_the_cloud_dropped(recent_views, places, last):
    memory = ObjectMemory(MergeConfig(recent_views=recent_views))
    stamp = watch(memory, places)
    assert box_of(memory).center[:2] == pytest.approx(HERE[:2], abs=0.015)
    watch(memory, [last], start=stamp)
    box = box_of(memory)
    assert box.center[:2] == pytest.approx((1.8, -1.45), abs=0.015)
    [track] = memory.tracks
    assert box.contains(track.points).sum() >= 50


def test_one_stray_detection_moves_neither_the_box_nor_the_cloud():
    memory = ObjectMemory()
    stamp = watch(memory, [HERE] * 10)
    box_of(memory)
    [track] = memory.tracks
    low, high = track.bounds()
    watch(memory, [(1.8, -1.45, 0.9)], start=stamp)
    box = box_of(memory)
    assert track.n_detections == 11
    assert box.center[:2] == pytest.approx(HERE[:2], abs=0.015)
    assert track.bounds()[0] == pytest.approx(low, abs=0.01) and track.bounds()[1] == pytest.approx(high, abs=0.01)


def test_a_still_object_seen_while_driving_keeps_every_view_in_its_cloud():
    """Each view comes from a new viewpoint as localization drifts 0.2 m: no viewpoint sees two places."""
    rng = np.random.default_rng(7)
    memory = ObjectMemory()
    for i in range(24):
        noise = rng.normal(0.0, 0.01, 2)
        center = (1.8 + noise[0], -1.3 - 0.2 * i / 23 + noise[1], 0.9)
        watch(memory, [center], camera=(0.4 + 0.08 * i, -0.1 + 0.03 * i, 1.2), start=1.0 + i)
        if i % 4 == 3:
            memory.maintain(now=2.0 + i)
    box = box_of(memory)
    [track] = memory.tracks
    assert track.n_detections == 24
    assert np.ptp(track.points[:, 1]) > 0.25
    assert max(box.size[:2]) < 0.09
    assert box.center[:2] == pytest.approx(center[:2], abs=0.015)  # the newest view's place


def round_bottle(center, seed=0, *, count=600, radius=0.034) -> np.ndarray:
    """A round bottle 0.2 m tall. By default it is 0.068 m across, as the one on the robot."""
    rng = np.random.default_rng(seed)
    angle = rng.random(count) * 2 * math.pi
    across = radius * np.sqrt(rng.random(count))
    height = (rng.random(count) - 0.5) * 0.2
    return np.asarray(center) + np.column_stack((across * np.cos(angle), across * np.sin(angle), height))


def test_a_bottle_moved_twice_in_front_of_a_still_camera_gets_a_box_the_hand_can_grasp():
    """The robot case of ADR-0032, with an upkeep every four detections (2 s at 0.46 s a detection)."""
    memory = ObjectMemory()
    newest = (1.92, -1.45, 0.9)
    for i, place in enumerate([HERE] * 20 + [(1.92, -1.3, 0.9)] * 12 + [newest] * 12):
        memory.add([seen(round_bottle(place, seed=i), label="bottle", stamp=1.0 + i, camera=CAMERA)])
        if i % 4 == 3:
            memory.maintain(now=1.0 + i)
    box = box_of(memory)
    [track] = memory.tracks
    assert track.n_detections == 44
    assert min(box.size[:2]) <= 0.078 and max(box.size[:2]) < 0.09
    assert box.center[:2] == pytest.approx(newest[:2], abs=0.015)
    assert np.linalg.norm(track.points[:, :2] - np.asarray(newest[:2]), axis=1).max() < 0.06


def test_one_stray_detection_does_not_move_the_box():
    memory = ObjectMemory()
    watch(memory, [HERE] * 5 + [(1.8, -1.23, 0.9)])
    assert box_of(memory).center[:2] == pytest.approx(HERE[:2], abs=0.015)


def test_without_an_agreed_spot_the_largest_group_holds_the_box():
    memory = ObjectMemory()
    watch(memory, [HERE] * 2 + [(1.8, -1.36, 0.9)])
    assert box_of(memory).center[:2] == pytest.approx(HERE[:2], abs=0.015)


def test_without_an_agreed_spot_the_newest_of_two_equal_groups_holds_the_box():
    memory = ObjectMemory()
    there = (1.8, -1.36, 0.9)
    watch(memory, [HERE] * 2 + [there] * 2)
    assert box_of(memory).center[:2] == pytest.approx(there[:2], abs=0.015)


def test_a_new_viewpoint_moves_the_box_at_once():
    """Another camera pose brings another localization, the one the robot now uses."""
    memory = ObjectMemory()
    shifted = (1.86, -1.3, 0.9)
    stamp = watch(memory, [HERE] * 5)
    watch(memory, [shifted], camera=(0.9, -0.8, 1.2), start=stamp)
    assert box_of(memory).center[:2] == pytest.approx(shifted[:2], abs=0.015)


def test_a_camera_that_moves_less_than_viewpoint_distance_keeps_its_viewpoint():
    memory = ObjectMemory()
    stamp = watch(memory, [HERE] * 5)
    watch(memory, [(1.86, -1.3, 0.9)], camera=(0.43, -0.1, 1.2), start=stamp)
    assert box_of(memory).center[:2] == pytest.approx(HERE[:2], abs=0.015)


@pytest.mark.parametrize("unknown", ["older", "newest"])
def test_a_detection_with_no_camera_position_shares_every_viewpoint(unknown):
    memory = ObjectMemory()
    stamp = watch(memory, [HERE] * 3, camera=None if unknown == "older" else CAMERA)
    watch(memory, [(1.86, -1.3, 0.9)], camera=None if unknown == "newest" else (0.9, -0.8, 1.2), start=stamp)
    assert box_of(memory).center[:2] == pytest.approx(HERE[:2], abs=0.015)


def test_a_detection_with_no_camera_position_never_joins_two_known_viewpoints_into_a_move():
    """One camera sees the bottle at one place, a distant one sees it 0.12 m off, then detections with no camera."""
    memory = ObjectMemory()
    stamp = watch(memory, [HERE] * 3)
    stamp = watch(memory, [(1.8, -1.42, 0.9)] * 2, camera=(0.9, -0.8, 1.2), start=stamp)
    stamp = watch(memory, [(1.8, -1.42, 0.9)], camera=None, start=stamp)
    memory.maintain(now=stamp)
    stamp = watch(memory, [(1.8, -1.42, 0.9)] * SETTLED, camera=None, start=stamp)
    memory.maintain(now=stamp)
    [track] = memory.tracks
    assert track.box.center[:2] == pytest.approx((1.8, -1.42), abs=0.015)
    assert track.points[:, 1].max() > -1.3  # different localizations: nothing forgotten


def test_a_late_detection_with_an_older_stamp_does_not_take_the_viewpoint():
    memory = ObjectMemory()
    watch(memory, [HERE] * 5, start=10.0)
    watch(memory, [(1.86, -1.3, 0.9)], camera=(0.9, -0.8, 1.2), start=1.0)
    assert box_of(memory).center[:2] == pytest.approx(HERE[:2], abs=0.015)


def test_a_movable_track_keeps_only_its_newest_views():
    memory = ObjectMemory()
    watch(memory, [HERE] * 12)
    [track] = memory.tracks
    assert [view.stamp for view in track.recent] == [float(s) for s in range(3, 13)]


def test_without_recent_views_a_movable_box_holds_every_view():
    memory = ObjectMemory(MergeConfig(recent_views=0))
    watch(memory, [HERE] * 3 + [(1.8, -1.42, 0.9)] * 3)
    assert max(box_of(memory).size[:2]) > 0.15
    assert memory.tracks[0].recent == []


def test_without_recent_views_a_track_is_boxed_on_its_cloud_whatever_views_it_holds():
    track = movable(1, views(HERE, [1.0, 2.0, 3.0]) + views((1.8, -1.42, 0.9), [4.0, 5.0, 6.0]))
    track.recent = track.recent[3:]
    memory = ObjectMemory(MergeConfig(recent_views=0), tracks=[track])
    assert max(box_of(memory).size[:2]) > 0.15


@pytest.mark.parametrize(("recent_views", "tracks"), [(0, 1), (10, 2)])
def test_only_without_recent_views_a_movable_object_matches_by_the_box_around_its_places(recent_views, tracks):
    """recent_views 0 is the rule from before ADR-0032, for matching too."""
    track = movable(1, views(HERE, [1.0, 2.0, 3.0]) + views((1.8, -1.75, 0.9), [4.0, 5.0, 6.0]))
    memory = ObjectMemory(MergeConfig(recent_views=recent_views), tracks=[track])
    memory.add([seen(bottle((1.8, -1.525, 0.9), seed=99), label="bottle", stamp=7.0, camera=CAMERA)])
    assert len(memory.tracks) == tracks


def test_without_recent_views_the_cloud_keeps_exactly_its_largest_cluster():
    track = movable(1, views(HERE, [1.0, 2.0, 3.0]) + views((1.8, -1.45, 0.9), [4.0, 5.0, 6.0]))
    config = MergeConfig(recent_views=0)
    expected = largest_cluster(track.points, eps=config.dbscan_eps, min_points=config.dbscan_min_points)
    memory = ObjectMemory(config, tracks=[track])
    memory.maintain(now=7.0)
    assert np.array_equal(track.points, expected)
    assert track.box == upright_box(expected, percentile=config.box_percentile, minimum=config.voxel_size)


def test_an_anchor_box_holds_its_whole_cloud():
    memory = ObjectMemory()
    for stamp, x in ((1.0, 1.0), (2.0, 1.5)):
        half = blob((x, 0.0, 0.7), (0.5, 0.6, 0.05), count=2000, seed=int(stamp))
        memory.add([seen(half, label="table", stamp=stamp, camera=CAMERA)])
    assert box_of(memory).size[0] == pytest.approx(1.0, abs=0.05)


def test_merged_movable_tracks_keep_the_newest_views_of_both():
    memory = ObjectMemory(MergeConfig(recent_views=5))
    there = (1.8, -1.35, 0.9)
    memory.tracks = [movable(1, views(HERE, [1.0, 2.0, 3.0, 4.0])), movable(2, views(there, [5.0, 6.0, 7.0]))]
    box = box_of(memory)
    assert box.center[:2] == pytest.approx(there[:2], abs=0.015)
    [winner] = memory.tracks
    assert [v.stamp for v in winner.recent] == [3.0, 4.0, 5.0, 6.0, 7.0]


def test_a_stored_object_keeps_its_box_until_it_is_seen_again():
    stored = Box(HERE, (0.38, 0.27, 0.23))
    points = voxel_downsample(bottle(HERE), 0.025)
    track = Track(key=1, layer=MOVABLE, points=points, labels={"bottle": 9}, first_seen=1.0, last_seen=2.0,
                  n_detections=9, n_views=9, object_id=3, box=stored, dirty=False, needs_cleanup=False)
    memory = ObjectMemory(tracks=[track])
    assert box_of(memory) == stored
    watch(memory, [(1.86, -1.3, 0.9)], start=10.0)
    box = box_of(memory)
    assert box.center[:2] == pytest.approx((1.86, -1.3), abs=0.015)
    assert max(box.size[:2]) < 0.1


def test_duplicates_merge_into_the_stored_object_seen_most():
    points = blob((1.0, 1.0, 0.8), (0.08, 0.08, 0.1))
    first = Track(key=1, layer=MOVABLE, points=voxel_downsample(points, 0.025), labels={"cup": 2},
                  first_seen=1.0, last_seen=2.0, n_detections=2, n_views=2, object_id=7)
    second = Track(key=2, layer=MOVABLE, points=voxel_downsample(points + 0.005, 0.025), labels={"cup": 5},
                   first_seen=3.0, last_seen=4.0, n_detections=5, n_views=5, object_id=9)
    memory = ObjectMemory(tracks=[first, second])
    result = memory.maintain(now=5.0)
    assert result.merged == [(7, 9)]
    [winner] = memory.tracks
    assert (winner.object_id, winner.n_detections, winner.first_seen) == (9, 7, 1.0)
    assert winner.dirty


def test_a_merged_track_is_measured_again_in_the_same_round():
    """The save after the round must see the box of the merged cloud, not the winner's old one."""
    first = Track(key=1, layer=MOVABLE, points=voxel_downsample(blob((1.0, 1.0, 0.8), (0.08, 0.08, 0.1)), 0.025),
                  labels={"cup": 5}, first_seen=1.0, last_seen=2.0, n_detections=5, n_views=5)
    second = Track(key=2, layer=MOVABLE,
                   points=voxel_downsample(blob((1.06, 1.0, 0.8), (0.08, 0.08, 0.1), seed=1), 0.025),
                   labels={"cup": 2}, first_seen=1.0, last_seen=2.0, n_detections=2, n_views=2)
    memory = ObjectMemory(tracks=[first, second])
    memory.maintain(now=3.0)
    [winner] = memory.tracks
    assert winner is first
    assert winner.box.bounds()[1][0] > 1.07
    assert winner.dirty and not winner.needs_cleanup
    winner.dirty = False  # as a save leaves it
    memory.maintain(now=4.0)
    assert not winner.dirty


def test_merged_tracks_count_an_array_they_both_saw_once():
    points = voxel_downsample(blob((1.0, 1.0, 0.8), (0.08, 0.08, 0.1)), 0.025)

    def track(key, stamps):
        return Track(key=key, layer=MOVABLE, points=points + 0.005 * key, labels={"cup": len(stamps)},
                     first_seen=1.0, last_seen=max(stamps), n_detections=len(stamps), n_views=len(stamps),
                     unsaved_views=set(stamps))

    memory = ObjectMemory(MergeConfig(confirm_views=3), tracks=[track(1, {1.0, 2.0}), track(2, {1.0, 2.0})])
    memory.maintain(now=2.0)
    [merged] = memory.tracks
    assert merged.n_views == 2
    assert memory.confirmed() == []
    memory.add([seen(points, stamp=3.0)])
    assert merged.n_views == 3
    assert len(memory.confirmed()) == 1


def test_views_loaded_from_the_store_still_count_after_a_merge():
    """A loaded track has views but no unsaved stamps: they are kept, and only shared stamps are removed."""
    points = voxel_downsample(blob((1.0, 1.0, 0.8), (0.08, 0.08, 0.1)), 0.025)
    stored = Track(key=1, layer=MOVABLE, points=points, labels={"cup": 4}, first_seen=1.0, last_seen=2.0,
                   n_detections=4, n_views=4, object_id=3)
    fresh = Track(key=2, layer=MOVABLE, points=points + 0.005, labels={"cup": 1}, first_seen=5.0,
                  last_seen=5.0, n_detections=1, n_views=1, unsaved_views={5.0})
    memory = ObjectMemory(tracks=[stored, fresh])
    memory.maintain(now=6.0)
    [merged] = memory.tracks
    assert (merged.object_id, merged.n_views) == (3, 5)
    # The fresh track was never stored, so the store holds no history to count again.
    assert not merged.views_counted and merged.unsaved_views == {5.0}


def test_absorbing_a_stored_track_asks_the_store_to_count_the_views_again():
    points = voxel_downsample(blob((1.0, 1.0, 0.8), (0.08, 0.08, 0.1)), 0.025)
    a, b = (Track(key=key, layer=MOVABLE, points=points + 0.005 * key, labels={"cup": 3}, first_seen=1.0,
                  last_seen=3.0, n_detections=3, n_views=3, object_id=key, views_counted=True, dirty=False,
                  needs_cleanup=False)
            for key in (1, 2))
    memory = ObjectMemory(tracks=[a, b])
    memory.maintain(now=4.0)
    [merged] = memory.tracks
    # Until the save counts the shared arrays in the store, both histories are summed.
    assert merged.n_views == 6
    assert not merged.views_counted


def test_overlapping_movable_tracks_named_otherwise_merge_and_anchors_do_not():
    points = voxel_downsample(blob((1.0, 1.0, 0.8), (0.08, 0.08, 0.1)), 0.025)

    def pair(layer, first, second):
        return [Track(key=1, layer=layer, points=points, labels={first: 3}, first_seen=1.0, last_seen=1.0,
                      n_detections=3, n_views=3),
                Track(key=2, layer=layer, points=points + 0.005, labels={second: 2}, first_seen=1.0,
                      last_seen=1.0, n_detections=2, n_views=2)]

    movable = ObjectMemory(tracks=pair(MOVABLE, "cup", "bowl"))
    movable.maintain(now=2.0)
    [cup] = movable.tracks
    assert cup.labels == {"cup": 3, "bowl": 2}
    anchors = ObjectMemory(tracks=pair(ANCHOR, "table", "chair"))
    anchors.maintain(now=2.0)
    assert len(anchors.tracks) == 2


def test_a_seeded_anchor_takes_its_own_label_and_keeps_its_box():
    box = Box((2.0, 0.0, 0.4), (1.0, 0.6, 0.8))
    anchor = Track(key=1, layer=ANCHOR, points=np.zeros((0, 3)), labels={"table": 1}, first_seen=0.0,
                   last_seen=0.0, object_id=3, fixed=True, box=box, dirty=False, needs_cleanup=False)
    memory = ObjectMemory(tracks=[anchor])
    memory.add([seen(blob((2.0, 0.0, 0.78), (0.8, 0.5, 0.03)), label="table", stamp=5.0)])
    memory.add([seen(blob((2.0, 0.0, 0.5), (0.4, 0.4, 0.4), seed=2), label="chair", stamp=6.0)])
    assert len(memory.tracks) == 2
    assert anchor.box == box and anchor.n_detections == 1 and anchor.last_seen == 5.0
    memory.maintain(now=7.0)
    assert anchor.box == box


def half_out_chair():
    """A chair pulled half out from under a table at (2, 0) that is 0.6 m deep."""
    return blob((2.0, 0.4, 0.45), (0.4, 0.4, 0.9), count=3000)


def seeded(label, center, size, object_id=3):
    return Track(key=object_id, layer=ANCHOR, points=np.zeros((0, 3)), labels={label: 1}, first_seen=0.0,
                 last_seen=0.0, object_id=object_id, fixed=True, box=Box(center, size), dirty=False,
                 needs_cleanup=False)


def test_a_seeded_anchor_absorbs_an_anchor_track_inside_its_box_and_keeps_its_name():
    sofa = seeded("sofa", (3.17, -1.65, 0.42), (0.58, 1.88, 0.84))
    memory = ObjectMemory(tracks=[sofa])
    for stamp in (1.0, 2.0, 3.0):
        strip = blob((3.12, -1.68, 0.66), (0.3, 1.6, 0.38), count=1500, seed=int(stamp))
        memory.add([seen(strip, label="table", stamp=stamp)])
    assert len(memory.tracks) == 2  # another name never joins a seeded anchor as it is seen
    memory.maintain(now=4.0)
    assert len(memory.tracks) == 1 and memory.tracks[0] is sofa
    assert sofa.label == "sofa" and sofa.labels == {"sofa": 4}
    assert sofa.n_detections == 3 and sofa.n_views == 3 and sofa.last_seen == 3.0
    assert sofa.box == Box((3.17, -1.65, 0.42), (0.58, 1.88, 0.84))


def test_a_seeded_anchor_leaves_an_anchor_track_that_reaches_well_outside_its_box():
    table = seeded("table", (2.0, 0.0, 0.4), (1.0, 0.6, 0.8))
    memory = ObjectMemory(tracks=[table])
    memory.add([seen(half_out_chair(), label="chair", stamp=1.0)])
    memory.maintain(now=2.0)
    assert len(memory.tracks) == 2 and table.labels == {"table": 1}
    assert len(memory.tracks[1].points) > 1000  # the chair kept its cloud through the cleanup


def test_containment_needs_a_seeded_anchor_and_never_takes_a_movable_object():
    table = seeded("table", (2.0, 0.0, 0.4), (1.0, 0.6, 0.8))
    cup = blob((2.0, 0.0, 0.7), (0.08, 0.08, 0.1))
    with_seed = ObjectMemory(tracks=[table])
    with_seed.add([seen(cup, label="cup", stamp=1.0)])
    with_seed.maintain(now=2.0)
    assert len(with_seed.tracks) == 2

    # The same tracks made by the memory: a measured box is not trusted to own its space.
    big = Track(key=1, layer=ANCHOR, points=voxel_downsample(blob((2.0, 0.0, 0.4), (1.0, 0.6, 0.8), 6000), 0.025),
                labels={"sofa": 5}, first_seen=0.0, last_seen=0.0, n_detections=5, n_views=5)
    strip = Track(key=2, layer=ANCHOR, points=voxel_downsample(blob((2.0, 0.0, 0.6), (0.3, 0.5, 0.3), 1500), 0.025),
                  labels={"table": 3}, first_seen=0.0, last_seen=0.0, n_detections=3, n_views=3)
    without_seed = ObjectMemory(tracks=[strip, big])
    without_seed.maintain(now=1.0)
    assert len(without_seed.tracks) == 2


def partition(seed, across=0.0):
    """One view of a partition 1.6 m long and 0.8 m high: a face 1 cm deep, *across* metres off."""
    return blob((1.0, 1.0 + across, 0.4), (1.6, 0.01, 0.8), count=3000, seed=seed)


def test_furniture_shaped_like_a_wall_is_kept_unconfirmed_until_it_is_a_ghost():
    memory = ObjectMemory(MergeConfig(confirm_views=2, ghost_age_s=10.0))
    for stamp in (1.0, 2.0, 3.0):
        memory.add([seen(partition(int(stamp)), label="chair", stamp=stamp)])
    memory.maintain(now=4.0)
    [wall] = memory.tracks
    assert (wall.n_views, wall.measured_detections, wall.thin_detections) == (3, 3, 3)
    assert wall.held_back(memory.config) and memory.confirmed() == []
    assert memory.maintain(now=20.0).dropped == 1 and memory.tracks == []


def test_a_wall_smeared_by_drift_is_still_a_slab():
    """Each view lands 6 cm further off, so the merged box is 0.3 m deep and only 2.7 times as long."""
    memory = ObjectMemory(MergeConfig(confirm_views=2))
    for step in range(6):
        view = blob((1.0, 1.0 + 0.06 * step, 0.4), (0.8, 0.01, 0.8), count=2000, seed=step)
        memory.add([seen(view, label="chair", stamp=float(step))])
    memory.maintain(now=6.0)
    [wall] = memory.tracks
    assert min(wall.box.size[:2]) > 0.25
    assert wall.held_back(memory.config) and memory.confirmed() == []


@pytest.mark.parametrize(
    ("label", "size", "slab"),
    [
        ("cabinet", (0.8, 0.01, 1.9), True),  # an open door
        ("table", (1.6, 0.21, 0.4), False),  # a strip of a sofa
        ("chair", (0.35, 0.10, 0.45), False),  # part of a desk
        ("book", (0.3, 0.01, 0.2), False),  # a movable object is never a slab
    ],
)
def test_only_a_thin_anchor_is_held_back(label, size, slab):
    memory = ObjectMemory(MergeConfig(confirm_views=1))
    memory.add([seen(blob((1.0, 1.0, 1.0), size, count=4000), label=label)])
    memory.maintain(now=1.0)
    [track] = memory.tracks
    assert track.held_back(memory.config) is slab
    assert len(memory.confirmed()) == (0 if slab else 1)


def test_sparse_fragments_cannot_confirm_an_anchor_and_dense_views_can():
    """A fragment too sparse to measure says nothing of the shape, as a partition's end seen from afar."""
    def view(count, seed):
        return blob((1.0, 1.0, 0.4), (0.12, 0.12, 0.12), count=count, seed=seed)

    memory = ObjectMemory(MergeConfig(confirm_views=3))
    for stamp in (1.0, 2.0, 3.0):
        memory.add([seen(view(30, int(stamp)), label="chair", stamp=stamp)])
    memory.maintain(now=4.0)
    [chair] = memory.tracks
    assert (chair.n_views, chair.measured_detections) == (3, 0)
    assert memory.confirmed() == []
    for stamp in (4.0, 5.0, 6.0):
        memory.add([seen(view(1000, int(stamp)), label="chair", stamp=stamp)])
    memory.maintain(now=7.0)
    assert memory.confirmed() == [chair]
    assert (chair.measured_detections, chair.thin_detections) == (3, 0)


def test_a_slab_whose_later_views_show_its_depth_is_confirmed():
    """A cabinet seen head-on is only its front, until views from an angle show its side."""
    def front(seed):
        return blob((1.0, 1.0, 0.5), (0.8, 0.01, 1.0), count=3000, seed=seed)

    memory = ObjectMemory(MergeConfig(confirm_views=2))
    for stamp in (1.0, 2.0):
        memory.add([seen(front(int(stamp)), label="cabinet", stamp=stamp)])
    memory.maintain(now=3.0)
    assert memory.confirmed() == []
    for stamp in (3.0, 4.0, 5.0):
        side = blob((1.4, 1.25, 0.5), (0.01, 0.5, 1.0), count=2000, seed=int(stamp))
        memory.add([seen(np.vstack((front(int(stamp)), side)), label="cabinet", stamp=stamp)])
    memory.maintain(now=6.0)
    [cabinet] = memory.confirmed()
    assert (cabinet.measured_detections, cabinet.thin_detections) == (5, 2)


def test_tracks_that_merge_pool_their_measured_detections():
    memory = ObjectMemory(MergeConfig(confirm_views=1))
    memory.add([seen(partition(0), label="chair", stamp=1.0)])
    memory.add([seen(partition(1, across=0.3), label="chair", stamp=1.0)])  # too far off to join
    first, second = memory.tracks
    second.set_points(first.points.copy())  # now they overlap, as after a correction
    memory.maintain(now=2.0)
    [wall] = memory.tracks
    assert (wall.measured_detections, wall.thin_detections) == (2, 2)


def test_a_wall_is_measured_without_the_floor_and_the_seat_in_its_mask():
    """Masks of a wall's end took in the floor in front of it and the seat of a stool 1.2 m away."""
    def view(seed):
        face = blob((0.6, 1.0, 0.5), (0.8, 0.01, 0.8), count=3000, seed=seed)
        floor = blob((0.6, 0.8, 0.01), (0.8, 0.4, 0.01), count=1500, seed=seed + 10)
        seat = blob((1.8, 0.75, 0.5), (0.3, 0.3, 0.01), count=150, seed=seed + 20)
        return np.vstack((face, floor, seat))

    memory = ObjectMemory(MergeConfig(confirm_views=2))
    for stamp in (1.0, 2.0, 3.0):
        memory.add([seen(view(int(stamp)), label="chair", stamp=stamp)])
    memory.maintain(now=4.0)
    [wall] = memory.tracks
    assert (wall.measured_detections, wall.thin_detections) == (3, 3)
    assert memory.confirmed() == []


def table_legs(seed=0):
    """A table seen only through its four legs, 4 cm square, apart from one another."""
    return np.vstack([blob((x, y, 0.4), (0.04, 0.04, 0.7), count=300, seed=seed + i)
                      for i, (x, y) in enumerate(((0.0, 0.0), (0.6, 0.0), (0.0, 0.5), (0.6, 0.5)))])


def sparse_grid():
    """Points 10 cm apart, too far for DBSCAN to find a cluster."""
    axis = np.arange(5) * 0.1
    return np.array([(x, y, 0.2 + z) for x in axis for y in axis for z in axis[:4]])


def chair_from_behind(seed=0):
    """A chair's back, 0.4 m square, and a strip of its seat 12 cm in front of it: one cluster each."""
    back = blob((0.0, 0.0, 0.7), (0.4, 0.01, 0.4), count=1500, seed=seed)
    seat = blob((0.0, 0.15, 0.45), (0.4, 0.06, 0.01), count=150, seed=seed + 1)
    return np.vstack((back, seat))


@pytest.mark.parametrize("points", [table_legs(), chair_from_behind(), sparse_grid()],
                         ids=["legs", "a seat beside a larger back", "no cluster"])
def test_furniture_seen_as_parts_apart_is_measured_whole(points):
    memory = ObjectMemory(MergeConfig(confirm_views=1))
    memory.add([seen(points, label="table")])
    [table] = memory.tracks
    assert (table.measured_detections, table.thin_detections) == (1, 0)


def test_a_mask_that_is_mostly_floor_is_not_measured():
    floor = blob((1.0, 1.0, 0.01), (0.8, 0.8, 0.01), count=3000)
    sliver = blob((1.0, 1.4, 0.3), (0.1, 0.01, 0.1), count=40)
    memory = ObjectMemory(MergeConfig(confirm_views=1))
    memory.add([seen(np.vstack((floor, sliver)), label="cabinet")])
    [track] = memory.tracks
    assert (track.n_detections, track.measured_detections) == (1, 0)


@pytest.mark.parametrize(("owner", "rival"), [("seeded", "made"), ("stored", "made"), ("seeded", "stored")])
def test_a_detection_that_fits_two_tracks_equally_joins_the_seeded_then_the_stored_one(owner, rival):
    """A stool's seat, after a mask of the wall beside it joined a seat to the wall's track."""
    seat = voxel_downsample(blob((0.95, -4.53, 0.48), (0.28, 0.28, 0.03), count=800), 0.025)
    wall = voxel_downsample(blob((0.3, -4.2, 0.5), (0.01, 0.8, 0.8), count=3000), 0.025)

    def track(kind, key):
        if kind == "seeded":
            return seeded("chair", (0.95, -4.53, 0.247), (0.31, 0.31, 0.495), object_id=key)
        points = seat if kind == "stored" else np.vstack((wall, seat))
        return Track(key=key, layer=ANCHOR, points=points, labels={"chair": 4}, first_seen=0.0, last_seen=0.0,
                     n_detections=4, n_views=4, object_id=key if kind == "stored" else None)

    first, later = track(owner, 3), track(rival, 4)
    memory = ObjectMemory(tracks=[first, later])  # the later track took a tie before
    [joined] = memory.add([seen(blob((0.95, -4.53, 0.48), (0.28, 0.28, 0.03), count=800, seed=1),
                                label="chair", stamp=1.0)])
    assert joined is first and later.n_detections == 4


def test_seeded_stored_and_unruled_anchors_are_never_held_back():
    assert seeded("shelf", (1.0, 1.0, 0.9), (1.6, 0.01, 1.8)).confirmed(MergeConfig())
    stored = Track(key=1, layer=ANCHOR, points=partition(0), labels={"chair": 3}, first_seen=0.0,
                   last_seen=0.0, n_views=3, object_id=7, measured_detections=3, thin_detections=3)
    memory = ObjectMemory(tracks=[stored])
    memory.maintain(now=1.0)
    assert not stored.held_back(memory.config) and memory.confirmed() == [stored]

    unruled = ObjectMemory(MergeConfig(confirm_views=1, slab_thickness=0.0))
    unruled.add([seen(partition(0), label="chair")])
    unruled.maintain(now=1.0)
    assert len(unruled.confirmed()) == 1


def test_a_lower_containment_takes_more_of_a_track_reaching_outside():
    def chair_count(containment):
        table = seeded("table", (2.0, 0.0, 0.4), (1.0, 0.6, 0.8))
        memory = ObjectMemory(MergeConfig(seed_containment=containment), tracks=[table])
        memory.add([seen(half_out_chair(), label="chair", stamp=1.0)])
        memory.maintain(now=2.0)
        return len(memory.tracks)

    assert (chair_count(0.8), chair_count(0.3)) == (2, 1)


# A movable object that moves ----------------------------------------------------------


def settle(memory, centers, start, camera=CAMERA) -> float:
    """Detections of a bottle at each centre from one camera, then a round of upkeep."""
    stamp = watch(memory, centers, camera=camera, start=start)
    memory.maintain(now=stamp)
    return stamp


def test_an_object_slid_round_a_corner_never_absorbs_an_object_in_the_corner():
    """Steps of 0.10 m keep each new place touching the last, so DBSCAN alone would keep the whole L."""
    memory = ObjectMemory()
    stamp = settle(memory, [(2.10, -1.30, 0.9)] * 3, 1.0)
    stamp = settle(memory, [HERE] * 3, stamp)
    corner, slid = memory.tracks
    corner.object_id, slid.object_id = 20, 10
    merged = []
    for x, y in ((1.80, -1.40), (1.80, -1.50), (1.90, -1.50), (2.00, -1.50), (2.10, -1.50)):
        stamp = watch(memory, [(x, y, 0.9)] * 3, start=stamp)
        merged += memory.maintain(now=stamp).merged
    stamp = watch(memory, [(2.10, -1.50, 0.9)] * (SETTLED - 3), start=stamp)  # it rests at the last place
    merged += memory.maintain(now=stamp).merged
    assert merged == [] and memory.tracks == [corner, slid]
    low, high = slid.bounds()
    assert low[0] > 1.85 and high[1] < -1.45  # only the newest places, so not the corner


def test_a_moved_object_never_absorbs_one_that_its_old_and_new_places_enclose():
    memory = ObjectMemory()
    stamp = watch(memory, [HERE] * 10)
    stamp = watch(memory, [(2.05, -1.40, 0.9)] * 10, start=stamp)
    memory.maintain(now=stamp)
    first, second = sorted(memory.tracks, key=lambda t: t.box.center[0])
    first.object_id, second.object_id = 10, 20
    merged = []
    for x, y in ((1.80, -1.45), (1.80, -1.60), (1.95, -1.60), (2.10, -1.60)):
        stamp = watch(memory, [(x, y, 0.9)] * 3, start=stamp)
        merged += memory.maintain(now=stamp).merged
    assert merged == []
    assert {t.object_id for t in memory.tracks} == {10, 20}
    assert second.box.center[:2] == pytest.approx((2.05, -1.40), abs=0.015)
    assert first.box.center[:2] == pytest.approx((2.10, -1.60), abs=0.015)


def nudge_round_a_corner(memory, stamp):
    """The bottle at HERE is slid 0.17 m one way and back, then 0.17 m the other way and back, two views a stop."""
    for arm in (((0.085, 0.0), (0.17, 0.0)), ((0.0, 0.085), (0.0, 0.17))):
        for dx, dy in arm:
            stamp = watch(memory, [(HERE[0] + dx, HERE[1] + dy, 0.9)] * 2, start=stamp)
        stamp = watch(memory, [HERE] * 3, start=stamp)
        yield memory.maintain(now=stamp), stamp


CORNER = (HERE[0] + 0.175, HERE[1] + 0.175, 0.9)  # 0.105 m from every place the bottle stood


def test_a_new_bottle_in_the_empty_corner_of_a_nudged_bottles_cloud_starts_its_own_track():
    memory = ObjectMemory()
    stamp = settle(memory, [HERE] * 10, 1.0)
    for _, stamp in nudge_round_a_corner(memory, stamp):
        pass
    [nudged] = memory.tracks
    assert nudged.box.center[:2] == pytest.approx(HERE[:2], abs=0.015)
    new = bottle(CORNER, seed=999)
    distances, _ = nudged.tree().query(new)
    assert distances.min() > 0.10
    [joined] = memory.add([seen(new, label="bottle", stamp=stamp, camera=CAMERA)])
    assert joined is not nudged


def test_a_nudged_bottle_never_absorbs_a_bottle_in_the_empty_corner_of_its_cloud():
    memory = ObjectMemory()
    stamp = settle(memory, [HERE] * 10, 1.0)
    stamp = settle(memory, [CORNER] * 3, stamp)
    nudged, corner = memory.tracks
    nudged.object_id, corner.object_id = 10, 20
    merged = []
    for result, stamp in nudge_round_a_corner(memory, stamp):
        merged += result.merged
    assert merged == [] and memory.tracks == [nudged, corner]


def test_a_thin_object_moved_twice_leaves_its_first_place():
    """A fork one voxel thick: its cloud never holds a DBSCAN cluster."""
    def fork(center, seed):
        return blob(center, (0.16, 0.004, 0.004), count=200, seed=seed)

    memory = ObjectMemory()
    stamp = 1.0
    first = (1.8, -1.3125, 0.9125)

    def look(center, count):
        nonlocal stamp
        joined = []
        for _ in range(count):
            joined += memory.add([seen(fork(center, int(stamp)), label="fork", stamp=stamp, camera=CAMERA)])
            stamp += 1
        memory.maintain(now=stamp)
        return joined

    look(first, 10)
    for y in (-1.4125, -1.5125):
        look((1.8, y, 0.9125), SETTLED)
    [moved] = memory.tracks
    assert moved.box.center[:2] == pytest.approx((1.8, -1.5125), abs=0.015)
    [joined] = look(first, 1)  # a second fork where the first one lay, 0.20 m from it
    assert joined is not moved


def test_an_object_moved_twice_in_front_of_a_still_camera_gets_a_graspable_box_at_its_newest_place():
    memory = ObjectMemory()
    stamp = 1.0
    for center in (HERE, (1.8, -1.45, 0.9), (1.92, -1.53, 0.9)):
        for _ in range(5):
            stamp = settle(memory, [center] * 4, stamp)
    [track] = memory.tracks
    assert track.box.center[:2] == pytest.approx((1.92, -1.53), abs=0.015)
    assert max(track.box.size[:2]) < 0.078
    assert track.points[:, 1].max() < -1.37  # the first place left the cloud


def test_a_bottle_carried_past_the_still_camera_between_upkeeps_stays_one_track():
    """Detections since the last upkeep count as the bottle's place, so its trail joins it."""
    memory = ObjectMemory()
    stamp = watch(memory, [HERE] * 10)
    memory.maintain(now=stamp)
    trail = [(1.8, HERE[1] - 0.07 * k, 0.9) for k in range(1, 6)]
    watch(memory, trail + [trail[-1]] * 4, start=stamp)
    box = box_of(memory)
    assert box.center[:2] == pytest.approx(trail[-1][:2], abs=0.015)


def test_a_bottle_carried_past_the_still_camera_across_an_upkeep_stays_one_track():
    """Upkeep runs every few seconds; a carry of five detections is cut by one after its second step."""
    memory = ObjectMemory()
    stamp = watch(memory, [HERE] * 10)
    memory.maintain(now=stamp)
    trail = [(1.8, HERE[1] - 0.07 * k, 0.9) for k in range(1, 6)]
    stamp = watch(memory, trail[:2], start=stamp)
    memory.maintain(now=stamp)
    stamp = watch(memory, trail[2:] + [trail[-1]] * 3, start=stamp)
    memory.maintain(now=stamp)
    assert len(memory.tracks) == 1
    [track] = memory.tracks
    assert track.box.center[:2] == pytest.approx(trail[-1][:2], abs=0.015)


def test_a_bottle_carried_in_front_of_a_still_camera_stays_one_track():
    memory = ObjectMemory()
    stamp = settle(memory, [HERE] * 10, 1.0)
    for k in range(1, 9):
        stamp = watch(memory, [(1.8, -1.30 - 0.04 * k, 0.9)], start=stamp)
        if k % 3 == 0:
            memory.maintain(now=stamp)
    settle(memory, [(1.8, -1.62, 0.9)] * 4, stamp)
    [track] = memory.tracks
    assert track.box.center[1] == pytest.approx(-1.61, abs=0.015)


@pytest.mark.parametrize("path", [[(1.8, -1.42, 0.9), HERE],
                                  [(1.8, -1.42, 0.9), (1.8, -1.54, 0.9), (1.8, -1.42, 0.9), HERE]],
                         ids=["once", "twice"])
def test_a_bottle_moved_and_moved_back_in_front_of_a_still_camera_ends_boxed_where_it_started(path):
    """Back at its place for settle_s, so its cloud forgets every place it was moved to.

    Steps of 0.12 m leave each place within dbscan_eps of the next, so only forgetting,
    not the denoising, takes them out of the cloud.
    """
    memory = ObjectMemory()
    stamp = watch(memory, [HERE] * 10)
    memory.maintain(now=stamp)
    stamp, _ = walk(memory, path[:-1], start=stamp)
    walk(memory, path[-1:], start=stamp, count=SETTLED)
    [track] = memory.tracks
    assert track.box.center[:2] == pytest.approx(HERE[:2], abs=0.015) and max(track.box.size[:2]) < 0.09
    assert np.linalg.norm(track.points[:, :2] - np.asarray(HERE[:2]), axis=1).max() < 0.06


def test_a_bottle_moved_twice_then_straight_back_in_front_of_a_still_camera_stays_one_track():
    """It stood less than settle_s at each new place, so its cloud still holds where it started."""
    memory = ObjectMemory()
    stamp = watch(memory, [HERE] * 10)
    memory.maintain(now=stamp)
    stamp, _ = walk(memory, [(1.8, -1.45, 0.9), (1.8, -1.60, 0.9)], start=stamp)
    [track] = memory.tracks
    assert track.box.center[:2] == pytest.approx((1.8, -1.60), abs=0.015)
    stamp = watch(memory, [HERE] * 4, start=stamp)
    memory.maintain(now=stamp)
    assert len(memory.tracks) == 1
    assert track.box.center[:2] == pytest.approx(HERE[:2], abs=0.015)


def hold_aside_and_put_back(held, *, phase=0.0) -> ObjectMemory:
    """A person lifts the bottle, holds it 0.2 m aside and 0.15 m up, and puts it straight back.

    At the robot's pace: a detection every 0.46 s, and upkeep every 2 s from *phase* s on.
    The bottle is seen once on its way up, *held* times in the hand, which jitters by 0.01
    m, then not at all for two detections, and eight times back on its place.
    """
    rng = np.random.default_rng(5)
    place, aside = np.asarray(HERE), np.asarray(HERE) + (0.0, -0.2, 0.15)
    centers = ([place] * 12 + [(place + aside) / 2]
               + [aside + (*rng.normal(0.0, 0.01, 2), 0.0) for _ in range(held)] + [None] * 2 + [place] * 8)
    memory = ObjectMemory()
    stamp, upkeep = 1.0, 1.0 + phase
    for i, center in enumerate(centers):
        while upkeep <= stamp:
            memory.maintain(now=upkeep)
            upkeep += 2.0
        if center is not None:
            memory.add([seen(round_bottle(center, seed=i), label="bottle", stamp=stamp, camera=CAMERA)])
        stamp += 0.46
    memory.maintain(now=stamp)
    return memory


@pytest.mark.parametrize("phase", [0.0, 0.5, 1.0, 1.5])
def test_a_bottle_held_up_aside_and_put_straight_back_stays_one_track_boxed_on_its_place(phase):
    """Held for about 1.8 s, less than settle_s: its cloud still holds its place when it comes back."""
    memory = hold_aside_and_put_back(4, phase=phase)
    [track] = memory.tracks
    assert track.box.center[:2] == pytest.approx(HERE[:2], abs=0.015)
    assert min(track.box.size[:2]) <= 0.078 and max(track.box.size[:2]) < 0.09


@pytest.mark.xfail(strict=True, reason="held longer than settle_s (5 s) after one camera saw it move, so its cloud "
                                       "forgot its place, which lies beyond match_distance of where the hand held it")
def test_a_bottle_held_up_aside_longer_than_settle_s_and_put_straight_back_stays_one_track():
    memory = hold_aside_and_put_back(14)
    assert len(memory.tracks) == 1


def test_a_bottle_lifted_straight_up_and_held_then_set_back_stays_one_track_boxed_on_its_place():
    """The hand lifts it 0.15 m, then 0.30 m, and holds it there longer than settle_s.

    Seen from the side, the lifted bottle lies apart from its place, but seen from above
    it lies on it. Only horizontal boxes that do not overlap show a move, so the cloud
    keeps the place, and the bottle set back joins it.
    """
    memory = ObjectMemory()
    stamp = settle(memory, [HERE] * 10, 1.0)
    stamp = settle(memory, [(HERE[0], HERE[1], 1.05)] * 3, stamp)
    stamp = settle(memory, [(HERE[0], HERE[1], 1.20)] * 3, stamp)
    [track] = memory.tracks
    assert track.box.center[2] == pytest.approx(1.20, abs=0.015)  # the box follows the hand
    stamp = settle(memory, [(HERE[0], HERE[1], 1.20)] * (SETTLED - 3), stamp)
    settle(memory, [HERE] * 3, stamp)
    assert memory.tracks == [track]
    assert track.box.center == pytest.approx(HERE, abs=0.015)


@pytest.mark.xfail(strict=True, reason="a move is seen only when the new place comes within move_gap_s (10 s) "
                                       "of the old one, so a bottle set down 30 s later keeps its old place")
def test_a_bottle_picked_up_and_set_down_later_forgets_where_it_stood():
    memory = ObjectMemory()
    stamp = watch(memory, [HERE] * 10)
    memory.maintain(now=stamp)
    walk(memory, [(1.8, -1.45, 0.9)], start=stamp + 30.0, count=SETTLED)
    [track] = memory.tracks
    assert track.box.center[:2] == pytest.approx((1.8, -1.45), abs=0.015)
    assert track.points[:, 1].max() < -1.4


@pytest.mark.xfail(strict=True, reason="the carry's detections push the place it left out of the recent_views newest "
                                       "before any upkeep sees spot_views of it beside the new spot, so no move is "
                                       "seen and the cloud keeps both places")
def test_a_bottle_carried_in_view_to_a_new_place_forgets_where_it_stood():
    """At the robot's pace, seen five times in the hand on its way 0.3 m aside.

    Upkeep runs after every detection, so no upkeep phase would see more.
    """
    memory = ObjectMemory()
    place, there = np.asarray(HERE), np.asarray(HERE) + (0.0, -0.3, 0.0)
    carry = [place + (there - place) * (i + 1) / 6 + (0.0, 0.0, 0.1) for i in range(5)]
    for i, center in enumerate([place] * 12 + carry + [there] * 20):
        stamp = 1.0 + 0.46 * i
        memory.add([seen(round_bottle(center, seed=i), label="bottle", stamp=stamp, camera=CAMERA)])
        memory.maintain(now=stamp)
    [track] = memory.tracks
    assert track.box.center[:2] == pytest.approx(there[:2], abs=0.015)
    assert np.linalg.norm(track.points[:, :2] - place[:2], axis=1).min() > 0.05


def stored_bottle(*, seeds=5, detections=9, last_seen=2.0) -> Track:
    """A bottle at HERE as the store loads it after a restart: a cloud and a box, and no recent views."""
    points = voxel_downsample(np.vstack([bottle(HERE, seed=s) for s in range(seeds)]), 0.025)
    return Track(key=1, layer=MOVABLE, points=points, labels={"bottle": detections}, first_seen=1.0,
                 last_seen=last_seen, n_detections=detections, n_views=detections, object_id=3,
                 box=Box(HERE, (0.07, 0.07, 0.2)), dirty=False, needs_cleanup=False)


def test_a_restarted_object_seen_from_a_still_camera_follows_after_three_views():
    stored = stored_bottle()
    memory = ObjectMemory(tracks=[stored])
    stamp = settle(memory, [(1.8, -1.15, 0.9)] * 3, 10.0)
    settle(memory, [(1.8, -1.00, 0.9)] * 3, stamp)
    assert memory.tracks == [stored]
    assert stored.box.center[:2] == pytest.approx((1.8, -1.00), abs=0.015)


def test_a_stored_bottle_loaded_without_recent_views_forgets_its_place_once_a_still_camera_sees_it_move():
    track = stored_bottle(seeds=10, detections=10, last_seen=10.0)
    memory = ObjectMemory(tracks=[track])
    walk(memory, [(1.8, -1.45, 0.9), (1.8, -1.6, 0.9)], start=20.0, count=SETTLED)
    assert memory.tracks == [track]
    assert track.box.center[:2] == pytest.approx((1.8, -1.6), abs=0.015)
    assert track.points[:, 1].max() < -1.55


def test_from_another_viewpoint_a_bottle_put_where_a_moved_one_stood_is_another_object():
    memory = ObjectMemory()
    stamp = watch(memory, [HERE] * 10)
    memory.maintain(now=stamp)
    stamp, _ = walk(memory, [(1.8, -1.45, 0.9), (1.8, -1.60, 0.9), (1.8, -1.75, 0.9)], start=stamp, count=SETTLED)
    [moved] = memory.tracks
    stamp = watch(memory, [HERE] * 3, camera=(0.9, -0.6, 1.2), start=stamp)
    memory.maintain(now=stamp)
    assert len(memory.tracks) == 2
    assert moved.box.center[:2] == pytest.approx((1.8, -1.75), abs=0.015)


# A still object while the localization drifts ----------------------------------------


def facing(points, center, camera) -> np.ndarray:
    """The half of an object that faces the camera, as one view shows it."""
    toward = np.asarray(camera[:2], dtype=float) - np.asarray(center[:2])
    toward /= np.linalg.norm(toward)
    return points[(points[:, :2] - np.asarray(center[:2])) @ toward >= -0.005]


def drive_past(memory, centers, *, start, camera_from=(0.4, -0.1)):
    """One view of a still bottle per centre, each from a new viewpoint, with an upkeep every four."""
    for i, center in enumerate(centers):
        camera = (camera_from[0] + 0.08 * i, camera_from[1] + 0.03 * i, 1.2)
        start = watch(memory, [center], camera=camera, start=start)
        if i % 4 == 3:
            memory.maintain(now=start)
    memory.maintain(now=start)
    return start


def driving(i) -> tuple[float, float, float]:
    """The camera of the i-th view while the robot drives: every view a new viewpoint."""
    return (0.4 + 0.15 * i, -0.1, 1.2)


def drive_by(memory, centers, start, first_camera=0, per_round=2) -> tuple[float, int]:
    """One detection at each centre from a moving camera, a round of upkeep every per_round views."""
    stamp, camera = start, first_camera
    for k, center in enumerate(centers):
        stamp = watch(memory, [center], camera=driving(camera), start=stamp)
        camera += 1
        if k % per_round == per_round - 1:
            memory.maintain(now=stamp)
    memory.maintain(now=stamp)
    return stamp, camera


def test_a_still_object_seen_while_driving_stays_one_track_with_a_bottle_sized_box():
    """Each view from a new camera, the localization drifting 0.01 m a view; then the robot stops, and it corrects."""
    memory = ObjectMemory()
    stamp = 1.0
    for i in range(20):
        stamp = watch(memory, [(1.8, -1.30 - 0.01 * i, 0.9)], camera=(0.4 + 0.15 * i, -0.1, 1.2), start=stamp)
        if i % 4 == 3:
            memory.maintain(now=stamp)
    [track] = memory.tracks
    assert track.box.center[:2] == pytest.approx((1.8, -1.49), abs=0.015)
    assert max(track.box.size[:2]) < 0.09
    assert track.points[:, 1].max() > -1.28  # no agreed spot: the whole drive matches
    stamp = settle(memory, [(1.8, -1.49, 0.9)] * 3, stamp, camera=(3.5, -0.1, 1.2))
    assert track.box.center[:2] == pytest.approx((1.8, -1.49), abs=0.015)
    for i in range(3):
        stamp = watch(memory, [HERE], camera=(3.7 + 0.15 * i, -0.1, 1.2), start=stamp)
    memory.maintain(now=stamp)
    assert memory.tracks == [track]
    assert track.box.center[:2] == pytest.approx(HERE[:2], abs=0.015)


def test_a_still_object_seen_while_driving_stays_one_track_when_the_drift_comes_back():
    """Every view is a new viewpoint, so the whole cloud matches: the third pass lies 0.2 m from the newest view."""
    memory = ObjectMemory()
    stamp, newest = 1.0, None
    for lap, drifts in enumerate((np.linspace(0.0, 0.1, 10), np.full(10, 0.2), np.full(10, 0.0))):
        for i, drift in enumerate(drifts):
            shift = np.array([0.0, drift, 0.0])
            camera = np.array([0.2 + 0.15 * i, 0.3 * lap, 1.2]) + shift
            points = facing(bottle(HERE, seed=int(stamp)), HERE, camera - shift) + shift
            memory.add([seen(points, label="bottle", stamp=stamp, camera=tuple(camera))])
            newest = points.mean(axis=0)
            stamp += 1
            if int(stamp) % 4 == 0:
                memory.maintain(now=stamp)
    box = box_of(memory)
    assert max(box.size[:2]) < 0.1
    assert box.center[:2] == pytest.approx(newest[:2], abs=0.02)


def test_a_still_object_whose_drift_is_corrected_back_after_a_stop_stays_one_track():
    """A smear of 0.35 m while driving, a stop at its drifted end, then the localization corrects back."""
    memory = ObjectMemory()
    stamp, camera = drive_by(memory, [(1.8, -1.30 - 0.01 * k, 0.9) for k in range(36)], 1.0, per_round=4)
    stamp = settle(memory, [(1.8, -1.65, 0.9)] * 3, stamp, camera=(3.5, -0.1, 1.2))
    [track] = memory.tracks
    for i in range(3):
        stamp = watch(memory, [HERE], camera=(3.7 + 0.15 * i, -0.1, 1.2), start=stamp)
    memory.maintain(now=stamp)
    assert memory.tracks == [track]


def test_a_diagonal_drift_smear_never_absorbs_a_bottle_off_its_diagonal():
    """Driving, the localization drifts 0.01 m a view in x and in y: no spot is agreed, so nothing trims the smear."""
    memory = ObjectMemory()
    stamp = settle(memory, [(2.10, -1.30, 0.9)] * 3, 1.0)
    [aside] = memory.tracks
    aside.object_id = 20
    centers = [(1.8 + 0.01 * k, -1.30 - 0.01 * k, 0.9) for k in range(31)]
    closest = min(float(np.min(np.linalg.norm(aside.points[:, None, :2] - bottle(c)[None, :, :2], axis=2)))
                  for c in centers)
    assert closest > 0.10  # no view of the drifting bottle comes within match_distance of the other one
    merged = []
    for k, center in enumerate(centers):
        stamp = watch(memory, [center], camera=driving(k), start=stamp)
        if k % 4 == 3:
            for track in memory.tracks:
                if track is not aside and track.object_id is None and track.confirmed(memory.config):
                    track.object_id = 10  # as the save leaves it
            merged += memory.maintain(now=stamp).merged
    assert merged == [] and len(memory.tracks) == 2


BASE = np.array([0.3, -0.1])  # the robot's base; the camera stands 0.1 m in front of it


def turned(points, theta):
    """Points as a localization turned by *theta* about the base puts them in the map."""
    c, s = math.cos(theta), math.sin(theta)
    xy = np.asarray(points, dtype=float)[:, :2] - BASE
    rotated = np.column_stack((c * xy[:, 0] - s * xy[:, 1], s * xy[:, 0] + c * xy[:, 1])) + BASE
    return np.column_stack((rotated, np.asarray(points, dtype=float)[:, 2]))


def test_a_still_bottle_stays_one_track_when_the_localization_turns_back_while_the_robot_stands():
    """AMCL's heading drifts 0.1 rad and snaps back. The bottle, 1.9 m out, moves 0.19 m; the camera 0.01 m."""
    memory = ObjectMemory()
    thetas = [0.0] * 10 + list(np.linspace(0.0, 0.1, 21)[1:]) + [0.1] * 10 + [0.0] * 6
    stamp = 1.0
    for i, theta in enumerate(thetas):
        camera = turned([CAMERA], theta)[0]
        assert np.linalg.norm(camera - np.asarray(CAMERA)) < 0.05  # one viewpoint all along
        memory.add([seen(turned(bottle(HERE, seed=i), theta), label="bottle", stamp=stamp, camera=tuple(camera))])
        stamp += 1
        if i % 3 == 2 or i == 39:
            memory.maintain(now=stamp)
    memory.maintain(now=stamp)
    assert len(memory.tracks) == 1
    [track] = memory.tracks
    assert track.box.center[:2] == pytest.approx(HERE[:2], abs=0.015)


def test_a_still_bottle_seen_from_one_pick_pose_on_three_visits_stays_one_track():
    """Navigation brings the camera back to within 0.03 m of the same map pose; the localization error differs."""
    memory = ObjectMemory()
    stamp = 1.0
    for offset, nudge in ((0.0, (0.0, 0.0)), (0.10, (0.02, 0.01)), (-0.08, (-0.01, 0.02))):
        camera = (CAMERA[0] + nudge[0], CAMERA[1] + nudge[1], CAMERA[2])
        stamp = watch(memory, [(1.8, HERE[1] + offset, 0.9)] * 6, camera=camera, start=stamp)
        memory.maintain(now=stamp)
        stamp += 100.0  # away from the table between visits
    [track] = memory.tracks
    # Graspable where the newest visit sees it, as wide as the box of one visit.
    assert track.box.center[:2] == pytest.approx((1.8, HERE[1] - 0.08), abs=0.015)
    assert max(track.box.size[:2]) < 0.09
    # The cloud keeps the earlier visits: no visit forgot the place another one saw.
    assert track.points[:, 1].max() > HERE[1] + 0.05


STOP = (1.2, -0.5, 1.2)  # where the robot stops to pick, 0.6 m from the bottle


def drive_toward_the_stop(memory, *, start):
    """Views from a driving robot whose localization drifts the bottle by up to 0.1 m in y."""
    stamp = start
    for i, drift in enumerate(np.linspace(0.0, 0.1, 10)):
        camera = (0.2 + 0.08 * i, -0.1 + drift, 1.2)
        memory.add([seen(bottle((1.8, -1.3 + drift, 0.9), seed=i), label="bottle", stamp=stamp, camera=camera)])
        stamp += 1
        if i % 4 == 3:
            memory.maintain(now=stamp)
    memory.maintain(now=stamp)
    return stamp


def test_one_stray_detection_where_the_robot_stops_does_not_split_the_object():
    """The first mask at the stop lands 0.19 m off: on the drifted edge of the cloud, not on the bottle."""
    memory = ObjectMemory()
    stamp = drive_toward_the_stop(memory, start=1.0)
    [track] = memory.tracks
    stray = (1.8, -1.11, 0.9)
    memory.add([seen(bottle(stray, seed=99), label="bottle", stamp=stamp, camera=STOP)])
    assert len(memory.tracks) == 1 and track.n_detections == 11  # the stray joined
    memory.maintain(now=stamp + 1)
    stamp = watch(memory, [HERE] * 6, camera=STOP, start=stamp + 1)
    memory.maintain(now=stamp)
    assert len(memory.tracks) == 1
    assert track.box.center[:2] == pytest.approx(HERE[:2], abs=0.015)


def top_half(center, seed):
    points = bottle(center, seed)
    return points[points[:, 2] > center[2]]


@pytest.mark.parametrize("shift", ["nudged 5 cm", "lower half hidden by a hand", "localization corrected"])
def test_a_bottle_seen_while_driving_stays_one_object_after_a_still_camera_sees_it_shift(shift):
    """The robot drives up (0.2 m of drift), stops, sees the bottle shift, then drives back along its route."""
    memory = ObjectMemory()
    stamp = drive_past(memory, [(1.8, -1.3 - 0.2 * i / 11, 0.9) for i in range(12)], start=1.0)
    stop, there = (3.0, 0.5, 1.2), (1.8, -1.5, 0.9)
    stamp = watch(memory, [there] * 5, camera=stop, start=stamp)
    memory.maintain(now=stamp)
    back = -1.3
    if shift == "lower half hidden by a hand":
        for k in range(3):
            memory.add([seen(top_half(there, 200 + k), label="bottle", stamp=stamp, camera=stop)])
            stamp += 1
        memory.maintain(now=stamp)
        stamp = watch(memory, [there] * 3, camera=stop, start=stamp)
    elif shift == "nudged 5 cm":
        stamp = watch(memory, [(1.8, -1.55, 0.9)] * 3, camera=stop, start=stamp)
        back = -1.35
    else:  # a yaw correction moves the camera 0.01 m and the bottle 0.06 m in the map
        stamp = watch(memory, [(1.8, -1.56, 0.9)] * 3, camera=(3.0, 0.51, 1.2), start=stamp)
        back = -1.36
    memory.maintain(now=stamp)
    drive_past(memory, [(1.8, back, 0.9)] * 4, start=stamp)
    assert len(memory.tracks) == 1


def test_two_bottles_that_share_a_track_never_make_it_forget_the_drift_it_was_seen_with():
    """Seen while driving (0.2 m drift), then both bottles of a pair 0.15 m apart are seen together from a stop."""
    memory = ObjectMemory()
    stamp = drive_past(memory, [(1.8, -1.3 - 0.2 * i / 11, 0.9) for i in range(12)], start=1.0)
    [track] = memory.tracks
    stop = (3.0, 0.5, 1.2)
    for k in range(6):
        memory.add([seen(bottle((1.8, -1.5, 0.9), seed=900 + k), label="bottle", stamp=stamp, camera=stop),
                    seen(bottle((1.8, -1.65, 0.9), seed=950 + k), label="bottle", stamp=stamp, camera=stop)])
        stamp += 1
        if k % 3 == 2:
            memory.maintain(now=stamp)
    assert memory.tracks == [track]  # the pair joined one track (match_distance 0.10)
    drive_past(memory, [(1.8, -1.3, 0.9)] * 4, start=stamp)
    assert memory.tracks == [track]


@pytest.mark.xfail(strict=True, reason="matching no longer uses the box around a movable cloud, so a view at the "
                                       "centre of a 0.2 m ring of drifted views is beyond match_distance of every "
                                       "point and starts a second track")
def test_a_still_bottle_stays_one_object_when_localization_returns_inside_the_drift_it_made():
    """Driving round it, the localization error turns 270 degrees at 0.2 m; then it is corrected."""
    memory = ObjectMemory()
    centers = []
    for i in range(24):
        angle = math.radians(-135 + 270 * i / 23) + math.pi
        centers.append((HERE[0] + 0.2 * math.cos(angle), HERE[1] + 0.2 * math.sin(angle), 0.9))
    stamp = drive_past(memory, centers, start=1.0)
    for k in range(4):
        memory.add([seen(bottle((HERE[0], HERE[1] + 0.01 * k, 0.9), seed=99 + k), label="bottle", stamp=stamp,
                         camera=(2.5 + 0.1 * k, -0.1, 1.2))])
        stamp += 1
        memory.maintain(now=stamp)
    assert len(memory.tracks) == 1


def test_a_bottle_moved_twice_while_the_robot_drives_stays_one_track_that_follows_it():
    """Each move of 0.15 m joins the track; the robot never stands still, so no spot is ever agreed."""
    memory = ObjectMemory()
    stamp, camera = drive_by(memory, [HERE] * 10, 1.0, per_round=4)
    [track] = memory.tracks
    stamp, camera = drive_by(memory, [(1.8, -1.45, 0.9)] * 4, stamp, camera)
    after_first_move = round(track.box.center[1], 2)
    drive_by(memory, [(1.8, -1.60, 0.9)] * 4, stamp, camera)
    # The box follows the first move, and the second move still joins the same track.
    assert (after_first_move, len(memory.tracks)) == (-1.45, 1)
    assert track.box.center[:2] == pytest.approx((1.8, -1.60), abs=0.015)


@pytest.mark.parametrize("step", [-0.15, 0.15], ids=["toward -y", "toward +y"])
def test_a_bottle_moved_while_the_robot_drives_gets_its_box_at_the_new_place_whichever_way_it_moved(step):
    """Four views of the new place between two rounds of upkeep, enough to fill as many voxels as the old one."""
    memory = ObjectMemory()
    stamp, camera = drive_by(memory, [HERE] * 10, 1.0, per_round=4)
    drive_by(memory, [(1.8, HERE[1] + step, 0.9)] * 8, stamp, camera, per_round=4)
    [track] = memory.tracks
    assert track.box.center[1] == pytest.approx(HERE[1] + step, abs=0.015)


def test_a_bottle_moved_while_the_robot_drives_never_gets_the_box_of_its_old_smear():
    """Seen while the localization drifts 0.005 m a view, then 0.155 m from the smear's end, from moving cameras."""
    memory = ObjectMemory()
    stamp, camera = drive_by(memory, [(1.8, -1.30 - 0.005 * k, 0.9) for k in range(10)], 1.0, per_round=4)
    drive_by(memory, [(1.8, -1.50, 0.9)] * 4, stamp, camera)
    [track] = memory.tracks
    assert max(track.box.size[:2]) < 0.09  # never the smear of the old place
    assert track.box.center[:2] == pytest.approx((1.8, -1.50), abs=0.015)


def test_a_stored_object_seen_while_driving_after_a_restart_follows_its_newest_views():
    """After a restart the localization puts the bottle 0.15 m, then 0.30 m, from where the store holds it."""
    stored = stored_bottle()
    memory = ObjectMemory(tracks=[stored])
    stamp, camera = drive_by(memory, [(1.8, -1.15, 0.9)] * 4, 10.0)
    after_first_shift = round(stored.box.center[1], 2)
    drive_by(memory, [(1.8, -1.00, 0.9)] * 4, stamp, camera)
    assert (after_first_shift, len(memory.tracks)) == (-1.15, 1)


# A move settles only where it was seen ---------------------------------------------------

PAUSE = (3.0, 0.5, 1.2)  # where the driving robot stops for a while, far from every camera of the drive
THERE = (1.8, -1.42, 0.9)  # 0.12 m from HERE: a move that still joins the track


def drive_up_and_watch_a_lift(memory) -> tuple[float, int]:
    """The robot drives up while its localization drifts the bottle from y -1.30 to -1.50, and stops.

    From the stop it sees the bottle three times, then lifted 0.12 m aside for three
    detections (2 s), so one viewpoint saw it move, and the move waits for settle_s.
    """
    stamp, camera = drive_by(memory, [(1.8, -1.30 - 0.2 * k / 9, 0.9) for k in range(10)], 1.0, per_round=4)
    stamp = settle(memory, [(1.8, -1.50, 0.9)] * 3, stamp, camera=PAUSE)
    stamp = settle(memory, [(1.8, -1.62, 0.9)] * 3, stamp, camera=PAUSE)
    return stamp, camera


def test_a_view_from_another_viewpoint_never_settles_a_move_nor_forgets_the_drift():
    """Put back while unseen, the bottle is seen once more as the robot drives on, settle_s after the lift."""
    memory = ObjectMemory()
    stamp, camera = drive_up_and_watch_a_lift(memory)
    stamp, camera = drive_by(memory, [(1.8, -1.50, 0.9)], stamp + 2.5, camera)
    [track] = memory.tracks
    assert track.points[:, 1].max() > -1.3  # the start of the drift is still in the cloud
    drive_by(memory, [(1.8, -1.30, 0.9)] * 3, stamp, camera)  # the localization comes back
    assert memory.tracks == [track]


def test_another_viewpoint_that_sees_the_bottle_where_it_arrived_never_settles_the_move():
    """Put back while unseen, the bottle is seen from a second stop whose localization puts it where it was held."""
    memory = ObjectMemory()
    stamp, camera = drive_up_and_watch_a_lift(memory)
    stamp = settle(memory, [(1.8, -1.62, 0.9)] * 3, stamp + 2.5, camera=(3.2, 0.5, 1.2))
    [track] = memory.tracks
    assert track.box.center[:2] == pytest.approx((1.8, -1.62), abs=0.015)
    assert track.points[:, 1].max() > -1.3


def test_one_view_from_the_viewpoint_that_saw_the_move_never_settles_it():
    """Put back while unseen; the robot drives round it and back to the same pose, and sees one stray mask where it was held."""
    memory = ObjectMemory()
    stamp = settle(memory, [HERE] * 10, 1.0)
    stamp = settle(memory, [THERE] * 3, stamp)
    stamp, _ = drive_by(memory, [HERE] * 8, stamp)  # the drive's views push the oldest of the move's three out
    settle(memory, [THERE], stamp)  # and the stray mask a second, so one is left beside it
    [track] = memory.tracks
    assert track.points[:, 1].max() > -1.3


def test_a_bottle_put_back_unseen_after_more_than_move_gap_s_keeps_the_drift_it_was_seen_with():
    """The stop sees the bottle back at its place 13 s after the lift: no move it saw, and not the place it came to."""
    memory = ObjectMemory()
    stamp, camera = drive_up_and_watch_a_lift(memory)
    stamp = settle(memory, [(1.8, -1.50, 0.9)] * 3, stamp + 12.0, camera=PAUSE)
    [track] = memory.tracks
    assert track.box.center[:2] == pytest.approx((1.8, -1.50), abs=0.015)
    assert track.points[:, 1].max() > -1.3
    drive_by(memory, [(1.8, -1.30, 0.9)] * 3, stamp, camera)
    assert memory.tracks == [track]


def test_a_bottle_put_back_unseen_keeps_its_place_when_it_is_set_down_later_where_it_was_held():
    """A move that no viewpoint saw within move_gap_s keeps every place, as before ADR-0032."""
    memory = ObjectMemory()
    stamp = settle(memory, [HERE] * 10, 1.0)
    stamp = settle(memory, [THERE] * 3, stamp)  # one camera saw it move
    stamp = settle(memory, [HERE] * 3, stamp + 12.0)  # put back unseen, more than move_gap_s later
    settle(memory, [THERE] * SETTLED, stamp + 12.0)  # and set down again where it was held
    [track] = memory.tracks
    assert track.box.center[:2] == pytest.approx(THERE[:2], abs=0.015)
    assert track.points[:, 1].max() > -1.3


def test_one_stray_detection_from_another_viewpoint_never_drops_the_place_a_bottle_was_put_back_on():
    """Held aside for 2 s and put back while unseen; settle_s after the move, another viewpoint sees one stray mask there."""
    memory = ObjectMemory()
    stamp = settle(memory, [HERE] * 10, 1.0)
    stamp = settle(memory, [THERE] * 3, stamp)
    stamp = settle(memory, [THERE], stamp + 3.5, camera=(0.9, -0.6, 1.2))
    [track] = memory.tracks
    assert track.points[:, 1].max() > -1.3
    settle(memory, [HERE] * 3, stamp)
    assert memory.tracks == [track]
    assert track.box.center[:2] == pytest.approx(HERE[:2], abs=0.015)


def test_a_move_seen_before_a_merge_into_a_stored_object_still_forgets_the_place_it_left():
    """The track that saw the move is not stored yet, and a stored object whose cloud holds both places takes it."""
    memory = ObjectMemory()
    stamp = settle(memory, [HERE] * 10, 1.0)
    stamp = settle(memory, [THERE] * 3, stamp)
    [mover] = memory.tracks
    stored = Track(key=50, layer=MOVABLE, points=mover.points.copy(), labels={"bottle": 20}, first_seen=0.0,
                   last_seen=0.5, n_detections=20, n_views=20, object_id=50, box=Box(HERE, (0.07, 0.19, 0.2)),
                   dirty=False, needs_cleanup=False)
    memory.tracks.append(stored)
    memory.maintain(now=stamp)
    assert memory.tracks == [stored]
    settle(memory, [THERE] * SETTLED, stamp)
    assert memory.tracks == [stored]
    assert stored.box.center[:2] == pytest.approx(THERE[:2], abs=0.015)
    assert stored.points[:, 1].max() < -1.37


def test_a_merged_track_keeps_the_newer_of_two_waiting_moves():
    """Two tracks of one bottle each saw a move, their arrivals 19 s apart.

    The first track's newest view comes 17 s, more than move_gap_s, before the second
    track's arrival, so the merge sees no move between their places.
    """
    stored = ObjectMemory()
    stamp = settle(stored, [HERE] * 10, 1.0)
    settle(stored, [THERE] * 3, stamp)
    [first] = stored.tracks
    first.object_id = 10
    later = ObjectMemory()
    stamp = settle(later, [THERE] * 10, 20.0)
    stamp = settle(later, [(1.8, -1.54, 0.9)] * 3, stamp)
    [second] = later.tracks
    second.key = 2  # keys are unique within one memory
    memory = ObjectMemory(tracks=[first, second])
    memory.maintain(now=stamp)
    assert memory.tracks == [first]
    settle(memory, [(1.8, -1.54, 0.9)] * SETTLED, stamp)
    assert first.box.center[:2] == pytest.approx((1.8, -1.54), abs=0.015)
    assert first.points[:, 1].max() < -1.49


def test_a_merge_with_one_view_from_another_viewpoint_never_settles_a_move():
    """A track with one detection from another camera merges into the track whose move waits for settle_s."""
    memory = ObjectMemory()
    stamp, _ = drive_up_and_watch_a_lift(memory)
    [track] = memory.tracks
    memory.tracks.append(movable(99, views((1.8, -1.50, 0.9), [stamp + 3.0], camera=(0.9, -0.6, 1.2))))
    memory.maintain(now=stamp + 3.0)
    assert memory.tracks == [track]
    assert track.points[:, 1].max() > -1.3


def test_a_move_settles_once_it_has_stood_settle_s_where_the_same_viewpoint_saw_it_arrive():
    """The baseline of the tests above: the same camera, the same place, settle_s later."""
    memory = ObjectMemory()
    stamp, _ = drive_up_and_watch_a_lift(memory)
    settle(memory, [(1.8, -1.62, 0.9)] * 3, stamp, camera=PAUSE)
    [track] = memory.tracks
    assert track.box.center[:2] == pytest.approx((1.8, -1.62), abs=0.015)
    assert track.points[:, 1].max() < -1.57


@pytest.mark.xfail(strict=True, reason="two cameras further apart than viewpoint_distance share the recent_views (10) "
                                       "newest detections, so neither holds spot_views of both places at once, and no "
                                       "move is seen")
def test_a_bottle_moved_in_front_of_two_alternating_cameras_forgets_where_it_stood():
    memory = ObjectMemory()
    cameras = [CAMERA, (0.4, 0.2, 1.2)]
    stamp = 1.0
    for place, count in ((HERE, 10), (THERE, 2 * SETTLED)):
        for i in range(count):
            stamp = watch(memory, [place], camera=cameras[i % 2], start=stamp)
            memory.maintain(now=stamp)
    [track] = memory.tracks
    assert track.box.center[:2] == pytest.approx(THERE[:2], abs=0.015)
    assert track.points[:, 1].max() < -1.37


@pytest.mark.xfail(strict=True, reason="a merge keeps only the newer of two waiting moves, so when the older one came "
                                       "from another viewpoint, that viewpoint never settles its own move, and the "
                                       "place it saw the bottle leave stays in the cloud until the newer move "
                                       "settles")
def test_a_merged_track_forgets_where_it_stood_once_the_camera_that_saw_its_older_move_watches_it_settle():
    """Built as test_a_merged_track_keeps_the_newer_of_two_waiting_moves, but seen by two cameras.

    The second track saw its move from another camera, and the merge keeps that newer
    move. The first track's camera then watches the bottle where its own move arrived
    for 12 s.
    """
    stored = ObjectMemory()
    stamp = settle(stored, [HERE] * 10, 1.0)
    settle(stored, [THERE] * 3, stamp)
    [first] = stored.tracks
    first.object_id = 10
    later = ObjectMemory()
    side = (0.9, -0.6, 1.2)
    stamp = settle(later, [THERE] * 10, 20.0, camera=side)
    stamp = settle(later, [(1.8, -1.54, 0.9)] * 3, stamp, camera=side)
    [second] = later.tracks
    second.key = 2  # keys are unique within one memory
    memory = ObjectMemory(tracks=[first, second])
    memory.maintain(now=stamp)
    assert memory.tracks == [first]
    settle(memory, [THERE] * 2 * SETTLED, stamp)
    assert first.box.center[:2] == pytest.approx(THERE[:2], abs=0.015)
    assert first.points[:, 1].max() < -1.37


@pytest.mark.xfail(strict=True, reason="a waiting move has no time bound, so the camera that saw it, back after more "
                                       "than move_gap_s with a localization that puts the bottle where it arrived, "
                                       "settles it although the bottle was put back unseen, and the cloud forgets "
                                       "the place it stands")
def test_a_bottle_put_back_unseen_and_seen_where_it_was_held_on_a_later_visit_stays_one_track():
    """Held 0.20 m aside for three detections, then put straight back unseen as the robot leaves.

    The robot comes back to the same camera pose 26 s later, more than move_gap_s.
    This visit's localization puts the bottle 0.20 m off, where it was held (a 6
    degree yaw error at 1.84 m). Then the localization corrects.
    """
    memory = ObjectMemory()
    stamp = settle(memory, [HERE] * 10, 1.0)
    stamp = settle(memory, [(1.8, -1.40, 0.9)], stamp)  # on its way up
    settle(memory, [(1.8, -1.50, 0.9)] * 3, stamp)  # held aside: one camera saw it move
    stamp = settle(memory, [(1.8, -1.50, 0.9)] * 3, 40.0)  # the later visit
    [track] = memory.tracks
    assert track.points[:, 1].max() > -1.3  # the place it stands is still in the cloud
    settle(memory, [HERE] * 3, stamp + 5.0)
    assert memory.tracks == [track]


@pytest.mark.xfail(strict=True, reason="a settle rebuilds the cloud from only the views since the arrival that are not "
                                       "apart from the settled spot, so another viewpoint's views since then, seen "
                                       "through another localization, leave the cloud, and its next view starts a "
                                       "second track")
def test_a_settle_keeps_the_views_another_viewpoint_had_of_the_bottle_while_it_waited():
    """The stop sees the bottle lifted aside, and a second stop 0.4 m away sees it twice.

    The second stop's localization puts the bottle 0.22 m off. Back at the first stop,
    the move settles. Then the second stop sees the bottle again.
    """
    memory = ObjectMemory()
    stamp, _ = drive_up_and_watch_a_lift(memory)
    second_stop = (PAUSE[0] + 0.4, PAUSE[1], PAUSE[2])
    stamp = settle(memory, [(1.8, -1.40, 0.9)] * 2, stamp, camera=second_stop)
    stamp = settle(memory, [(1.8, -1.62, 0.9)] * 3, stamp, camera=PAUSE)
    [track] = memory.tracks
    assert track.box.center[:2] == pytest.approx((1.8, -1.62), abs=0.015)
    assert (track.points[:, 1] > -1.44).any()  # where the second stop saw it is still in the cloud
    settle(memory, [(1.8, -1.40, 0.9)] * 3, stamp, camera=second_stop)
    assert memory.tracks == [track]


# Strays, neighbours and large objects --------------------------------------------------


def test_one_stray_detection_at_the_vacated_spot_moves_neither_the_box_nor_the_cloud():
    """The bottle was moved 0.15 m and stays there; one detection at the old place, from the same camera."""
    memory = ObjectMemory()
    there = (1.8, -1.45, 0.9)
    stamp = settle(memory, [HERE] * 10, 1.0)
    stamp = settle(memory, [there] * 3, stamp)
    [track] = memory.tracks
    assert track.box.center[:2] == pytest.approx(there[:2], abs=0.015)
    settle(memory, [HERE], stamp)
    assert track.box.center[:2] == pytest.approx(there[:2], abs=0.015)
    assert track.points[:, 1].min() < -1.40  # the place where the bottle stands is still in the cloud


def test_one_stray_detection_at_the_vacated_spot_while_a_move_settles_is_forgotten_with_it():
    """The same camera sees one mask at the old place 1 s after the move, and the bottle stays at the new one."""
    memory = ObjectMemory()
    stamp = settle(memory, [HERE] * 10, 1.0)
    stamp = settle(memory, [THERE] * 3, stamp)
    stamp = settle(memory, [HERE], stamp)
    settle(memory, [THERE] * SETTLED, stamp)
    [track] = memory.tracks
    assert track.box.center[:2] == pytest.approx(THERE[:2], abs=0.015)
    assert track.points[:, 1].max() < -1.37


def test_an_agreed_move_drops_the_old_place_and_an_unlike_object_there_starts_its_own_track():
    """A second bottle at the vacated spot, while the first stays in view, looks unlike it (cosine 0.8)."""
    rng = np.random.default_rng(7)
    first = unit(rng.normal(size=512))
    other = unit(rng.normal(size=512))
    second = unit(0.8 * first + 0.6 * unit(other - np.dot(other, first) * first))
    there = (1.8, -1.45, 0.9)
    memory = ObjectMemory()
    stamp = 1.0
    for center, count in ((HERE, 10), (there, SETTLED)):
        for _ in range(count):
            memory.add([seen(bottle(center, seed=int(stamp)), label="bottle", stamp=stamp, camera=CAMERA,
                             embedding=first)])
            stamp += 1
        memory.maintain(now=stamp)
    [moved] = memory.tracks
    assert moved.points[:, 1].max() < -1.37
    for i in range(4):
        memory.add([seen(bottle(there, seed=600 + i), label="bottle", stamp=stamp, camera=CAMERA, embedding=first),
                    seen(bottle(HERE, seed=700 + i), label="bottle", stamp=stamp, camera=CAMERA, embedding=second)])
        stamp += 1
    memory.maintain(now=stamp)
    assert len(memory.tracks) == 2
    assert moved.box.center[:2] == pytest.approx(there[:2], abs=0.015)
    assert memory.tracks[1].box.center[:2] == pytest.approx(HERE[:2], abs=0.015)


@pytest.mark.xfail(strict=True, reason="a bottle 0.15 m from the moved one still has a quarter of its points within "
                                       "match_distance of its cloud, and with the same label that is enough to join")
def test_a_second_bottle_at_a_vacated_spot_starts_its_own_track_without_embeddings():
    """The moved bottle stood settle_s at its new place, so its cloud no longer holds the vacated spot."""
    memory = ObjectMemory()
    stamp = settle(memory, [HERE] * 10, 1.0)
    stamp = settle(memory, [(1.8, -1.45, 0.9)] * SETTLED, stamp)
    [moved] = memory.tracks
    [joined] = memory.add([seen(bottle(HERE, seed=300), label="bottle", stamp=stamp, camera=CAMERA)])
    assert joined is not moved


@pytest.mark.parametrize("gap", [0.06, 0.09, 0.12])
def test_two_bottles_side_by_side_keep_a_bottle_sized_box_on_one_of_them(gap):
    memory = ObjectMemory()
    pair = [HERE, (1.8, -1.3 - gap, 0.9)]
    for k in range(12):
        centers = pair if k % 2 == 0 else pair[::-1]
        memory.add([seen(round_bottle(c, 10 * k + i, count=300, radius=0.035), label="bottle", stamp=float(k + 1),
                         camera=CAMERA) for i, c in enumerate(centers)])
        if k % 3 == 2:
            memory.maintain(now=float(k + 1))
            [track] = memory.tracks
            assert max(track.box.size[:2]) < 0.078
            assert min(abs(track.box.center[1] - c[1]) for c in pair) < 0.01


def test_two_bottles_side_by_side_each_keep_a_box_the_hand_can_grasp():
    memory = ObjectMemory()
    left, right = HERE, (1.8, -1.39, 0.9)
    for i in range(12):
        pair = [left, right] if i % 3 else [right, left]
        memory.add([seen(bottle(p, seed=10 * i + j), label="bottle", stamp=1.0 + i, camera=CAMERA)
                    for j, p in enumerate(pair)])
        if i % 4 == 3:
            memory.maintain(now=2.0 + i)
            assert all(max(track.box.size[:2]) < 0.09 for track in memory.tracks)


def test_a_bottle_that_appears_beside_another_in_one_array_is_not_the_other_moving_there():
    """Bottle X stands alone, bottle Y appears 0.12 m away in the same array, and X is hidden after it.

    One camera saw X at its place and Y at its own at one instant, so X did not move: the
    place left must end before the spot begins, not at the same stamp. The two share a
    track, since 0.12 m lies within match_distance, and its cloud keeps X's place.
    """
    memory = ObjectMemory()
    y_place = (1.8, -1.42, 0.9)
    stamp = watch(memory, [HERE] * 3)
    memory.add([seen(bottle(HERE, seed=50), label="bottle", stamp=stamp, camera=CAMERA),
                seen(bottle(y_place, seed=51), label="bottle", stamp=stamp, camera=CAMERA)])
    stamp = watch(memory, [y_place] * 2, start=stamp + 1)
    memory.maintain(now=stamp)  # the spot at Y is agreed beside four views of X
    # Y stays in view until X's views have left the recent views and it has stood settle_s,
    # so a move seen above would have forgotten X's place by now.
    stamp = watch(memory, [y_place] * MergeConfig().recent_views, start=stamp)
    memory.maintain(now=stamp)
    [track] = memory.tracks
    assert track.box.center[:2] == pytest.approx(y_place[:2], abs=0.015)
    assert track.points[:, 1].max() > -1.3


def test_the_measured_jitter_of_a_still_camera_keeps_a_graspable_box():
    """Centres scattered 0.003 m a side: nine in ten within about 0.006 m, as measured on the robot."""
    memory = ObjectMemory()
    rng = np.random.default_rng(3)
    for k in range(30):
        dx, dy = rng.normal(0, 0.003, 2)
        memory.add([seen(round_bottle((HERE[0] + dx, HERE[1] + dy, 0.9), k, count=300, radius=0.035),
                         label="bottle", stamp=float(k + 1), camera=CAMERA)])
        if k % 3 == 2:
            memory.maintain(now=float(k + 1))
            assert max(memory.tracks[0].box.size[:2]) < 0.078


def bag_seen_round_then_from_the_front(faces) -> tuple[ObjectMemory, float]:
    """A bag walked round three times, each face from a new viewpoint, then watched three times from the front."""
    memory = ObjectMemory()
    stamp = 1.0
    for _ in range(3):
        for face in ("front", "side", "back"):
            center, size = faces[face]
            memory.add([seen(blob(center, size, count=1500, seed=int(stamp)), label="bag", stamp=stamp,
                             camera=(0.4 + 0.2 * stamp, -0.1, 1.2))])
            stamp += 1
    for _ in range(3):
        center, size = faces["front"]
        memory.add([seen(blob(center, size, count=1500, seed=int(stamp)), label="bag", stamp=stamp,
                         camera=(1.8, -0.5, 1.2))])
        stamp += 1
    memory.maintain(now=stamp)
    return memory, stamp


@pytest.mark.parametrize(
    "faces",
    [
        {"front": ((1.8, -1.15, 0.3), (0.30, 0.01, 0.4)), "side": ((1.95, -1.30, 0.3), (0.01, 0.30, 0.4)),
         "back": ((1.8, -1.45, 0.3), (0.30, 0.01, 0.4))},
        {"front": ((1.8, -1.15, 0.3), (0.10, 0.01, 0.4)), "side": ((1.85, -1.325, 0.3), (0.01, 0.35, 0.4)),
         "back": ((1.8, -1.50, 0.3), (0.10, 0.01, 0.4))},
    ],
    ids=["0.30 m wide and deep", "0.10 m wide and 0.35 m deep"],
)
def test_a_large_object_keeps_the_sides_other_viewpoints_saw_and_is_one_track_from_behind(faces):
    memory, stamp = bag_seen_round_then_from_the_front(faces)
    [bag] = memory.tracks
    assert bag.points[:, 1].min() < faces["back"][0][1] + 0.01
    center, size = faces["back"]
    memory.add([seen(blob(center, size, count=1500, seed=int(stamp)), label="bag", stamp=stamp,
                     camera=(1.8, -2.2, 1.2))])
    memory.maintain(now=stamp + 1)
    assert memory.tracks == [bag]


SUITCASE = np.array([1.8, -1.3, 0.3])


def suitcase_face(kind, seed, part=None):
    """The front, side or back face of a 0.4 m suitcase; *part* keeps the left or right three quarters."""
    rng = np.random.default_rng(seed)
    u, v = rng.random(800) - 0.5, rng.random(800) - 0.5
    if part is not None:
        u = u * 0.75 + (0.125 if part == "right" else -0.125)
    across, depth = u * 0.4, np.full(800, 0.2)
    face = {"front": (across, -depth), "back": (across, depth), "side": (depth, across)}[kind]
    return SUITCASE + np.column_stack((*face, v * 0.3)) + rng.normal(0.0, 0.005, (800, 3))


def test_a_large_movable_object_keeps_its_far_side_while_its_masks_jitter_in_front_of_a_still_camera():
    front, side, back = (1.8, -2.5, 1.0), (3.0, -1.3, 1.0), (1.8, -0.1, 1.0)
    memory = ObjectMemory()
    stamp = 1.0
    for kind, camera in (("front", front), ("side", side), ("back", back)):
        for _ in range(4):
            memory.add([seen(suitcase_face(kind, int(stamp)), label="suitcase", stamp=stamp, camera=camera)])
            stamp += 1
        memory.maintain(now=stamp)
    assert len(memory.tracks) == 1
    for i in range(10):
        part = "left" if i % 2 else "right"
        memory.add([seen(suitcase_face("front", 100 + i, part), label="suitcase", stamp=stamp, camera=front)])
        stamp += 1
        if i % 4 == 3:
            memory.maintain(now=stamp)
    memory.maintain(now=stamp)
    for i in range(3):
        memory.add([seen(suitcase_face("back", 200 + i), label="suitcase", stamp=stamp, camera=back)])
        stamp += 1
    memory.maintain(now=stamp)
    assert len(memory.tracks) == 1


# States ------------------------------------------------------------------------

HAND = "openarm_right_hand_tcp"


def bottle_track(object_id, *, n_detections=5, state=PRESENT, p_exist=0.9, center=HERE) -> Track:
    """Stored bottle *object_id* at *center*, as load_tracks gives it back."""
    points = voxel_downsample(bottle(center, seed=object_id), 0.025)
    return Track(key=object_id, layer=MOVABLE, points=points, labels={"bottle": n_detections}, first_seen=1.0,
                 last_seen=2.0, n_detections=n_detections, n_views=n_detections, object_id=object_id,
                 box=upright_box(points, percentile=2.0, minimum=0.025), state=state, p_exist=p_exist,
                 dirty=False, needs_cleanup=False)


def test_a_grasp_keeps_the_cloud_and_records_the_hand():
    cup = bottle_track(3, p_exist=0.5)
    points = cup.points.copy()
    memory = ObjectMemory(tracks=[cup])
    assert memory.apply_state(3, HELD, 10.0, gripper_frame=HAND) is cup
    assert (cup.state, cup.gripper_frame, cup.held_since, cup.p_exist) == (HELD, HAND, 10.0, 0.9)
    assert np.array_equal(cup.points, points) and cup.box is not None
    # The caller recorded the change in the store, so no save is owed.
    assert not cup.dirty and cup.state_changes == []


def test_a_held_track_takes_no_detection_of_the_place_it_was_taken_from():
    cup = bottle_track(3)
    memory = ObjectMemory(tracks=[cup])
    memory.apply_state(3, HELD, 10.0, gripper_frame=HAND)
    watch(memory, [HERE] * 2, start=11.0)
    held, fresh = memory.tracks
    assert held is cup and held.n_detections == 5
    assert (fresh.state, fresh.n_detections) == (PRESENT, 2)


def test_a_held_track_merges_with_no_track_that_overlaps_its_cloud():
    held, other = bottle_track(3), bottle_track(4)
    memory = ObjectMemory(tracks=[held, other])
    memory.apply_state(3, HELD, 10.0, gripper_frame=HAND)
    result = memory.maintain(now=11.0)
    assert result.merged == []
    assert [t.object_id for t in memory.tracks] == [3, 4]


def test_out_of_the_hand_a_track_is_missing_without_geometry_and_the_object_starts_a_new_track():
    cup = bottle_track(3)
    memory = ObjectMemory(tracks=[cup])
    memory.apply_state(3, HELD, 10.0, gripper_frame=HAND)
    assert memory.apply_state(3, MISSING, 20.0) is cup
    assert (cup.state, cup.gripper_frame, cup.held_since, cup.p_exist) == (MISSING, None, None, 0.1)
    assert len(cup.points) == 0 and cup.box is None
    stamp = watch(memory, [HERE] * 3, start=21.0)
    memory.maintain(now=stamp)
    missing, fresh = memory.tracks
    assert missing is cup and missing.state == MISSING and len(missing.points) == 0
    assert (fresh.object_id, fresh.state, fresh.n_detections) == (None, PRESENT, 3)
    assert fresh.box is not None


def test_a_handed_over_track_leaves_the_memory():
    cup, other = bottle_track(3), bottle_track(4)
    memory = ObjectMemory(tracks=[cup, other])
    memory.apply_state(3, HELD, 10.0, gripper_frame=HAND)
    assert memory.apply_state(3, HANDED_OVER, 20.0) is cup
    assert [t.object_id for t in memory.tracks] == [4]
    assert (cup.state, cup.gripper_frame) == (HANDED_OVER, None)


def test_a_state_for_an_object_the_memory_does_not_hold_changes_nothing():
    cup = bottle_track(3)
    memory = ObjectMemory(tracks=[cup])
    assert memory.apply_state(99, HELD, 10.0, gripper_frame=HAND) is None
    assert cup.state == PRESENT and [t.object_id for t in memory.tracks] == [3]


def test_apply_state_takes_only_the_states_of_the_hand():
    with pytest.raises(ValueError, match="held, missing or handed_over"):
        ObjectMemory(tracks=[bottle_track(3)]).apply_state(3, PRESENT, 10.0)


def test_on_an_equal_match_a_present_track_takes_the_detection_before_a_missing_one():
    present, missing = bottle_track(3), bottle_track(4, state=MISSING, p_exist=0.1)
    missing.set_points(present.points.copy())
    missing.box = present.box
    # The missing track comes last, so it would win a tie that ignored the state.
    memory = ObjectMemory(tracks=[present, missing])
    memory.add([seen(bottle(HERE, seed=50), label="bottle", stamp=11.0, camera=CAMERA)])
    assert (present.n_detections, missing.n_detections) == (6, 5)


def test_a_present_track_keeps_its_id_when_it_merges_with_a_missing_one_seen_more():
    present = bottle_track(3, n_detections=2)
    missing = bottle_track(4, n_detections=9, state=MISSING, p_exist=0.1)
    memory = ObjectMemory(tracks=[present, missing])
    result = memory.maintain(now=5.0)
    assert result.merged == [(4, 3)]
    [winner] = memory.tracks
    assert winner is present and winner.state == PRESENT


def wide_mask(stamp, seed):
    """A mask named cup around the bottle at HERE that lies too little near it to join it under another name.

    About half of it lies near the bottle, while the whole bottle lies near it, so
    the track it starts is a duplicate of the bottle's.
    """
    return seen(blob(HERE, (0.36, 0.36, 0.2), count=600, seed=seed), label="cup", stamp=stamp, camera=CAMERA)


def test_a_stored_missing_track_keeps_its_id_and_turns_present_when_it_absorbs_a_track_seen_in_revive_views_arrays():
    missing = bottle_track(42, state=MISSING, p_exist=0.1)
    memory = ObjectMemory(tracks=[missing])
    [fresh] = memory.add([wide_mask(11.0, seed=7)])
    assert fresh is not missing and fresh.object_id is None
    assert memory.add([wide_mask(11.5, seed=8)]) == [fresh]

    result = memory.maintain(now=12.0)

    assert result.merged == []
    assert len(memory.tracks) == 1 and memory.tracks[0] is missing
    assert (missing.state, missing.p_exist, missing.n_detections) == (PRESENT, 0.9, 7)
    assert missing.state_changes == [StateChange(MISSING, PRESENT, 11.5, "seen_again")]


def test_a_stored_missing_track_counts_the_one_array_of_a_track_it_absorbs_toward_revive_views():
    missing = bottle_track(42, state=MISSING, p_exist=0.1)
    memory = ObjectMemory(tracks=[missing])
    [fresh] = memory.add([wide_mask(11.0, seed=7)])
    assert fresh is not missing

    memory.maintain(now=12.0)

    assert len(memory.tracks) == 1 and memory.tracks[0] is missing
    assert (missing.state, missing.n_detections, missing.state_changes) == (MISSING, 6, [])
    # One more array, as for a missing track that detections join.
    assert memory.add([seen(bottle(HERE, seed=9), label="bottle", stamp=12.5, camera=CAMERA)]) == [missing]
    assert missing.state_changes == [StateChange(MISSING, PRESENT, 12.5, "seen_again")]


def test_a_stored_track_never_merges_into_a_track_the_store_does_not_hold():
    seeded = Track(key=1, layer=ANCHOR, points=np.zeros((0, 3)), labels={"table": 1}, first_seen=0.0, last_seen=0.0,
                   fixed=True, box=Box((2.0, 0.0, 0.4), (1.2, 0.8, 0.8)), dirty=False, needs_cleanup=False)
    points = voxel_downsample(blob((2.0, 0.0, 0.4), (1.0, 0.6, 0.6), count=2000), 0.025)
    table = Track(key=2, layer=ANCHOR, points=points, labels={"table": 3}, first_seen=1.0, last_seen=2.0,
                  n_detections=3, n_views=3, object_id=5, box=upright_box(points, percentile=2.0, minimum=0.025),
                  dirty=False, needs_cleanup=False)
    memory = ObjectMemory(tracks=[seeded, table])
    result = memory.maintain(now=5.0)
    assert result.merged == []
    assert [t.key for t in memory.tracks] == [1, 2]


def test_a_held_track_with_no_news_for_held_timeout_s_turns_missing():
    cup = bottle_track(3)
    memory = ObjectMemory(MergeConfig(held_timeout_s=60.0), tracks=[cup])
    memory.apply_state(3, HELD, 10.0, gripper_frame=HAND)
    memory.maintain(now=69.0)
    assert cup.state == HELD and not cup.dirty
    memory.maintain(now=71.0)
    assert (cup.state, cup.gripper_frame, cup.p_exist, cup.box) == (MISSING, None, 0.1, None)
    assert len(cup.points) == 0
    assert cup.state_changes == [StateChange(HELD, MISSING, 71.0, "held_timeout")]
    assert cup.dirty


def test_a_held_track_with_no_time_it_was_taken_counts_from_its_last_detection():
    """As after a restart that found no event of the grasp."""
    cup = bottle_track(3, state=HELD)
    cup.gripper_frame = HAND
    memory = ObjectMemory(MergeConfig(held_timeout_s=60.0), tracks=[cup])
    memory.maintain(now=61.0)
    assert cup.state == HELD
    memory.maintain(now=63.0)
    assert cup.state == MISSING


def test_a_held_timeout_of_0_never_times_out():
    cup = bottle_track(3)
    memory = ObjectMemory(MergeConfig(held_timeout_s=0.0), tracks=[cup])
    memory.apply_state(3, HELD, 10.0, gripper_frame=HAND)
    memory.maintain(now=1e6)
    assert cup.state == HELD and cup.state_changes == []


def test_by_default_a_hold_outlasts_a_task_but_not_a_day():
    """A robot that carries an object rarely sees its own hand: one run held a bottle for 25 minutes."""
    cup = bottle_track(3)
    memory = ObjectMemory(tracks=[cup])
    memory.apply_state(3, HELD, 10.0, gripper_frame=HAND)
    memory.maintain(now=10.0 + 30 * 60)
    assert cup.state == HELD and cup.state_changes == []
    memory.maintain(now=10.0 + 12 * 3600)
    assert cup.state == MISSING


# The object in the hand -------------------------------------------------------------

OTHER_HAND = "openarm_left_hand_tcp"
LIFTED = (HERE[0], HERE[1], HERE[2] + 0.1)


def held_bottle(object_id=3, *, config=None, center=HERE, hand=HAND, others=()) -> tuple[ObjectMemory, Track]:
    track = bottle_track(object_id, center=center)
    memory = ObjectMemory(config, tracks=[track, *others])
    memory.apply_state(object_id, HELD, 10.0, gripper_frame=hand)
    return memory, track


def above(center, height) -> tuple[float, float, float]:
    return (center[0], center[1], center[2] + height)


@pytest.mark.parametrize(("gap", "taken"), [(0.20, True), (0.25, False)])
def test_a_held_track_takes_a_detection_within_hand_absorb_radius_m_and_keeps_its_geometry(gap, taken):
    memory, cup = held_bottle()
    points, box = cup.points.copy(), cup.box

    [joined] = memory.add([seen(bottle(LIFTED, seed=20), label="bottle", stamp=11.0, camera=CAMERA)],
                          hand_positions={HAND: above(LIFTED, gap)})

    if taken:
        assert joined is cup and len(memory.tracks) == 1
        assert (cup.n_detections, cup.labels, cup.last_seen, cup.dirty) == (6, {"bottle": 5}, 11.0, True)
    else:
        assert joined is not cup and len(memory.tracks) == 2 and cup.n_detections == 5
    memory.maintain(now=12.0)
    # Either way the held track keeps the cloud and box of the place it was taken from.
    assert np.array_equal(cup.points, points) and cup.box == box and cup.recent == []


def test_a_held_track_takes_nothing_without_its_grippers_position():
    memory, cup = held_bottle()
    memory.add([seen(bottle(LIFTED, seed=20), label="bottle", stamp=11.0, camera=CAMERA)],
               hand_positions={OTHER_HAND: above(LIFTED, 0.05)})
    assert cup.n_detections == 5 and len(memory.tracks) == 2


def test_a_separate_bottle_that_the_hand_passes_keeps_its_detection():
    there = (HERE[0] + 0.6, HERE[1], HERE[2])
    standing = bottle_track(4, center=there)
    memory, held = held_bottle(others=[standing])
    # The hand holds its bottle 0.12 m beside the standing one, both within reach of it.
    hand = (there[0], there[1] + 0.12, there[2] + 0.04)

    joined = memory.add(
        [seen(bottle(there, seed=30), label="bottle", stamp=11.0, camera=CAMERA),
         seen(bottle(above(hand, -0.04), seed=31), label="bottle", stamp=11.0, camera=CAMERA)],
        hand_positions={HAND: hand},
    )

    assert joined[0] is standing and joined[1] is held
    assert (standing.n_detections, held.n_detections, len(memory.tracks)) == (6, 6, 2)


@pytest.mark.parametrize("unlike", ["by its name alone", "by its embedding"])
def test_another_object_at_the_hand_that_the_held_track_neither_answers_to_nor_looks_like_is_not_taken(
    unlike, cup_vector
):
    if unlike == "by its name alone":
        memory, held = held_bottle(config=MergeConfig(other_label_similarity=0.0))
        embedding = None
    else:
        memory, held = held_bottle()
        held.model, held.embedding_sum = MODEL, cup_vector.copy()
        embedding = -cup_vector

    memory.add([seen(bottle(LIFTED, seed=40), label="cup", stamp=11.0, embedding=embedding, camera=CAMERA)],
               hand_positions={HAND: above(LIFTED, 0.05)})

    assert held.labels == {"bottle": 5}
    [fresh] = [t for t in memory.tracks if t is not held]
    assert fresh.labels == {"cup": 1}


def test_the_object_in_the_hand_is_taken_under_another_name():
    """The detector names a bottle half hidden by the fingers otherwise, as other_label_similarity allows."""
    memory, held = held_bottle()
    memory.add([seen(bottle(LIFTED, seed=40), label="cup", stamp=11.0, camera=CAMERA)],
               hand_positions={HAND: above(LIFTED, 0.05)})
    assert (held.n_detections, held.labels, len(memory.tracks)) == (6, {"bottle": 5}, 1)


def test_a_long_carry_named_otherwise_never_renames_the_object_in_the_hand():
    memory, cup = held_bottle()
    for i in range(8):
        memory.add([seen(bottle(LIFTED, seed=60 + i), label="cup", stamp=11.0 + 0.5 * i, camera=CAMERA)],
                   hand_positions={HAND: above(LIFTED, 0.05)})
    assert (cup.label, cup.labels, cup.n_detections, cup.last_seen) == ("bottle", {"bottle": 5}, 13, 14.5)
    assert len(memory.tracks) == 1


def test_with_both_hands_full_the_nearer_hand_takes_the_detection():
    left = bottle_track(4, center=(HERE[0], HERE[1] + 0.4, HERE[2]))
    memory, right = held_bottle(others=[left])
    memory.apply_state(4, HELD, 10.0, gripper_frame=OTHER_HAND)
    memory.add([seen(bottle(LIFTED, seed=50), label="bottle", stamp=11.0, camera=CAMERA)],
               hand_positions={HAND: above(LIFTED, 0.15), OTHER_HAND: above(LIFTED, 0.08)})
    assert (right.n_detections, left.n_detections) == (5, 6)


def test_a_track_the_object_in_the_hand_started_without_the_hands_transform_does_not_keep_its_detections():
    """One array before TF reached the hand started a track at the hand, nearer than the gripper."""
    memory, cup = held_bottle()
    [ghost] = memory.add([seen(bottle(LIFTED, seed=20), label="bottle", stamp=11.0, camera=CAMERA)])
    assert ghost is not cup

    for i, stamp in enumerate((11.5, 12.0, 12.5)):
        [joined] = memory.add([seen(bottle(LIFTED, seed=21 + i), label="bottle", stamp=stamp, camera=CAMERA)],
                              hand_positions={HAND: above(LIFTED, 0.06)})
        assert joined is cup

    assert (cup.n_detections, ghost.n_detections) == (8, 1)
    memory.maintain(now=11.0 + MergeConfig().ghost_age_s + 1.0)
    assert len(memory.tracks) == 1 and memory.tracks[0] is cup


def test_the_bottle_in_the_hand_starts_no_ghost_and_keeps_its_box_while_the_arm_lifts_and_carries_it():
    """The gripper-following ghost of 2026-11-23: the lifted bottle started a second track, whose box grew."""
    memory = ObjectMemory()
    stamp = watch(memory, [HERE] * 3)
    memory.maintain(now=stamp)
    [bottle_seen] = memory.tracks
    bottle_seen.object_id = 7
    bottle_seen.saved(bottle_seen.n_views)
    box = bottle_seen.box
    memory.apply_state(7, HELD, stamp, gripper_frame=HAND)
    # Lift 0.10 m, clear 0.30 m to the side, then come home towards the robot and down,
    # with the gripper 0.06 m above the middle of the bottle it holds.
    path = (
        [(0.0, 0.0, 0.02 * i) for i in range(1, 6)]
        + [(0.0, -0.06 * i, 0.10) for i in range(1, 6)]
        + [(-0.06 * i, -0.30, 0.10 - 0.02 * i) for i in range(1, 6)]
    )
    for i, (dx, dy, dz) in enumerate(path):
        center = (HERE[0] + dx, HERE[1] + dy, HERE[2] + dz)
        memory.add([seen(bottle(center, seed=100 + i), label="bottle", stamp=stamp, camera=CAMERA)],
                   hand_positions={HAND: above(center, 0.06)})
        stamp += 0.5
        if i % 4 == 3:
            memory.maintain(now=stamp)
    memory.maintain(now=stamp)

    assert len(memory.tracks) == 1 and memory.tracks[0] is bottle_seen
    assert (bottle_seen.state, bottle_seen.gripper_frame, bottle_seen.n_detections) == (HELD, HAND, 3 + len(path))
    assert bottle_seen.box == box and max(box.size[:2]) < 0.1


# Missing from view -----------------------------------------------------------------

FORWARD = unit(np.subtract(HERE, CAMERA))
RIGHT = unit(np.cross(FORWARD, (0.0, 0.0, 1.0)))  # the camera's right, when it looks at HERE
RANGE = math.dist(CAMERA, HERE)  # 1.87 m: how far in front of CAMERA the bottle at HERE stands
# Six arrays over 2.5 s. The first only tells that the camera stands still, and the
# other five count.
EVERY_HALF_SECOND = [10.0 + 0.5 * i for i in range(6)]


def look_at(camera, target) -> tuple[float, float, float, float]:
    """The rotation (x, y, z, w) of a level optical frame at *camera* that looks straight at *target*."""
    forward = unit(np.subtract(target, camera))
    right = unit(np.cross(forward, (0.0, 0.0, 1.0)))
    down = np.cross(forward, right)
    return tuple(float(v) for v in Rotation.from_matrix(np.column_stack((right, down, forward))).as_quat())


def looking(stamp, *, camera=CAMERA, at=HERE, classes=("bottle",), detections=(), cx=320.0) -> CameraView:
    """A 640 by 480 view from *camera* with *at* on its optical axis, which lands on pixel (cx, 240)."""
    return CameraView(stamp=stamp, position=tuple(camera), rotation=look_at(camera, at), width=640, height=480,
                      fx=500.0, fy=500.0, cx=cx, cy=240.0, classes=frozenset(classes), detections=tuple(detections))


def unseen(memory, stamps, *, hands=None, **view) -> None:
    """Arrays with no detections, from a camera that looks at the bottle unless *view* says otherwise."""
    for stamp in stamps:
        memory.add([], view=looking(stamp, **view), hand_positions=hands)


def along(fraction) -> tuple[float, float, float]:
    """The point *fraction* of the way from CAMERA to the bottle at HERE."""
    return tuple(float(v) for v in np.asarray(CAMERA) + fraction * (np.asarray(HERE) - np.asarray(CAMERA)))


def from_distance(distance) -> tuple[float, float, float]:
    """A camera *distance* metres from HERE, on the line from CAMERA through it."""
    return tuple(float(v) for v in np.asarray(HERE) - distance * FORWARD)


def cup_at(object_id, center) -> Track:
    """A stored cup, which a search for bottles does not look for."""
    track = bottle_track(object_id, center=center)
    track.labels = {"cup": track.n_detections}
    return track


def test_a_bottle_no_longer_there_turns_missing_after_missing_views_clear_views_over_missing_min_s():
    bottle_seen = bottle_track(3)
    memory = ObjectMemory(tracks=[bottle_seen])
    # The array at 9.5 counts nothing: no array before it tells that the camera stood still.
    unseen(memory, [9.5, 10.0, 10.5, 11.0, 11.5])
    assert bottle_seen.state == PRESENT and bottle_seen.state_changes == [] and not bottle_seen.dirty
    unseen(memory, [12.0])
    assert (bottle_seen.state, bottle_seen.p_exist, bottle_seen.dirty) == (MISSING, 0.1, True)
    assert bottle_seen.state_changes == [StateChange(PRESENT, MISSING, 12.0, "not_seen_in_view")]
    # It keeps its cloud and box, so its place still matches.
    assert len(bottle_seen.points) > 0 and bottle_seen.box is not None and bottle_seen.matchable


@pytest.mark.parametrize("stamps", [
    pytest.param([10.0, 11.0, 12.0, 13.0], id="four arrays over 3 s"),
    pytest.param([10.0, 10.4, 10.8, 11.2, 11.6, 11.9], id="six arrays over 1.9 s"),
    pytest.param([10.0, 10.5, 11.0, 11.5, 12.0], id="five arrays over 2 s, the first with none before"),
])
def test_fewer_than_missing_views_or_less_than_missing_min_s_leaves_it_present(stamps):
    bottle_seen = bottle_track(3)
    memory = ObjectMemory(tracks=[bottle_seen])
    unseen(memory, stamps)
    assert bottle_seen.state == PRESENT and bottle_seen.state_changes == []


def test_a_detection_that_joins_it_starts_the_count_again():
    bottle_seen = bottle_track(3)
    memory = ObjectMemory(tracks=[bottle_seen])
    unseen(memory, [10.0, 10.5, 11.0, 11.5])
    memory.add([seen(bottle(HERE, seed=60), label="bottle", stamp=12.0, camera=CAMERA)], view=looking(12.0))
    unseen(memory, [12.5, 13.0, 13.5, 14.0])
    assert bottle_seen.state == PRESENT
    unseen(memory, [14.5])
    assert bottle_seen.state == MISSING


# Each case: the view of the six arrays, the cups that stand near, and whether the bottle turns missing.
CLEAR_VIEW_CASES = {
    "looking the other way": ({"at": tuple(2 * np.asarray(CAMERA) - np.asarray(HERE))}, [], False),
    "outside the image": ({"cx": -100.0}, [], False),
    "inside the 40 px border": ({"cx": 30.0}, [], False),
    "just inside the image past the border": ({"cx": 45.0}, [], True),
    "beyond max_clear_range_m": ({"camera": from_distance(2.3)}, [], False),
    "within max_clear_range_m": ({"camera": from_distance(2.1)}, [], True),
    "nearer than min_clear_range_m": ({"camera": from_distance(0.35)}, [], False),
    "past min_clear_range_m": ({"camera": from_distance(0.45)}, [], True),
    "its label not searched for": ({"classes": ("cup",)}, [], False),
    "a nearer detection's box over it": ({"detections": [ImageBox(300, 200, 340, 280, RANGE - 0.5)]}, [], False),
    "a detection's box over it, no nearer": ({"detections": [ImageBox(300, 200, 340, 280, RANGE - 0.03)]}, [], True),
    "a nearer detection's box beside it": ({"detections": [ImageBox(400, 200, 440, 280, RANGE - 0.5)]}, [], True),
    "a detection with no depth over it": ({"detections": [ImageBox(300, 200, 340, 280, 0.0)]}, [], False),
    "a nearer present object in front of it": ({}, [along(0.5)], False),
    "a present object behind it": ({}, [along(1.3)], True),
    # Its part in front of the camera lands far off the image.
    "a present object beside the camera, reaching behind it": ({}, [tuple(np.asarray(CAMERA) + 0.3 * RIGHT)], True),
    "a present object around the camera": ({}, [CAMERA], False),
    "a gripper in front of it": ({"hands": {HAND: along(0.6)}}, [], False),
    "a gripper less than 0.15 m behind it": ({"hands": {HAND: along(1.05)}}, [], False),
    "a gripper well behind it": ({"hands": {HAND: along(1.15)}}, [], True),
    "a gripper 107 px beside it": ({"hands": {HAND: tuple(np.asarray(HERE) + 0.4 * RIGHT)}}, [], True),
}


@pytest.mark.parametrize("case", CLEAR_VIEW_CASES)
def test_only_a_clear_view_of_its_place_counts(case):
    view, cups, turns_missing = CLEAR_VIEW_CASES[case]
    bottle_seen = bottle_track(3)
    memory = ObjectMemory(tracks=[bottle_seen, *(cup_at(10 + i, center) for i, center in enumerate(cups))])
    unseen(memory, EVERY_HALF_SECOND, **view)
    assert bottle_seen.state == (MISSING if turns_missing else PRESENT)


@pytest.mark.parametrize(("speed", "turn", "turns_missing"), [
    pytest.param(0.0, 0.0, True, id="standing still"),
    pytest.param(0.015, 0.0, True, id="creeping at 0.015 m/s"),
    pytest.param(0.1, 0.0, False, id="driving at 0.1 m/s"),
    pytest.param(0.0, 0.04, True, id="turning at 0.04 rad/s"),
    pytest.param(0.0, 0.1, False, id="turning at 0.1 rad/s"),
])
def test_only_a_view_from_a_camera_that_stood_still_since_the_array_before_counts(speed, turn, turns_missing):
    """In simulation the detector misses most objects in an image taken on the move."""
    bottle_seen = bottle_track(3)
    memory = ObjectMemory(tracks=[bottle_seen])
    for stamp in EVERY_HALF_SECOND:
        elapsed = stamp - EVERY_HALF_SECOND[0]
        # Towards the bottle, or turning left of it about the vertical: it stays in clear view.
        camera = tuple(np.asarray(CAMERA) + speed * elapsed * FORWARD)
        at = np.asarray(camera) + Rotation.from_rotvec((0.0, 0.0, turn * elapsed)).apply(np.subtract(HERE, camera))
        unseen(memory, [stamp], camera=camera, at=tuple(at))
    assert bottle_seen.state == (MISSING if turns_missing else PRESENT)


@pytest.mark.parametrize(("gap", "turns_missing"), [(1.0, True), (1.5, False)])
def test_an_array_more_than_motion_window_s_after_the_one_before_counts_nothing(gap, turns_missing):
    bottle_seen = bottle_track(3)
    memory = ObjectMemory(tracks=[bottle_seen])
    unseen(memory, [10.0 + gap * i for i in range(6)])
    assert bottle_seen.state == (MISSING if turns_missing else PRESENT)


@pytest.mark.parametrize(("aside", "turns_missing"), [(0.2, True), (0.45, False)])
def test_only_a_camera_near_one_that_recently_saw_it_has_a_clear_view(aside, turns_missing):
    """The detector finds an object from some places and not from others."""
    memory = ObjectMemory()
    stamp = watch(memory, [HERE] * 3)  # from CAMERA
    memory.maintain(now=stamp)
    [bottle_seen] = memory.tracks
    unseen(memory, [stamp + 0.5 * i for i in range(6)], camera=tuple(np.asarray(CAMERA) + aside * RIGHT))
    assert bottle_seen.state == (MISSING if turns_missing else PRESENT)


@pytest.mark.parametrize(("apart", "turns_missing"), [(0.12, False), (0.3, True)])
def test_a_detection_of_its_label_at_its_place_counts_no_clear_view_though_it_joins_another_track(
    apart, turns_missing
):
    """A duplicate track of the bottle, or a neighbour that matched it better, took the detections."""
    bottle_seen = bottle_track(3)
    beside = tuple(np.asarray(HERE) + apart * RIGHT)
    other = bottle_track(4, center=beside)
    memory = ObjectMemory(tracks=[bottle_seen, other])
    for stamp in EVERY_HALF_SECOND:
        detection = seen(bottle(beside, seed=int(stamp * 10)), label="bottle", stamp=stamp, camera=CAMERA)
        assert memory.add([detection], view=looking(stamp)) == [other]
    assert bottle_seen.state == (MISSING if turns_missing else PRESENT)


def test_a_held_an_unconfirmed_or_an_anchor_track_never_turns_missing_from_view():
    held = bottle_track(3)
    fresh = bottle_track(4, n_detections=1, center=(HERE[0], HERE[1] + 0.3, HERE[2]))
    table = bottle_track(5, center=(HERE[0], HERE[1] - 0.3, HERE[2]))
    fresh.object_id = None
    table.layer, table.labels = ANCHOR, {"table": 5}
    memory = ObjectMemory(tracks=[held, fresh, table])
    memory.apply_state(3, HELD, 9.0, gripper_frame=HAND)
    unseen(memory, EVERY_HALF_SECOND, classes=("bottle", "table"))
    assert (held.state, fresh.state, table.state) == (HELD, PRESENT, PRESENT)


def test_a_missing_bottle_seen_again_in_revive_views_arrays_is_present_again_but_not_after_one():
    bottle_seen = bottle_track(3)
    memory = ObjectMemory(tracks=[bottle_seen])
    unseen(memory, [9.5, 10.0, 10.5, 11.0, 11.5, 12.0])
    assert bottle_seen.state == MISSING
    # Two detections in one array are one sighting.
    memory.add([seen(bottle(HERE, seed=60), label="bottle", stamp=13.0, camera=CAMERA),
                seen(bottle(HERE, seed=61), label="bottle", stamp=13.0, camera=CAMERA)])
    assert bottle_seen.state == MISSING and len(memory.tracks) == 1
    memory.add([seen(bottle(HERE, seed=62), label="bottle", stamp=13.5, camera=CAMERA)])
    assert (bottle_seen.state, bottle_seen.p_exist) == (PRESENT, 0.9)
    assert bottle_seen.state_changes == [StateChange(PRESENT, MISSING, 12.0, "not_seen_in_view"),
                                         StateChange(MISSING, PRESENT, 13.5, "seen_again")]
    assert len(memory.tracks) == 1


def stored(memory) -> None:
    """Give each confirmed track an id and mark it saved, as the node's save does."""
    for track in memory.confirmed():
        if track.object_id is None:
            track.object_id = 100 + track.key
        track.saved(track.n_views)


def image_of(view, points) -> ImageBox:
    """The 2D box a detector gives for *points* in *view*, with the depth of the nearest."""
    in_camera = view.to_camera(points)
    us, vs = view.pixels(in_camera)
    return ImageBox(float(us.min()), float(vs.min()), float(us.max()), float(vs.max()), float(in_camera[:, 2].min()))


def test_three_picks_leave_one_present_bottle_at_the_newest_spot_and_the_earlier_ones_missing():
    """The multi-pick of 2026-11-23: each pick left a lift ghost present, until seven bottle tracks stood."""
    spots = [(HERE[0], HERE[1] + 0.25 * i, HERE[2]) for i in range(4)]
    memory = ObjectMemory()
    stamp = watch(memory, [spots[0]] * 3)
    memory.maintain(now=stamp)
    stored(memory)
    for i in range(3):
        [picked] = [t for t in memory.tracks if t.layer == MOVABLE and t.state == PRESENT]
        memory.apply_state(picked.object_id, HELD, stamp, gripper_frame=HAND)
        # The arm lifts it 0.10 m before TF has the hand: three arrays start a ghost at the lift pose.
        lift = above(spots[i], 0.10)
        stamp = watch(memory, [lift] * 3, start=stamp)
        # Then it carries it up and away, with the hand's transform known.
        for k in range(1, 4):
            center = (lift[0], lift[1] + 0.08 * k, lift[2] + 0.15)
            memory.add([seen(bottle(center, seed=200 + k), label="bottle", stamp=stamp, camera=CAMERA)],
                       hand_positions={HAND: above(center, 0.06)})
            stamp += 0.5
        memory.maintain(now=stamp)
        stored(memory)
        # It puts the bottle down 0.25 m on, at a place the agent does not report.
        memory.apply_state(picked.object_id, MISSING, stamp)
        stamp = watch(memory, [spots[i + 1]] * 3, start=stamp)
        memory.maintain(now=stamp)
        stored(memory)
        # The camera looks at the old spot six times over 2.5 s, and sees only the bottle at its new one.
        for _ in range(6):
            points = bottle(spots[i + 1], seed=int(stamp * 10))
            image = image_of(looking(stamp, at=spots[i]), points)
            memory.add([seen(points, label="bottle", stamp=stamp, camera=CAMERA)],
                       view=looking(stamp, at=spots[i], detections=[image]))
            stamp += 0.5
        memory.maintain(now=stamp)
        stored(memory)

    bottles = [t for t in memory.tracks if t.layer == MOVABLE]
    [present] = [t for t in bottles if t.state == PRESENT]
    assert np.allclose(present.box.center, spots[3], atol=0.03)
    # The bottle at each earlier spot, and each lift ghost.
    assert len(bottles) == 7
    assert all(t.state == MISSING for t in bottles if t is not present)
