"""The object memory beside its copy from before ADR-0032's forgetting, and a simulated drive.

With recent_views 0, and for anchors, the memory must give what the copy in
tests/fixtures/object_memory_0b6177d.py gives, to the last byte. On the sampled
drives past four small objects while the localization drifts, it gives the number of
tracks that copy gives. That is not an invariant: on another drive the new rule can
fold a drift phantom into the object it came from, and give fewer tracks.
"""

import hashlib
import importlib.util
import pathlib
import sys

import numpy as np
import pytest
from test_object_memory_fusion import CAMERA, blob, facing, seen, unit

from walkie_database.object_memory import fusion as current

REFERENCE = pathlib.Path(__file__).resolve().parent / "fixtures" / "object_memory_0b6177d.py"


@pytest.fixture(scope="module")
def reference():
    spec = importlib.util.spec_from_file_location("object_memory_0b6177d", REFERENCE)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses look their module up there
    try:
        spec.loader.exec_module(module)
        yield module
    finally:
        del sys.modules[spec.name]


# recent_views 0 and anchors keep the old rule byte for byte ------------------------


def run_random_scenario(module, seed, config, *, movable):
    """Seeded detections of bottles that move, tables and chairs, a seeded table and a stored bottle.

    Returns a digest of every track after each round of upkeep.
    """
    rng = np.random.default_rng(seed)

    def blob_of(center, size, count):
        return np.asarray(center) + (rng.random((count, 3)) - 0.5) * np.asarray(size)

    seeded = module.Track(key=1, layer=module.ANCHOR, points=np.zeros((0, 3)), labels={"table": 1}, first_seen=0.0,
                          last_seen=0.0, object_id=1, fixed=True, box=module.Box((2.0, 0.0, 0.37), (1.2, 0.8, 0.74)),
                          dirty=False, needs_cleanup=False)
    stored = module.Track(key=2, layer=module.MOVABLE,
                          points=module.voxel_downsample(blob_of((1.8, -1.3, 0.9), (0.07, 0.07, 0.2), 300), 0.025),
                          labels={"bottle": 5}, first_seen=0.0, last_seen=0.0, n_detections=5, n_views=5, object_id=2,
                          box=module.Box((1.8, -1.3, 0.9), (0.38, 0.27, 0.2)), dirty=False, needs_cleanup=False)
    memory = module.ObjectMemory(config, tracks=[seeded, stored] if movable else [seeded])
    centres = [np.array([1.8, -1.3, 0.9]), np.array([2.0, -1.2, 0.9]), np.array([1.6, 0.2, 0.8])]
    digests = []
    for step in range(120):
        detections = []
        for _ in range(rng.integers(1, 4)):
            kind = rng.random()
            camera = None if rng.random() < 0.2 else tuple(np.array(CAMERA) + rng.normal(0, 0.05, 3))
            if movable and kind < 0.6:
                i = rng.integers(len(centres))
                if rng.random() < 0.05:
                    centres[i] = centres[i] + np.array([0.0, rng.choice([-0.15, 0.08, 0.15]), 0.0])
                label, points = ["bottle", "cup", "bottle"][i], blob_of(centres[i] + rng.normal(0, 0.01, 3),
                                                                         (0.07, 0.07, 0.2), 300)
            elif kind < 0.85:
                label = "table"
                points = blob_of((2.0 + rng.normal(0, 0.05), rng.normal(0, 0.05), 0.74), (1.2, 0.8, 0.02), 800)
            else:
                label, points = "chair", blob_of((3.0 + rng.normal(0, 0.05), 1.0, 0.45), (0.4, 0.4, 0.9), 600)
            embedding = None
            if rng.random() < 0.3:
                embedding = unit(rng.normal(size=8))
            detections.append(module.MapDetection(label=label, score=0.9, points=points, stamp=float(step),
                                                  view_quality=0.5, model="m" if embedding is not None else "",
                                                  embedding=embedding, camera_position=camera))
        memory.add(detections)
        if step % 5 == 4:
            merged = memory.maintain(now=float(step)).merged
            digest = hashlib.sha256(repr(merged).encode())
            for t in memory.tracks:
                digest.update(repr((t.key, t.layer, sorted(t.labels.items()), t.n_detections, t.n_views, t.object_id,
                                    t.fixed, t.box, t.surface_z, t.first_seen, t.last_seen)).encode())
                digest.update(np.ascontiguousarray(t.points).tobytes())
            digests.append(digest.hexdigest())
    return digests


# All twelve cases take about 90 s together.
@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("movable", [True, False], ids=["movable with recent_views 0", "anchors"])
def test_without_recent_views_and_for_anchors_the_old_rule_holds_byte_for_byte(reference, movable, seed):
    # Movable scenarios with recent_views 0; anchor-only scenarios with the default config.
    configs = [m.MergeConfig(recent_views=0) if movable else m.MergeConfig() for m in (reference, current)]
    assert run_random_scenario(current, seed, configs[1], movable=movable) == run_random_scenario(
        reference, seed, configs[0], movable=movable
    )


# Movable bottles with recent_views 0, and a table with the default config. The table
# takes about 8 s, the bottles under 1 s each.
@pytest.mark.parametrize(
    ("label", "size", "count", "settings"),
    [
        ("bottle", (0.07, 0.07, 0.2), 300, {"recent_views": 0}),
        ("bottle", (0.07, 0.07, 0.2), 300, {"recent_views": 0, "dbscan_eps": 0.05}),
        ("table", (0.5, 0.6, 0.4), 1500, {}),
    ],
    ids=["default", "tighter dbscan", "table"],
)
def test_a_drifting_object_and_its_neighbour_match_the_old_rule_exactly(reference, label, size, count, settings):
    def run(module):
        memory = module.ObjectMemory(module.MergeConfig(**settings))
        rng = np.random.default_rng(11)
        for step in range(60):
            c = (1.8 + rng.normal(0, 0.05), -1.3 + 0.004 * step + rng.normal(0, 0.03), 0.9)
            camera = (0.4 + 0.1 * (step // 5), -0.1, 1.2)
            detections = [module.MapDetection(label=label, score=0.9, points=blob(c, size, count=count, seed=step),
                                              stamp=float(step), view_quality=0.5, camera_position=camera)]
            if step % 7 == 3:
                detections.append(module.MapDetection(
                    label=label, score=0.9, points=blob((c[0] + 0.12, c[1], c[2]), size, count=200, seed=500 + step),
                    stamp=float(step), view_quality=0.5, camera_position=camera))
            memory.add(detections)
            if step % 3 == 2:
                memory.maintain(now=float(step))
        return [(t.points, (t.box.center, t.box.size, t.box.yaw), t.surface_z) for t in memory.tracks]

    now, before = run(current), run(reference)
    assert len(now) == len(before)
    for (p, b, s), (q, c, t) in zip(now, before):
        assert np.array_equal(p, q) and b == c and s == t


# A drive past four small objects ---------------------------------------------------

TRUTH = {"bottle": (1.8, -1.3, 0.9), "cup": (1.8, -1.12, 0.85), "can": (1.98, -1.3, 0.87), "mug": (1.98, -1.12, 0.85)}
SIZE = {"bottle": (0.07, 0.07, 0.2), "cup": (0.08, 0.08, 0.1), "can": (0.066, 0.066, 0.12), "mug": (0.09, 0.09, 0.1)}


def drive_four_laps(drift, seed, *, same_label, stop) -> int:
    """Four laps past the four objects, each view from a new viewpoint; returns the confirmed tracks.

    The localization drifts the whole scene by *drift*: "monotonic" grows to 0.2 m, "snapback"
    jumps between 0 and 0.2 m from lap to lap, and "arc" turns 270 degrees on a 0.15 m circle. With
    *stop*, the robot stands still for five frames halfway through each lap. A fifth of the
    detections are missed. With *same_label*, every object is named a bottle.
    """
    rng = np.random.default_rng(seed)
    memory = current.ObjectMemory()
    laps, per_lap = 4, 12
    total = laps * per_lap
    stamp, k = 1.0, 0
    for lap in range(laps):
        for i in range(per_lap):
            t = k / (total - 1)
            if drift == "monotonic":
                d = np.array([0.0, 0.2 * t, 0.0])
            elif drift == "snapback":
                d = np.array([0.0, (0.0, 0.2, 0.05, 0.18)[lap], 0.0])
            else:
                a = np.pi * 1.5 * t
                d = np.array([0.15 * np.cos(a) - 0.15, 0.15 * np.sin(a), 0.0])
            d = d + np.array([*rng.normal(0, 0.01, 2), 0.0])
            camera = np.array([0.3 + 0.12 * i, 0.4 * (lap % 2), 1.2])
            frames = 5 if (stop and i == 6) else 1
            for _ in range(frames):
                detections = []
                for name, center in TRUTH.items():
                    if rng.random() < 0.2:
                        continue
                    points = facing(blob(center, SIZE[name], count=250, seed=int(stamp * 10) + len(detections)),
                                    center, camera)
                    detections.append(seen(points + d, label="bottle" if same_label else name, stamp=stamp,
                                           camera=tuple(camera + d)))
                memory.add(detections)
                stamp += 0.5
                k += 1 if frames == 1 else 0
                if int(stamp * 2) % 4 == 0:
                    memory.maintain(now=stamp)
            if frames > 1:
                k += 1
    memory.maintain(now=stamp)
    return len(memory.confirmed())


# The tracks 0b6177d gives, recorded once: five stop runs, where a move rule that took
# a stop's still frames for a move would change the count, and three driving runs as
# controls. Of seeds 0 to 8 of all twelve drives, the counts matched 0b6177d on all
# but two. Seed 8 snapback without a stop gives 3 tracks where 0b6177d gives 4, named
# or all called bottles: 0b6177d's fourth is a phantom of 14 drifted views of the cup,
# with no point within 0.06 m of any true object, which the new rule folds into the cup.
@pytest.mark.parametrize(
    ("drift", "seed", "same_label", "stop", "tracks"),
    [
        ("monotonic", 0, False, True, 2),
        ("arc", 0, False, True, 1),
        ("monotonic", 0, True, True, 2),
        ("snapback", 3, True, True, 5),
        ("arc", 0, True, True, 1),
        ("monotonic", 0, False, False, 3),
        ("snapback", 0, True, False, 6),
        ("arc", 0, False, False, 1),
    ],
    ids=["named stop monotonic", "named stop arc", "same stop monotonic", "same stop snapback", "same stop arc",
         "named drive monotonic", "same drive snapback", "named drive arc"],
)
def test_a_drive_past_four_objects_gives_as_many_tracks_as_before(drift, seed, same_label, stop, tracks):
    assert drive_four_laps(drift, seed, same_label=same_label, stop=stop) == tracks
