#!/usr/bin/env python3
"""Measure how well the object memory's points line up with the truth, in a sim recording.

    python tools/align_study.py BAG --poses TRUTH.npz --truth tools/truth/chula_pat14_6.json \
        [--pose-source amcl|oracle|scanmatch] [--truth-frame world|map] [--amcl-restamp S] [--shift-ms N] \
        [--correct none|array|track] [--seed SEED.db] [--set NAME=VALUE ...] \
        --json OUT.json

An experiment for the sim, not a product tool. It reads the same recording as
tools/replay_memory.py and adds:

- ``--poses``: MuJoCo's free-joint world poses (tools/extract_sim_truth.py). The robot's
  true pose against the localization's gives the pose error over the drive, with
  map->odom interpolated at each odometry stamp as a TF lookup would.
- ``--pose-source oracle``: the localization's map->odom is dropped and, at every
  odometry stamp, replaced by the one that puts base_footprint at its true pose, so
  localization error drops out and what is left is depth, mask and timing error.
- ``--pose-source scanmatch``: every 0.2 s a laser scan is matched to the static map,
  starting from the localization. The localization's map->odom is dropped and, at
  every odometry stamp, replaced by the latest accepted match's map->odom (the
  localization's own where none is recent), as a refinement node publishing
  map->odom would.
- ``--amcl-restamp``: moves AMCL's map->odom stamps that many seconds earlier. AMCL
  stamps each one its transform_tolerance ahead of its scan, so a TF lookup at a time
  gets the estimate from that long before; this emulates a smaller tolerance.
- ``--truth-frame map``: the sim's map is not a perfect copy of its world. One rigid
  SE(2) fit of the scans, placed at the true poses, to the map moves the truth poses
  and boxes onto the map, so what is scored is agreement with the map the robot
  localizes in, not the map's own offset.
- ``--shift-ms``: looks every array up in TF that much after its stamp.
- ``--correct array``: registers each array, as one rigid SE(2) motion about the
  camera, to the points of the confirmed tracks (a shared pose error moves every
  detection of an array together). ``--correct track``: registers each detection on
  its own to the track it overlaps most (per-object ICP).

Every detection is scored, after any correction, against the truth box of its layer
(an anchor label against the furniture, any other against the objects) that it
overlaps most: how far its points lie outside the box; one 0.3 m from every box of
its layer is counted as unmatched. Every confirmed track that the replay's own scoring
matches to a truth box is scored the same way, and by its box size against the true
size. That scoring drops a track more than 0.15 m from its object, so the true objects
are also matched one to one to the present movable tracks within 0.3 m, and objects
and tracks left over are counted.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from pathlib import Path

import numpy as np
import rclpy.time
import rosbag2_py
from geometry_msgs.msg import TransformStamped
from rclpy.serialization import deserialize_message
from rosidl_runtime_py.utilities import get_message
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation, Slerp

sys.path.insert(0, str(Path(__file__).resolve().parent))
import replay_memory as rm  # noqa: E402
from walkie_database.object_memory.fusion import ANCHOR, PRESENT, MergeConfig, ObjectMemory  # noqa: E402

# Rigid transforms -------------------------------------------------------------


def _matrix(rotation: Rotation, translation) -> np.ndarray:
    m = np.eye(4)
    m[:3, :3] = rotation.as_matrix()
    m[:3, 3] = translation
    return m


def _from_tf(transform) -> np.ndarray:
    t, q = transform.transform.translation, transform.transform.rotation
    return _matrix(Rotation.from_quat([q.x, q.y, q.z, q.w]), [t.x, t.y, t.z])


def _stamp(header) -> float:
    return header.stamp.sec + header.stamp.nanosec * 1e-9


def _yaw(m: np.ndarray) -> float:
    return float(np.arctan2(m[1, 0], m[0, 0]))


def _wrap(a: float) -> float:
    return float((a + np.pi) % (2 * np.pi) - np.pi)


# Truth poses ------------------------------------------------------------------


class TruthPoses:
    """World poses of the free-joint bodies, interpolated in time."""

    def __init__(self, path: str):
        archive = np.load(path)
        self.names = [str(n) for n in archive["names"]]
        stamp, keep = np.unique(archive["stamp"], return_index=True)
        self.stamp = stamp
        self.position = archive["position"][keep]
        self.orientation = archive["orientation"][keep]

    def index(self, body: str) -> int:
        if body not in self.names:
            raise SystemExit(f"No body {body!r} in the truth; bodies: {', '.join(self.names)}")
        return self.names.index(body)

    def interpolator(self, body: str):
        b = self.index(body)
        valid = ~np.isnan(self.position[:, b, 0])
        t, p, q = self.stamp[valid], self.position[valid, b], self.orientation[valid, b]
        slerp = Slerp(t, Rotation.from_quat(q))

        def pose(at: float) -> np.ndarray | None:
            if at < t[0] or at > t[-1]:
                return None
            xyz = [np.interp(at, t, p[:, k]) for k in range(3)]
            return _matrix(slerp([at])[0], xyz)

        return pose


def _static_offset(bag: str, parent: str, child: str) -> np.ndarray:
    """parent->child from /tf_static, as the pose of *child* in *parent*."""
    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=bag, storage_id=""), rosbag2_py.ConverterOptions("cdr", "cdr"))
    types = {t.name: t.type for t in reader.get_all_topics_and_types()}
    reader.set_filter(rosbag2_py.StorageFilter(topics=["/tf_static"]))
    edges = {}
    while reader.has_next():
        _, data, _ = reader.read_next()
        for tr in deserialize_message(data, get_message(types["/tf_static"])).transforms:
            edges[tr.child_frame_id] = (tr.header.frame_id, _from_tf(tr))

    def to_root(frame: str) -> tuple[str, np.ndarray]:
        m = np.eye(4)
        while frame in edges:
            up, edge = edges[frame]
            m = edge @ m
            frame = up
        return frame, m

    root_parent, m_parent = to_root(parent)
    root_child, m_child = to_root(child)
    if root_parent != root_child:
        raise SystemExit(f"No static chain between {parent} and {child}.")
    return np.linalg.inv(m_parent) @ m_child


def _to_tf(m: np.ndarray, stamp, parent: str, child: str) -> TransformStamped:
    out = TransformStamped()
    out.header.stamp = stamp
    out.header.frame_id = parent
    out.child_frame_id = child
    q = Rotation.from_matrix(m[:3, :3]).as_quat()
    out.transform.translation.x, out.transform.translation.y, out.transform.translation.z = map(float, m[:3, 3])
    (out.transform.rotation.x, out.transform.rotation.y,
     out.transform.rotation.z, out.transform.rotation.w) = map(float, q)
    return out


def tf_lookup(buffer, parent: str, child: str):
    """time -> parent->child from *buffer*, interpolated as tf2 does, or None outside its data."""
    import rclpy.time
    from tf2_ros import TransformException

    def at(t: float) -> np.ndarray | None:
        try:
            return _from_tf(buffer.lookup_transform(parent, child, rclpy.time.Time(nanoseconds=round(t * 1e9))))
        except TransformException:
            return None

    return at


POSE_SOURCES = ("amcl", "oracle", "scanmatch")


class PoseTap:
    """A /tf rewrite that records the pose error and can replace the localization.

    *localization* gives the recording's own map->odom at a time, interpolated as a TF
    lookup would (AMCL stamps it ahead by its transform_tolerance, so the latest one to
    arrive is not the one a lookup uses). In ``amcl`` mode the recording's map->odom
    passes through. Otherwise it is dropped and one is published at every odom->base
    stamp: in ``oracle`` mode the one that puts the base at its true pose, in
    ``scanmatch`` mode ``refined(at)``, or the localization's own when that is None.
    *restamp* (``amcl`` mode) moves every map->odom stamp that many seconds earlier, as
    a smaller AMCL transform_tolerance would; it must stay below that tolerance, or the
    replay's own TF, filled as the recording plays, misses transforms that *localization*
    (the whole recording) still has. *shift*, a 4x4 map-frame transform, is applied on top
    of every map->odom the replay uses, in any mode (nav2_amcl's half-cell offset, or a
    known error to test the scoring). ``rows`` holds the error of the recording's own
    localization, ``used_rows`` the error of what the replay used.
    """

    def __init__(self, truth_pose, body_to_base: np.ndarray, localization, *, mode: str = "amcl",
                 refined=None, restamp: float = 0.0, base: str = "base_footprint",
                 shift: np.ndarray | None = None):
        if mode not in POSE_SOURCES or (mode == "scanmatch") != (refined is not None):
            raise ValueError(f"mode {mode!r} with refined={refined is not None}")
        if restamp and mode != "amcl":
            raise ValueError("restamp applies to the amcl mode only")
        self.truth_pose = truth_pose  # time -> body pose in the world, or None
        self.body_to_base = body_to_base  # base frame's pose in the truth body's frame
        self.localization = localization
        self.restamp = restamp
        self.mode = mode
        self.refined = refined
        self.base = base
        self.shift = shift
        self.rows: list[tuple[float, ...]] = []
        self.used_rows: list[tuple[float, ...]] = []
        self.published = 0  # map->odom transforms published in place of the localization's
        self.fallbacks = 0  # of them, the localization's own (scanmatch with no recent match)

    def _error_row(self, at: float, est: np.ndarray, true_base: np.ndarray) -> tuple[float, ...]:
        d = est[:3, 3] - true_base[:3, 3]
        return (at, float(d[0]), float(d[1]), _wrap(_yaw(est) - _yaw(true_base)),
                float(true_base[0, 3]), float(true_base[1, 3]), _yaw(true_base))

    def _used(self, at: float, own: np.ndarray | None, odom_base: np.ndarray, body: np.ndarray | None):
        used = self._unshifted(at, own, odom_base, body)
        return used if used is None or self.shift is None else self.shift @ used

    def _unshifted(self, at: float, own: np.ndarray | None, odom_base: np.ndarray, body: np.ndarray | None):
        if self.mode == "amcl":
            # A lookup at *at* finds the transform first stamped *restamp* later.
            return self.localization(at + self.restamp) if self.restamp else own
        if self.mode == "oracle":
            return None if body is None else body @ self.body_to_base @ np.linalg.inv(odom_base)
        refined = self.refined(at)
        if refined is not None:
            return refined
        if own is not None:
            self.fallbacks += 1
        return own

    def __call__(self, transform) -> list:
        parent, child = transform.header.frame_id, transform.child_frame_id
        if parent == "map" and child == "odom":
            if self.mode != "amcl":
                return []
            if not self.restamp and self.shift is None:
                return [transform]
            if self.restamp:
                earlier = _stamp(transform.header) - self.restamp
                if earlier < 0:
                    return []
                stamp = rclpy.time.Time(nanoseconds=round(earlier * 1e9)).to_msg()
            else:
                # Keep the exact stamp: a float round trip can move it by a nanosecond, and a
                # lookup at the original stamp would then miss this transform.
                stamp = transform.header.stamp
            moved = _from_tf(transform) if self.shift is None else self.shift @ _from_tf(transform)
            return [_to_tf(moved, stamp, "map", "odom")]
        if parent != "odom" or child != self.base:
            return [transform]
        at = _stamp(transform.header)
        odom_base = _from_tf(transform)
        body = self.truth_pose(at)
        own = self.localization(at)
        used = self._used(at, own, odom_base, body)
        if body is not None:
            true_base = body @ self.body_to_base
            if own is not None:
                self.rows.append(self._error_row(at, own @ odom_base, true_base))
            if used is not None:
                self.used_rows.append(self._error_row(at, used @ odom_base, true_base))
        if self.mode == "amcl":
            return [transform]
        if used is None:
            return [] if self.mode == "oracle" else [transform]
        self.published += 1
        return [transform, _to_tf(used, transform.header.stamp, "map", "odom")]


# Scan-to-map refinement -------------------------------------------------------


def _occupied_cells(grid) -> np.ndarray:
    info = grid.info
    data = np.asarray(grid.data, dtype=np.int16).reshape(info.height, info.width)
    rows, cols = np.nonzero(data >= 65)
    o = info.origin
    yaw = Rotation.from_quat([o.orientation.x, o.orientation.y, o.orientation.z, o.orientation.w]).as_euler("zyx")[0]
    local = np.column_stack([(cols + 0.5) * info.resolution, (rows + 0.5) * info.resolution])
    return local @ _rot2(yaw).T + np.array([o.position.x, o.position.y])


RMS_CUTOFF = 0.3  # m; every scan-to-map RMS counts the points within this of the map


@dataclasses.dataclass
class ScanMatch:
    """One scan matched to the static map, starting from the localization."""

    stamp: float
    ok: bool
    inliers: int
    angle: float  # rad, the match's rotation about the laser
    shift: tuple[float, float]  # m, the match's move of the laser
    rms_before: float | None
    rms_after: float | None
    rms_truth: float | None  # the same scan placed at the true pose: how well the map fits the world
    map_odom: np.ndarray | None  # the corrected map->odom at the scan's stamp, when ok


@dataclasses.dataclass
class Scans:
    """The recording's laser scans, its TF and its static map, read once."""

    buffer: object  # tf2_ros.Buffer holding the whole recording
    scans: list  # (header stamp, frame, (N, 2) points in the laser frame)
    reference: np.ndarray  # occupied map cells in the map frame
    tree: cKDTree


def read_scans(bag: str, *, period: float = 0.2, beam_step: int = 1, max_range: float = 8.0) -> Scans:
    """A scan every *period* seconds, with the TF to place it and the static map."""
    import rclpy.duration
    from tf2_ros import Buffer

    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=bag, storage_id=""), rosbag2_py.ConverterOptions("cdr", "cdr"))
    types = {t.name: t.type for t in reader.get_all_topics_and_types()}
    reader.set_filter(rosbag2_py.StorageFilter(topics=["/tf", "/tf_static", "/scan", "/map"]))
    buffer = Buffer(cache_time=rclpy.duration.Duration(seconds=100000))
    scans, grid, last = [], None, -1e9
    while reader.has_next():
        name, data, _ = reader.read_next()
        message = deserialize_message(data, get_message(types[name]))
        if name == "/tf":
            for tr in message.transforms:
                buffer.set_transform(tr, "bag")
        elif name == "/tf_static":
            for tr in message.transforms:
                buffer.set_transform_static(tr, "bag")
        elif name == "/map":
            grid = message
        else:
            at = _stamp(message.header)
            if at - last >= period:
                last = at
                ranges = np.asarray(message.ranges, dtype=float)[::beam_step]
                angles = message.angle_min + message.angle_increment * beam_step * np.arange(len(ranges))
                keep = np.isfinite(ranges) & (ranges > message.range_min) & (ranges < min(max_range, message.range_max))
                xy = np.column_stack([ranges[keep] * np.cos(angles[keep]), ranges[keep] * np.sin(angles[keep])])
                scans.append((message.header.stamp, message.header.frame_id, xy))
    if grid is None:
        raise SystemExit("The bag has no /map.")
    reference = _occupied_cells(grid)
    return Scans(buffer, scans, reference, cKDTree(reference))


def _place(m: np.ndarray, xy: np.ndarray) -> np.ndarray:
    return xy @ m[:2, :2].T + m[:2, 3]


def _rms(distances: np.ndarray) -> float | None:
    finite = distances[np.isfinite(distances)]
    return float(np.sqrt(np.mean(finite ** 2))) if len(finite) else None


def _base_laser(scans: Scans, frame: str, stamp) -> np.ndarray:
    import rclpy.time

    return _from_tf(scans.buffer.lookup_transform("base_footprint", frame, rclpy.time.Time.from_msg(stamp)))


def _rms_near_map(scans: Scans, points: np.ndarray) -> float | None:
    distance, _ = scans.tree.query(points, distance_upper_bound=RMS_CUTOFF)
    return _rms(distance)


def _se2(angle: float, shift: np.ndarray, pivot: np.ndarray) -> np.ndarray:
    """x' = R (x - pivot) + pivot + shift, as a 4x4 map-frame transform."""
    r = _rot2(angle)
    m = np.eye(4)
    m[:2, :2] = r
    m[:2, 3] = pivot + shift - r @ pivot
    return m


def fit_map_to_world(scans: Scans, truth_pose, body_to_base: np.ndarray, *, every: int = 5) -> dict:
    """The rigid SE(2) motion that best lays the map over the world.

    Every *every*-th scan is placed at the robot's true pose (the world frame) and all of
    them are matched to the map at once, about their centroid. A map made apart from
    the sim world (from the real room) sits a few centimetres and a fraction of a
    degree off it, the same everywhere when the map is a rigid copy.
    """
    placed = []
    for stamp, frame, xy in scans.scans[::every]:
        body = truth_pose(stamp.sec + stamp.nanosec * 1e-9)
        if body is None or len(xy) == 0:
            continue
        placed.append(_place(body @ body_to_base @ _base_laser(scans, frame, stamp), xy))
    if not placed:
        raise SystemExit("No scan falls inside the truth's time span.")
    source = np.concatenate(placed)
    pivot = source.mean(axis=0)
    found = icp_2d(source, scans.tree, scans.reference, pivot,
                   schedule=(0.4, 0.3, 0.2, 0.15, 0.1, 0.08, 0.06, 0.05, 0.05, 0.05, 0.05, 0.05))
    if found is None:
        raise SystemExit("The scans at the true pose do not overlap the map.")
    angle, shift, inliers, _ = found
    m = _se2(angle, shift, pivot)
    return {"matrix": m, "angle_deg": round(float(np.degrees(angle)), 3),
            "t": [round(float(v), 4) for v in m[:2, 3]], "points": len(source), "inliers": inliers,
            "rms_before": _rms_near_map(scans, source),
            "rms_after": _rms_near_map(scans, _apply_2d(source, angle, shift, pivot))}


def truth_in_map(truth: dict, map_from_world: np.ndarray) -> dict:
    """The truth boxes moved into the map frame: each centre moved, each size kept.

    The boxes stay axis-aligned, so a corner is off by its distance from the centre
    times the angle: about 0.01 m for a sofa's half-length at 0.6 degrees.
    """
    out = {}
    for name, known in truth.items():
        low, high = np.asarray(known["min"], float), np.asarray(known["max"], float)
        center = (low + high) / 2
        moved = map_from_world[:3, :3] @ center + map_from_world[:3, 3]
        out[name] = known | {"min": (moved - (high - low) / 2).tolist(), "max": (moved + (high - low) / 2).tolist()}
    return out


def scan_corrections(scans: Scans, truth_pose, body_to_base: np.ndarray, *,
                     limit_shift: float = 0.4, limit_angle: float = np.radians(6.0),
                     min_inliers: int = 120, min_share: float = 0.5) -> list[ScanMatch]:
    """Match each scan to the static map, starting from the localization at its stamp.

    An accepted match's correction C, a map-frame motion, gives the absolute map->odom
    C @ M, where M is the localization's map->odom a TF lookup at the scan's stamp
    returns: what a refinement node would publish from that scan on.
    """
    import rclpy.time
    from tf2_ros import TransformException

    tree, reference = scans.tree, scans.reference
    out = []
    for stamp, frame, xy in scans.scans:
        at = stamp.sec + stamp.nanosec * 1e-9
        when = rclpy.time.Time.from_msg(stamp)
        try:
            est = _from_tf(scans.buffer.lookup_transform("map", frame, when))
            map_odom = _from_tf(scans.buffer.lookup_transform("map", "odom", when))
            base_laser = _base_laser(scans, frame, stamp)
        except TransformException:
            continue
        if len(xy) < min_inliers:
            continue
        source = _place(est, xy)
        pivot = est[:2, 3]
        found = icp_2d(source, tree, reference, pivot, schedule=(0.4, 0.3, 0.2, 0.12, 0.08, 0.06, 0.05, 0.05, 0.05))
        body = truth_pose(at)
        rms_truth = None if body is None else _rms_near_map(scans, _place(body @ body_to_base @ base_laser, xy))
        rms_before = _rms_near_map(scans, source)
        if found is None:
            out.append(ScanMatch(at, False, 0, 0.0, (0.0, 0.0), rms_before, None, rms_truth, None))
            continue
        angle, shift, inliers, _ = found
        ok = bool(inliers >= min_inliers and inliers / len(source) >= min_share
                  and abs(angle) <= limit_angle and np.linalg.norm(shift) <= limit_shift)
        out.append(ScanMatch(
            at, ok, inliers, float(angle), (float(shift[0]), float(shift[1])), rms_before,
            _rms_near_map(scans, _apply_2d(source, angle, shift, pivot)), rms_truth,
            _se2(angle, shift, pivot) @ map_odom if ok else None,
        ))
    return out


class HeldMapOdom:
    """The map->odom of the latest accepted scan match, as an online refinement node holds it.

    A match is usable *latency* seconds after its scan's stamp, and for *max_age*
    seconds after that stamp; past that (no accepted match lately) there is none.
    """

    def __init__(self, matches: list[ScanMatch], *, latency: float = 0.05, max_age: float = 2.0):
        kept = [m for m in matches if m.ok]
        self.stamps = np.array([m.stamp for m in kept])
        self.map_odoms = [m.map_odom for m in kept]
        self.latency = latency
        self.max_age = max_age

    def __call__(self, at: float) -> np.ndarray | None:
        i = int(np.searchsorted(self.stamps + self.latency, at, side="right")) - 1
        if i < 0 or at - self.stamps[i] > self.max_age:
            return None
        return self.map_odoms[i]


# Scoring points against boxes ------------------------------------------------


def _outside(points: np.ndarray, low, high) -> np.ndarray:
    """Each point's distance to the axis-aligned box, zero inside."""
    below = np.maximum(np.asarray(low) - points, 0.0)
    above = np.maximum(points - np.asarray(high), 0.0)
    return np.linalg.norm(np.maximum(below, above), axis=1)


def _assign(points: np.ndarray, truth: dict, kind: str, limit: float = 0.3):
    """The truth box of *kind* whose outside distance is smallest at the median, within *limit*."""
    best, best_value, best_d = None, None, None
    for name, known in truth.items():
        if known["kind"] != kind:
            continue
        d = _outside(points, known["min"], known["max"])
        value = float(np.median(d))
        if value <= limit and (best_value is None or value < best_value):
            best, best_value, best_d = name, value, d
    return best, best_d


def _yaw_rate(truth_pose, at: float, half: float = 0.1) -> float | None:
    """The robot's true turn rate at *at*, rad/s, over a window of 2 * *half* seconds."""
    before, after = truth_pose(at - half), truth_pose(at + half)
    if before is None or after is None:
        return None
    return abs(_wrap(_yaw(after) - _yaw(before))) / (2 * half)


def detection_rows(steps: list[rm.Step], truth: dict, config: MergeConfig, truth_pose) -> list[dict]:
    """Each detection the memory merged, scored against the truth box of its layer.

    An anchor label is scored against the furniture and any other against the objects,
    so a misplaced cup is not credited to the table it sits on; a label the memory
    ignores is skipped, as the memory drops it. A detection with no box of its layer
    within _assign's limit keeps a row with ``truth`` and the distances None, so a
    pose source that throws detections far off is counted, not silently left out.
    ``offset_xy`` is the detection's centroid minus its truth box centre. A partial view's
    centroid sits toward the camera, so it compares pose sources rather than measuring an
    error by itself. ``center_xy`` is the centroid in the map frame and ``idx`` the
    detection's place in its array, so ``(t, idx)`` pairs a detection across runs of one
    recording whatever truth box each run assigned it to.
    """
    rows = []
    for step in steps:
        if not step.detections:
            continue
        turn = _yaw_rate(truth_pose, step.detections[0].stamp)
        for idx, d in enumerate(step.detections):
            if len(d.points) < 10 or d.label in config.ignore_labels:
                continue
            kind = "furniture" if config.layer_of(d.label) == ANCHOR else "object"
            name, distance = _assign(d.points, truth, kind)
            center = d.points.mean(axis=0)
            camera = None if d.camera_position is None else np.asarray(d.camera_position)
            matched = name is not None
            true_center = np.add(truth[name]["min"], truth[name]["max"]) / 2 if matched else None
            rows.append({
                "t": round(d.stamp, 3), "idx": idx, "label": d.label, "truth": name, "kind": kind,
                "n": len(d.points), "center_xy": [round(float(v), 4) for v in center[:2]],
                "offset_xy": [round(float(v), 4) for v in center[:2] - true_center[:2]] if matched else None,
                "med": float(np.median(distance)) if matched else None,
                "p90": float(np.percentile(distance, 90)) if matched else None,
                "inside": float(np.mean(distance < 0.01)) if matched else None,
                "range": None if camera is None else float(np.linalg.norm(center[:2] - camera[:2])),
                "turn": turn,
            })
    return rows


def nearest_rows(result: rm.Run, truth: dict, radius: float = 0.3) -> tuple[list[dict], int]:
    """The true objects matched one to one to the present movable tracks, by box centre in xy.

    The replay's scoring matches a track only within 0.15 m, so a badly placed track
    drops out of the per-track metrics; this keeps it, up to *radius*. The matching is
    a minimum-total-distance assignment, so an object that was never detected cannot
    take a neighbour's track (objects on one table sit 0.34 m apart). A pair counts only
    where the track's box spans the object's height, as in that scoring, and only
    tracks the memory holds as present (not missing or held) take part. Returns a row
    per true object (``err_xy`` and ``center_offset_xy``, the track's box centre minus the
    object's, None when unmatched) and the count of present movable tracks no object took.
    """
    from scipy.optimize import linear_sum_assignment

    tracks = [t for t in result.memory.confirmed()
              if t.layer != ANCHOR and t.state == PRESENT and t.box is not None]
    boxes = [(t, *t.box.bounds()) for t in tracks]
    objects = [(name, known) for name, known in truth.items() if known["kind"] == "object"]
    blocked = 1e6
    cost = np.full((len(objects), len(boxes)), blocked)
    for i, (_, known) in enumerate(objects):
        true_center = np.add(known["min"], known["max"]) / 2
        for j, (_, low, high) in enumerate(boxes):
            if low[2] > known["max"][2] + 0.05 or high[2] < known["min"][2] - 0.05:
                continue
            distance = float(np.linalg.norm((np.asarray(low)[:2] + np.asarray(high)[:2]) / 2 - true_center[:2]))
            if distance <= radius:
                cost[i, j] = distance
    pairs = {}
    if cost.size:
        for i, j in zip(*linear_sum_assignment(cost)):
            if cost[i, j] < blocked:
                pairs[i] = j
    rows = []
    for i, (name, known) in enumerate(objects):
        if i not in pairs:
            rows.append({"truth": name, "err_xy": None, "center_offset_xy": None, "label": None, "id": None,
                         "points": None})
            continue
        track, low, high = boxes[pairs[i]]
        offset = (np.asarray(low)[:2] + np.asarray(high)[:2]) / 2 - (np.add(known["min"], known["max"]) / 2)[:2]
        rows.append({"truth": name, "err_xy": round(float(cost[i, pairs[i]]), 4),
                     "center_offset_xy": [round(float(v), 4) for v in offset],
                     "label": track.label, "id": track.object_id, "points": len(track.points)})
    return rows, len(boxes) - len(pairs)


def track_rows(result: rm.Run, scored: dict, truth: dict) -> list[dict]:
    by_id = {t.object_id: t for t in result.memory.confirmed() if t.object_id is not None}
    rows = []
    for row in scored["tracks"]:
        name = row["truth"]
        track = by_id.get(row["id"])
        if name is None or track is None or len(track.points) == 0:
            continue
        known = truth[name]
        true_size = np.subtract(known["max"], known["min"])
        true_center = np.add(known["max"], known["min"]) / 2
        distance = _outside(track.points, known["min"], known["max"])
        # The box itself, not the score's centre, which is rounded to 1 mm.
        center = np.add(*track.box.bounds()) / 2 if track.box is not None else np.asarray(row["center"])
        rows.append({
            "truth": name, "kind": known["kind"], "layer": row["layer"], "label": row["label"],
            "points": len(track.points),
            "size": row["size"], "true_size": [round(float(v), 3) for v in true_size],
            "excess_xy": round(float(max(row["size"][0] - true_size[0], row["size"][1] - true_size[1])), 3),
            "center_err_xy": round(float(np.linalg.norm(np.subtract(row["center"][:2], true_center[:2]))), 3),
            "center_offset_xy": [round(float(v), 4) for v in center[:2] - true_center[:2]],
            "med": round(float(np.median(distance)), 4), "p90": round(float(np.percentile(distance, 90)), 4),
            "inside": round(float(np.mean(distance < 0.01)), 3),
        })
    return rows


# Corrections -----------------------------------------------------------------


def _kabsch_2d(source: np.ndarray, target: np.ndarray, pivot: np.ndarray) -> tuple[float, np.ndarray]:
    """The SE(2) rotation (about *pivot*) and translation that best move source onto target, in xy."""
    s, t = source[:, :2] - pivot, target[:, :2] - pivot
    sc, tc = s.mean(axis=0), t.mean(axis=0)
    h = (s - sc).T @ (t - tc)
    angle = float(np.arctan2(h[0, 1] - h[1, 0], h[0, 0] + h[1, 1]))
    c, n = np.cos(angle), np.sin(angle)
    r = np.array([[c, -n], [n, c]])
    return angle, tc - r @ sc


def _apply_2d(points: np.ndarray, angle: float, shift: np.ndarray, pivot: np.ndarray) -> np.ndarray:
    c, n = np.cos(angle), np.sin(angle)
    out = points.copy()
    xy = points[:, :2] - pivot
    out[:, 0] = c * xy[:, 0] - n * xy[:, 1] + pivot[0] + shift[0]
    out[:, 1] = n * xy[:, 0] + c * xy[:, 1] + pivot[1] + shift[1]
    return out


def icp_2d(source: np.ndarray, tree: cKDTree, reference: np.ndarray, pivot: np.ndarray,
           schedule=(0.15, 0.10, 0.06, 0.04, 0.04, 0.04)):
    """Trimmed point-to-point ICP in SE(2) about *pivot*. Returns angle, shift, inliers, rms."""
    angle, shift = 0.0, np.zeros(2)
    inliers, rms = 0, None
    for limit in schedule:
        moved = _apply_2d(source, angle, shift, pivot)
        distance, nearest = tree.query(moved, distance_upper_bound=limit)
        keep = np.isfinite(distance)
        inliers = int(keep.sum())
        if inliers < 30:
            return None
        d_angle, d_shift = _kabsch_2d(moved[keep], reference[nearest[keep]], pivot)
        # Compose: x' = R_d (R x + t) + t_d about the same pivot.
        c, n = np.cos(d_angle), np.sin(d_angle)
        shift = np.array([[c, -n], [n, c]]) @ shift + d_shift
        angle += d_angle
        rms = float(np.sqrt(np.mean(distance[keep] ** 2)))
    return angle, shift, inliers, rms


def _rot2(angle: float) -> np.ndarray:
    c, n = np.cos(angle), np.sin(angle)
    return np.array([[c, -n], [n, c]])


@dataclasses.dataclass
class ArrayRegistration:
    """Register each array to the confirmed tracks' points, with a persistent correction.

    A localization error is one rigid motion of the map->odom link, the same for every
    detection of an array and slow to change, so the correction is kept as one map-frame
    SE(2) transform x' = R x + t. Each array is moved by it first; ICP (about the camera,
    where it is well conditioned) then measures what is left, and *gain* of that joins
    the correction. The camera view and the hands move with every array, an empty one
    too, so the memory's view checks see the same frame as its tracks. Labels the memory
    ignores stay out of the ICP, as they are absent from the tracks it matches against.
    """

    ignore_labels: tuple = ()
    gain: float = 0.5
    max_shift: float = 0.35
    max_angle: float = np.radians(6.0)
    min_inliers: int = 150
    min_share: float = 0.35
    refresh_s: float = 2.0
    angle: float = 0.0
    t: np.ndarray = dataclasses.field(default_factory=lambda: np.zeros(2))
    tree: cKDTree | None = None
    reference: np.ndarray | None = None
    built_at: float = -1e9
    log: list = dataclasses.field(default_factory=list)

    def _reference(self, memory: ObjectMemory, now: float) -> None:
        if now - self.built_at < self.refresh_s and self.tree is not None:
            return
        clouds = [t.points for t in memory.confirmed() if len(t.points)]
        if clouds:
            self.reference = np.vstack(clouds)
            self.tree = cKDTree(self.reference)
        self.built_at = now

    def _move(self, xy: np.ndarray) -> np.ndarray:
        return xy @ _rot2(self.angle).T + self.t

    def __call__(self, memory: ObjectMemory, step: rm.Step):
        if step.view is None:
            return step
        self._reference(memory, step.now)
        for d in step.detections:
            d.points = d.points.copy()
            d.points[:, :2] = self._move(d.points[:, :2])
        pivot = self._move(np.asarray(step.view.position[:2], dtype=float)[None, :])[0]
        clouds = [d.points for d in step.detections if d.label not in self.ignore_labels]
        if self.tree is not None and clouds:
            source = np.vstack(clouds)
            found = icp_2d(source, self.tree, self.reference, pivot)
            if found is not None:
                angle, shift, inliers, rms = found
                share = inliers / len(source)
                ok = bool(inliers >= self.min_inliers and share >= self.min_share
                          and abs(angle) <= self.max_angle and np.linalg.norm(shift) <= self.max_shift)
                self.log.append((step.now, angle, float(shift[0]), float(shift[1]), inliers, share, rms, ok))
                if ok:
                    a, s = self.gain * angle, self.gain * shift
                    for d in step.detections:
                        d.points = _apply_2d(d.points, a, s, pivot)
                    # About the pivot: x' = R_d (x - p) + p + s, so t_d = p + s - R_d p.
                    r_d = _rot2(a)
                    t_d = pivot + s - r_d @ pivot
                    self.angle += a
                    self.t = r_d @ self.t + t_d
        turn = Rotation.from_euler("z", self.angle)
        for i, d in enumerate(step.detections):
            if d.camera_position is not None:
                cam = np.asarray(d.camera_position, dtype=float)
                cam[:2] = self._move(cam[None, :2])[0]
                step.detections[i] = dataclasses.replace(
                    d, camera_position=tuple(cam),
                    camera_rotation=None if d.camera_rotation is None else tuple(
                        (turn * Rotation.from_quat(d.camera_rotation)).as_quat()),
                )
        cam = np.asarray(step.view.position, dtype=float)
        cam[:2] = self._move(cam[None, :2])[0]
        rot = (turn * Rotation.from_quat(step.view.rotation)).as_quat()
        step.view = dataclasses.replace(step.view, position=tuple(cam), rotation=tuple(rot))
        if step.hands:
            step.hands = {name: (*self._move(np.array([[x, y]]))[0], z) for name, (x, y, z) in step.hands.items()}
        return step


@dataclasses.dataclass
class TrackRegistration:
    """Register each detection on its own to the confirmed track of its layer it overlaps most.

    A label the memory ignores is skipped, and a cup is matched only to movable tracks,
    so it cannot be pulled onto the table it stands on.
    """

    config: MergeConfig = dataclasses.field(default_factory=MergeConfig)
    radius: float = 0.05
    min_overlap: float = 0.3
    max_shift: float = 0.10
    max_angle: float = np.radians(10.0)
    log: list = dataclasses.field(default_factory=list)

    def __call__(self, memory: ObjectMemory, step: rm.Step):
        if not step.detections:
            return step
        tracks = [t for t in memory.confirmed() if t.state == PRESENT and len(t.points) >= 20]
        boxes = [(t, *t.box.bounds()) for t in tracks if t.box is not None]
        for d in step.detections:
            if d.label in self.config.ignore_labels:
                continue
            layer = self.config.layer_of(d.label)
            best, best_share = None, 0.0
            center = d.points.mean(axis=0)
            for t, low, high in boxes:
                if t.layer != layer:
                    continue
                if np.any(center < np.asarray(low) - 0.15) or np.any(center > np.asarray(high) + 0.15):
                    continue
                distance, _ = t.tree().query(d.points, distance_upper_bound=self.radius)
                share = float(np.isfinite(distance).mean())
                if share > best_share:
                    best, best_share = t, share
            if best is None or best_share < self.min_overlap:
                continue
            found = icp_2d(d.points, best.tree(), best.points, center[:2], schedule=(0.08, 0.05, 0.04, 0.03, 0.03))
            if found is None:
                continue
            angle, shift, inliers, rms = found
            ok = abs(angle) <= self.max_angle and np.linalg.norm(shift) <= self.max_shift
            self.log.append((d.stamp, best.layer, angle, float(shift[0]), float(shift[1]), inliers, rms, ok))
            if ok:
                d.points = _apply_2d(d.points, angle, shift, center[:2])
        return step


def _recorded(adjuster, merged: list):
    """An adjust hook that applies *adjuster* (when given) and keeps each array it passes on."""

    def adjust(memory, step):
        if adjuster is not None:
            step = adjuster(memory, step)
        if step is not None:
            merged.append(step)
        return step

    return adjust


# Summaries -------------------------------------------------------------------


def _quantiles(values, qs=(50, 90)) -> dict:
    values = [v for v in values if v is not None]
    if not values:
        return {}
    return {f"p{q}": round(float(np.percentile(values, q)), 4) for q in qs} | {"n": len(values)}


def _pose_quantiles(rows: list) -> dict:
    if not rows:
        return {}
    p = np.asarray(rows)
    return {
        "xy": _quantiles(np.hypot(p[:, 1], p[:, 2]).tolist(), (50, 90, 99)),
        "yaw_deg": _quantiles(np.degrees(np.abs(p[:, 3])).tolist(), (50, 90, 99)),
    }


def summarize(det_rows: list[dict], trk_rows: list[dict], near_rows: list[dict], extra_tracks: int,
              pose_rows: list) -> dict:
    """Quantiles of every scored population, each layer on its own.

    Furniture sits several times further outside its box than an object does, and the
    robot sees mostly furniture while it turns, so still and turning are split by layer
    too; pooled, the mix alone would make turning look worse.
    """
    out: dict = {}
    for kind in ("object", "furniture"):
        rows = [r for r in det_rows if r["kind"] == kind]
        out[f"det_{kind}_med"] = _quantiles([r["med"] for r in rows])
        out[f"det_{kind}_p90"] = _quantiles([r["p90"] for r in rows]) | {
            "unmatched": sum(r["truth"] is None for r in rows)}
        still = [r for r in rows if r["turn"] is not None and r["turn"] <= 0.05]
        turning = [r for r in rows if r["turn"] is not None and r["turn"] > 0.2]
        out[f"det_{kind}_p90_still"] = _quantiles([r["p90"] for r in still])
        out[f"det_{kind}_p90_turning"] = _quantiles([r["p90"] for r in turning])
        trows = [r for r in trk_rows if r["kind"] == kind]
        out[f"trk_{kind}_excess_xy"] = _quantiles([r["excess_xy"] for r in trows])
        out[f"trk_{kind}_center_err_xy"] = _quantiles([r["center_err_xy"] for r in trows])
        out[f"trk_{kind}_p90"] = _quantiles([r["p90"] for r in trows])
    out["near_object_err_xy"] = _quantiles([r["err_xy"] for r in near_rows]) | {
        "missing": sum(r["err_xy"] is None for r in near_rows), "extra": extra_tracks}
    if pose_rows:
        p = np.asarray(pose_rows)
        err = np.hypot(p[:, 1], p[:, 2])
        out["pose_err_xy"] = _quantiles(err.tolist(), (50, 90, 99))
        out["pose_err_yaw_deg"] = _quantiles(np.degrees(np.abs(p[:, 3])).tolist(), (50, 90, 99))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("bag")
    parser.add_argument("--poses", required=True, help="truth archive from tools/extract_sim_truth.py")
    parser.add_argument("--truth", required=True, help="truth boxes JSON")
    parser.add_argument("--robot-body", default=None, help="the robot's free-joint body (default: guess)")
    parser.add_argument("--robot-frame", default="base_footprint",
                        help="the TF frame at the robot body's origin (the sim's body is base_footprint)")
    parser.add_argument("--pose-source", choices=POSE_SOURCES, default="amcl")
    parser.add_argument("--truth-frame", choices=("world", "map"), default="world",
                        help="map: move the truth poses and boxes onto the map first (fit_map_to_world)")
    parser.add_argument("--amcl-restamp", type=float, default=0.0,
                        help="move AMCL's map->odom stamps this many seconds earlier (amcl only)")
    parser.add_argument("--map-shift", default=None, metavar="DX,DY",
                        help="translate every map->odom the replay uses by DX,DY metres in the map frame "
                             "(0.025,0.025 undoes nav2_amcl's half-cell offset on a 0.05 m map)")
    parser.add_argument("--shift-ms", type=float, default=0.0)
    parser.add_argument("--correct", choices=("none", "array", "track"), default="none")
    parser.add_argument("--seed")
    parser.add_argument("--set", action="append", default=[], metavar="NAME=VALUE")
    parser.add_argument("--topic", default="/walkie_vision/sim/objects")
    parser.add_argument("--json", required=True)
    args = parser.parse_args()

    truth = json.loads(Path(args.truth).read_text())
    poses = TruthPoses(args.poses)
    body = args.robot_body or next((n for n in poses.names if "walkie" in n.lower() or "base" in n.lower()), None)
    if body is None:
        raise SystemExit(f"Name the robot body with --robot-body; bodies: {', '.join(poses.names)}")
    body_to_base = _static_offset(args.bag, args.robot_frame, "base_footprint")
    truth_pose = poses.interpolator(body)
    scans = read_scans(args.bag)
    world_fit = None
    if args.truth_frame == "map":
        world_fit = fit_map_to_world(scans, truth_pose, body_to_base)
        map_from_world, world_pose = world_fit["matrix"], truth_pose
        truth = truth_in_map(truth, map_from_world)

        def truth_pose(at: float):
            pose = world_pose(at)
            return None if pose is None else map_from_world @ pose

    matches = None
    refined = None
    if args.pose_source == "scanmatch":
        matches = scan_corrections(scans, truth_pose, body_to_base)
        refined = HeldMapOdom(matches)
    shift = None
    if args.map_shift:
        shift = np.eye(4)
        shift[:2, 3] = [float(v) for v in args.map_shift.split(",")]
    tap = PoseTap(truth_pose, body_to_base, tf_lookup(scans.buffer, "map", "odom"),
                  mode=args.pose_source, refined=refined, restamp=args.amcl_restamp, shift=shift)

    config = dataclasses.replace(MergeConfig(), **rm.parse_overrides(args.set))
    intake = rm.read_intake(args.bag, topic=args.topic, map_frame="map", merge_period=2.0,
                            rewrite_tf=tap, lookup_shift=args.shift_ms / 1000.0)

    array = ArrayRegistration(ignore_labels=tuple(config.ignore_labels)) if args.correct == "array" else None
    track = TrackRegistration(config=config) if args.correct == "track" else None
    merged: list[rm.Step] = []
    result = rm.run(intake, config, args.seed, adjust=_recorded(array if array is not None else track, merged))
    scored = rm.score(result, truth, object_radius=0.15, furniture_overlap=0.3)
    det_rows = detection_rows(merged, truth, config, truth_pose)
    trk_rows = track_rows(result, scored, truth)
    near_rows, extra_tracks = nearest_rows(result, truth)

    summary = {
        "args": vars(args), "robot_body": body,
        "arrays": intake.arrays, "tf_misses": intake.tf_misses, "detections": intake.detections,
        "confirmed": len(result.memory.confirmed()),
        "score": {k: v for k, v in scored.items() if k not in ("tracks", "object_claims", "furniture_claims", "expected_on")},
        "metrics": summarize(det_rows, trk_rows, near_rows, extra_tracks, tap.rows),
        "used_pose_err": _pose_quantiles(tap.used_rows),
        "published": {"map_odom": tap.published, "fallbacks": tap.fallbacks},
        "map_from_world": None if world_fit is None else {k: v for k, v in world_fit.items() if k != "matrix"},
    }
    if matches is not None:
        # The same scans on every side: the accepted ones, and all of them with a rejected
        # match keeping the localization's own placement.
        ok = [m for m in matches if m.ok]
        summary["scan_match"] = {
            "scans": len(matches), "accepted": len(ok),
            "accepted_rms": {"before": _quantiles([m.rms_before for m in ok]),
                             "after": _quantiles([m.rms_after for m in ok]),
                             "truth": _quantiles([m.rms_truth for m in ok])},
            "all_rms": {"before": _quantiles([m.rms_before for m in matches]),
                        "after": _quantiles([m.rms_after if m.ok else m.rms_before for m in matches]),
                        "truth": _quantiles([m.rms_truth for m in matches])},
        }
    if array is not None:
        accepted = [r for r in array.log if r[-1]]
        summary["array_log"] = {"tried": len(array.log), "accepted": len(accepted),
                                "final_angle_deg": round(float(np.degrees(array.angle)), 3),
                                "final_t": [round(float(v), 3) for v in array.t]}
    if track is not None:
        accepted = [r for r in track.log if r[-1]]
        summary["track_log"] = {"tried": len(track.log), "accepted": len(accepted),
                                "shift_p50": round(float(np.median([np.hypot(r[3], r[4]) for r in accepted])), 4)
                                if accepted else None}
    print(json.dumps(summary["metrics"] | {"score": summary["score"], "used_pose_err": summary["used_pose_err"],
                                           "scan_match": summary.get("scan_match")}, indent=1))
    Path(args.json).write_text(json.dumps(summary | {
        "detections_rows": det_rows, "tracks_rows": trk_rows, "nearest_rows": near_rows,
        "pose_rows": tap.rows[::25], "used_pose_rows": tap.used_rows[::25],
        "scan_rows": None if matches is None else [
            (m.stamp, m.ok, m.inliers, m.rms_before, m.rms_after, m.rms_truth,
             float(np.degrees(m.angle)), *m.shift) for m in matches],
        "array_rows": None if array is None else array.log,
    }, indent=1, default=float))


if __name__ == "__main__":
    main()
