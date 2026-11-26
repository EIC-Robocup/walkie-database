"""Extract MuJoCo's free-joint world poses from a recording into a NumPy archive.

The sim publishes mujoco_ros2_control_msgs/FreeJointStateArray (FreeJointStatePublisherPlugin)
with the world pose of every free-joint body: the robot's base and each loose object. The
walkie-database environment cannot deserialize that message, so this tool runs in the
walkie-ros environment and writes a plain archive that tools/align_study.py reads:

    names          (B,) body names
    stamp          (N,) message header stamps in seconds (sim time)
    position       (N, B, 3) world positions
    orientation    (N, B, 4) world orientations as quaternions (x, y, z, w)

Bodies missing from a message keep NaN in that row.

Usage (walkie-ros environment):
    python tools/extract_sim_truth.py BAG_DIR OUT.npz [--topic /mujoco/free_joint_states]
"""

from __future__ import annotations

import argparse

import numpy as np
import rosbag2_py
from rclpy.serialization import deserialize_message
from rosidl_runtime_py.utilities import get_message


def read(bag: str, topic: str) -> dict[str, np.ndarray]:
    reader = rosbag2_py.SequentialReader()
    reader.open(
        rosbag2_py.StorageOptions(uri=bag, storage_id=""),
        rosbag2_py.ConverterOptions("cdr", "cdr"),
    )
    types = {meta.name: meta.type for meta in reader.get_all_topics_and_types()}
    if topic not in types:
        raise SystemExit(f"{bag} has no {topic}; topics: {sorted(types)}")
    reader.set_filter(rosbag2_py.StorageFilter(topics=[topic]))
    message_type = get_message(types[topic])

    names: list[str] = []
    index: dict[str, int] = {}
    stamps: list[float] = []
    rows: list[dict[int, tuple[tuple[float, ...], tuple[float, ...]]]] = []
    while reader.has_next():
        _, data, _ = reader.read_next()
        message = deserialize_message(data, message_type)
        row = {}
        for joint in message.free_joints:
            if joint.name not in index:
                index[joint.name] = len(names)
                names.append(joint.name)
            p, q = joint.pose.pose.position, joint.pose.pose.orientation
            row[index[joint.name]] = ((p.x, p.y, p.z), (q.x, q.y, q.z, q.w))
        stamps.append(message.header.stamp.sec + message.header.stamp.nanosec * 1e-9)
        rows.append(row)
    if not rows:
        raise SystemExit(f"{bag} has no messages on {topic}.")

    position = np.full((len(rows), len(names), 3), np.nan)
    orientation = np.full((len(rows), len(names), 4), np.nan)
    for i, row in enumerate(rows):
        for b, (p, q) in row.items():
            position[i, b] = p
            orientation[i, b] = q
    return {
        "names": np.array(names),
        "stamp": np.array(stamps),
        "position": position,
        "orientation": orientation,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("bag")
    parser.add_argument("out")
    parser.add_argument("--topic", default="/mujoco/free_joint_states")
    args = parser.parse_args()
    truth = read(args.bag, args.topic)
    np.savez_compressed(args.out, **truth)
    stamp = truth["stamp"]
    print(
        f"{len(stamp)} messages, {stamp[-1] - stamp[0]:.1f} s, "
        f"{len(truth['names'])} bodies: {', '.join(truth['names'])}"
    )


if __name__ == "__main__":
    main()
