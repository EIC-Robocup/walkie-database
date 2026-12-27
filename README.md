# Walkie Database

Long-term memory for Walkie, the EIC RoboCup 2026 team's robot. One ROS 2
node keeps conversations, people, objects and rooms in one SQLite file, and
searches them by meaning (vector search with
[sqlite-vec](https://alexgarcia.xyz/sqlite-vec/)), by position and by words.
[Pixi](https://pixi.sh) installs all of it, ROS 2 Jazzy included.

**Documentation:** <https://eic-robocup-2026.github.io/walkie-database/>

- [Getting Started](https://eic-robocup-2026.github.io/walkie-database/getting-started/):
  install and run the node, step by step.
- [Setup Log](https://eic-robocup-2026.github.io/walkie-database/setup/):
  how this repository was built, with explanations.
- [Architecture](https://eic-robocup-2026.github.io/walkie-database/architecture/):
  the tables, the search indexes, and the decisions behind them.

## What is where

Two words come up everywhere.

- **Scene graph**: the things the robot knows and how they relate. It holds the rooms, the
  furniture and its top surfaces, the objects, and which object is `on` or `inside` which.
  The code, the logs and some pages call it the *object memory*. It is the same thing.
- **Store**: the database itself, which is one SQLite file.

| Part            | What it does                                                | Where in `src/walkie_database/` |
| --------------- | ----------------------------------------------------------- | ------------------------------- |
| **Scene graph** | Turns camera detections into objects, saves them, and answers "where is the bottle?" | `object_memory/`, `objects.py`, `scene.py`, `queries.py` |
| **Database**    | Opens the file, holds its tables (`store/migrations/`), locks it, and finds the vector tables | `store/`, `vector_tables.py` |
| **People**      | Sessions, people, faces and appearances                     | `people.py`                     |
| **Task log**    | What happened during a task                                 | `events.py`                     |
| **ROS**         | The node, its services, and messages in and out             | `node.py`, `ros/`               |
| **Setup**       | Builds, restores or fakes a store. The node never loads it  | `seeds/`, `demo.py`             |
| **Shared**      | Refusals, rotations, and the check that a store fits its map | `errors.py`, `geometry.py`, `maps.py` |

How a bottle gets into the scene graph, and out again:

1. `ros/vision_input.py` checks the camera's detections and moves them into the map frame.
2. `object_memory/fusion.py` merges them into objects, in RAM.
3. `object_memory/persistence.py` saves the objects about every 2 seconds, and decides what
   is `on` what.
4. `queries.py` answers a search from the store, not from RAM.

[Repository layout](#repository-layout) describes every file.

## Quick start

```bash
curl -fsSL https://pixi.sh/install.sh | sh  # once per computer, then reopen the terminal
git clone https://github.com/EIC-Robocup-2026/walkie-database.git
cd walkie-database
pixi install
pixi run import-interfaces   # clones the walkie-vision commit in ros2_ws.repos
pixi run build-msgs          # builds walkie_vision_msgs and walkie_database_msgs in ros2_ws/
pixi run test
```

Run the node. It creates `data/walkie.db` and brings its schema up to date:

```bash
pixi run db-node
```

Every `pixi run` uses the Zenoh middleware, like walkie-ros and the robot.
Other nodes see this one only through a Zenoh router on the same computer.
The robot and walkie-ros's simulation already run one. Elsewhere, start it
first, in its own terminal:

```bash
pixi run ros2 run rmw_zenoh_cpp rmw_zenohd
```

Look inside the file, read-only, while the node runs:

```bash
pixi run db-shell
```

Or fill a separate file with a sample house, and browse it in a web browser
at <http://127.0.0.1:8001>:

```bash
pixi run db-seed
pixi run db-browse
```

## Tasks

| Command               | What it does                                                        |
| --------------------- | ------------------------------------------------------------------- |
| `pixi run import-interfaces` | Clone the walkie-vision commit that `ros2_ws.repos` pins into `ros2_ws/src/walkie-vision`. |
| `pixi run build-msgs` | Build `walkie_vision_msgs` and the node's own messages and services, `walkie_database_msgs`, in `ros2_ws/` with colcon. |
| `pixi run db-node`    | Run the database node. It owns and writes `data/walkie.db`.         |
| `pixi run db-shell`   | Open `data/walkie.db` read-only in `sqlite3`, with sqlite-vec loaded. |
| `pixi run db-seed`    | Write a made-up sample house, people and conversation to `data/demo.db`. Never touches `walkie.db`, and is not a store's seed. |
| `pixi run db-memory`  | Run the node on a seeded store, gated on its map. Append `-p db_path:=`, `-p map_folder:=` and `-p map_id:=`. |
| `pixi run db-seed-store` | Build a store's seed from reviewed room, anchor and catalogue files. Every path is an argument. |
| `pixi run db-seed-sim` | Build a seed from a sim world's authoring file, a locations file and a room-names file. |
| `pixi run db-restore` | Reset a stopped store to a seed, keeping its ID lineage. |
| `pixi run db-browse`  | Browse every database in `data/` read-only at <http://127.0.0.1:8001>. |
| `pixi run test`       | Run the tests. They use throwaway databases and need no robot.      |
| `pixi run docs`       | Serve the documentation at <http://127.0.0.1:8000>.                 |
| `pixi run docs-build` | Build the documentation, failing on any warning.                    |

`pixi task list` shows every task.

## Repository layout

The package is grouped by concept
([ADR-0031](docs/architecture/decisions/0031-package-layout.md)). Paths in the first
group are under `src/walkie_database/`. "Where do I..." in
[The Database](docs/architecture/database.md#where-do-i) says where to start for a
common change.

| Path                         | What it holds                                                    |
| ---------------------------- | ---------------------------------------------------------------- |
| `node.py`                    | The ROS 2 node that owns the database. `python -m walkie_database.node` starts it |
| `errors.py`                  | The refusals a caller may show: `Refused`, `WriteConflict`, `Rejected` |
| `geometry.py`                | Rotations by a unit quaternion, and `FramePose` for distances in a reference frame |
| `vector_tables.py`           | Finds each model's vector table in the schema, and scales a vector to length 1 |
| `maps.py`                    | Reads a map folder for its digest, and checks a store against it (the map gate) |
| `people.py`                  | The SQL behind the people and session services                   |
| `objects.py`                 | Object ids, new object rows, tombstones and object vectors       |
| `scene.py`                   | Rooms, surfaces, the catalogue and relations                     |
| `events.py`                  | The task's event log                                             |
| `queries.py`                 | `ObjectRepository`, the object reads behind the node's query services |
| `demo.py`                    | The made-up sample house that `db-seed` writes                   |
| `store/`                     | The store's plumbing                                             |
| `store/connection.py`        | Opens the file with the same settings every time, and runs transactions |
| `store/migrate.py`           | Applies the schema migrations                                    |
| `store/migrations/`          | The schema, as numbered SQL files. A change is a new file        |
| `store/lock.py`              | The store's exclusive lock and its atomic replacement            |
| `store/ledger.py`            | Records the outcome of each write that carries a `request_id`, so a retry gets it back |
| `seeds/`                     | What a store starts with                                         |
| `seeds/build.py`             | Builds a store's seed from reviewed files (`db-seed-store`)      |
| `seeds/sim.py`               | Adapts a sim world's files into `seeds.build` (`db-seed-sim`)    |
| `seeds/mujoco_furniture.py`  | Measures a sim world's furniture from its MuJoCo scene, as seed anchors |
| `seeds/restore.py`           | Resets a stopped store to a seed (`db-restore`)                  |
| `ros/`                       | The ROS adapters. Only they and `node.py` import ROS             |
| `ros/messages.py`            | Turns the store's records into service messages, and refuses a value a field cannot hold |
| `ros/vision_input.py`        | Checks a detection array from vision, and moves its detections into the map frame |
| `ros/frames.py`              | The TF thread, and the centroids that `localize_objects` answers |
| `ros/markers.py`             | The object memory's markers and point cloud                      |
| `object_memory/`             | Detections to remembered objects                                 |
| `object_memory/fusion.py`    | Merges detections into objects in RAM, with no ROS and no SQL    |
| `object_memory/persistence.py` | Saves the objects, their top surfaces and `on` relations, and loads them at start |

| Path                                | What it holds                                             |
| ----------------------------------- | --------------------------------------------------------- |
| `src/walkie_map_id.py`              | The canonical map digest, standard library only. Other repositories use this exact file |
| `ros2_ws/src/walkie_database_msgs/` | The node's messages and services, built by `build-msgs`   |
| `ros2_ws.repos`                     | The walkie-vision commit whose messages this repository nests |
| `tools/`                            | Tools that run outside the node                           |
| `tools/import_interfaces.py`        | Clones that commit into `ros2_ws/src/walkie-vision`, which Git ignores |
| `tools/replay_memory.py`            | Replays a recorded detection topic through the object memory offline, and scores it (`memory-replay`) |
| `scripts/activate.sh`               | Adds the `build-msgs` output to every `pixi run`          |
| `datasette-plugins/`                | Datasette plugins for `db-browse`                         |
| `tests/`                            | The tests. A file named after a module is named after its home, with the subpackage as prefix, as `test_seeds_build.py` |
| `data/`                             | The database files. Not in Git.                           |
| `docs/`                             | The documentation site (MkDocs), with the decisions in `docs/architecture/decisions/` |

`scripts/` sets things up or starts them, `tools/` is offline analysis, and an
evaluation is a scored run. This repository's one evaluation is
`tools/replay_memory.py`, which scores a replay offline, so it lives in `tools/`.

## Import rules

`[tool.importlinter]` in `pyproject.toml` holds the package's import rules, and
`pixi run test` checks them (`tests/test_import_contracts.py`).

| Rule                                         | What it means                                              |
| -------------------------------------------- | ---------------------------------------------------------- |
| Only the node and the ROS adapters touch ROS | Only `node.py` and `ros/` import `rclpy` or a message package |
| The code that handles topics runs no SQL     | `ros/vision_input.py`, `ros/frames.py`, `ros/markers.py` and `object_memory/fusion.py` import no SQL module |
| The database loads no model                  | Nothing imports `torch`, `transformers` or another model library |
| Each layer imports only the layers below it  | Top first: `node`; `ros`, `seeds`, `demo`; `queries`, `object_memory`; `events`; `people`, `objects`, `scene`; `vector_tables`, `maps`; `store`; `errors`, `geometry`. Modules that share a layer import nothing from each other, except `people`, `objects` and `scene`, which may (`scene` imports `objects`) |
