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

| Path                                | What it holds                                             |
| ----------------------------------- | --------------------------------------------------------- |
| `src/walkie_database/node.py`       | The ROS 2 node that owns the database                     |
| `src/walkie_database/ros/messages.py` | Turns the store's records into service messages, and refuses a value a field cannot hold |
| `src/walkie_database/ros/vision_input.py` | Checks a detection array from vision, and moves its detections into the map frame |
| `src/walkie_database/ros/frames.py` | The TF thread, and the centroids that `localize_objects` answers |
| `src/walkie_database/ros/markers.py` | The object memory's markers and point cloud               |
| `src/walkie_database/object_memory/fusion.py` | The object memory: merges detections into objects in RAM, with no ROS and no SQL |
| `src/walkie_database/object_memory/persistence.py` | Saves the object memory's objects, surfaces and `on` relations, and loads them at start |
| `src/walkie_database/people.py`     | The SQL behind the people and session services            |
| `src/walkie_database/vector_tables.py` | Finds each model's vector table, and scales a vector to length 1 |
| `src/walkie_database/errors.py`     | The refusals a caller may show                            |
| `src/walkie_database/store/connection.py` | Opens the file with the same settings every time    |
| `src/walkie_database/store/migrate.py` | Applies the schema migrations                          |
| `src/walkie_database/store/migrations/` | The schema, as numbered SQL files                     |
| `src/walkie_database/store/ledger.py` | Records the outcome of each write that carries a `request_id`, so a retry gets it back |
| `src/walkie_database/store/lock.py` | The store's exclusive lock and its atomic replacement     |
| `src/walkie_database/scene.py`      | Rooms, surfaces, the catalogue and relations              |
| `src/walkie_database/events.py`     | The task's event log                                      |
| `src/walkie_database/demo.py`       | The sample data that `db-seed` writes                     |
| `src/walkie_database/maps.py`       | Reads a map folder for its digest, and checks a store against it (the map gate) |
| `src/walkie_database/seeds/build.py` | Builds a store's seed from reviewed files                |
| `src/walkie_database/seeds/sim.py`  | Adapts a sim world's files into `seeds.build`             |
| `src/walkie_database/seeds/mujoco_furniture.py` | Measures a sim world's furniture from its MuJoCo scene, as seed anchors |
| `src/walkie_database/seeds/restore.py` | Resets a stopped store to a seed                       |
| `src/walkie_map_id.py`              | The canonical map digest. Other repositories use this exact file |
| `ros2_ws/src/walkie_database_msgs/` | The node's messages and services, built by `build-msgs`   |
| `ros2_ws.repos`                     | The walkie-vision commit whose messages this repository nests |
| `tools/import_interfaces.py`        | Clones that commit into `ros2_ws/src/walkie-vision`, which Git ignores |
| `scripts/activate.sh`               | Adds the `build-msgs` output to every `pixi run`          |
| `datasette-plugins/`                | Datasette plugins for `db-browse`                         |
| `tests/`                            | Tests for the connection, migrations, schema, node, people, sample data, interfaces, the cross-repository contract, map identity, seeds, restore and the map gate |
| `data/`                             | The database files. Not in Git.                           |
| `docs/`                             | The documentation site (MkDocs)                           |

## Import rules

`[tool.importlinter]` in `pyproject.toml` holds the package's import rules, and
`pixi run test` checks them (`tests/test_import_contracts.py`).

| Rule                                         | What it means                                              |
| -------------------------------------------- | ---------------------------------------------------------- |
| Only the node and the ROS adapters touch ROS | Only `node.py` and `ros/` import `rclpy` or a message package |
| The code that handles topics runs no SQL     | `ros/vision_input.py`, `ros/frames.py`, `ros/markers.py` and `object_memory/fusion.py` import no SQL module |
| The database loads no model                  | Nothing imports `torch`, `transformers` or another model library |
| Each layer imports only the layers below it  | Top first: `node`; `ros`, `seeds`, `demo`; `queries`, `object_memory`; `events`; `people`, `objects`, `scene`; `vector_tables`, `maps`; `store`; `errors`, `geometry`. Modules that share a layer import nothing from each other, except `people`, `objects` and `scene`, which may (`scene` imports `objects`) |
