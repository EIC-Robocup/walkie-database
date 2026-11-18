# ADR-0031: Lay out the package by concept, and check its import rules

<!-- --8<-- [start:body] -->
**Status:** Accepted · **Date:** 2026-11-18

**Context**

`src/walkie_database` was flat: 23 modules in one folder, six of them starting with
`object` (`object_context`, `object_intake`, `object_markers`, `object_memory`,
`object_memory_store` and `objects`). A newcomer could not tell from the names which
module held the store's plumbing, the schema, the object memory, the seed tools or the
ROS code.

- **`people.py` hosted more than people.** It held the base refusal, `Refused`, and
  the vector-table registry, `vector_tables` and `unit_vector`. Ten of the other 22
  modules imported it, eight of them only for those names, so the seed tools and the
  object code depended on the people module.
- **`object_context.py` was a grab-bag.** It held rooms, surfaces, the catalogue,
  relations, state changes, the task's event log and the write ledger. Its name is
  frozen in migration `0006_object_context.sql`, because a shipped migration never
  changes ([ADR-0009](/architecture/decisions/0009-sql-migrations-user-version.md)).
- **The ROS adapters sat beside the SQL modules.** `ingress.py`, `localize.py`,
  `object_markers.py` and `results.py` shared a folder with `people.py`, `objects.py`
  and `queries.py`. Only their docstrings said which side of the line a module was on,
  and nothing checked it.

**Decision**

Group the package by concept, one step at a time. Each step is a pure move, split or
rename with its references updated, and changes no behaviour. The layout:

```text
src/walkie_map_id.py                  the canonical map digest, standard library only (unchanged)
src/walkie_database/
  node.py                             the ROS 2 node; stays at the top for python -m walkie_database.node
  errors.py                           the refusals a caller may show: Refused, WriteConflict, Rejected
  geometry.py                         rotations by a quaternion, and FramePose
  vector_tables.py                    finds each model's vec0 table, and scales a vector to length 1
  maps.py                             reads a map folder, and the map gate (was map_config.py)
  people.py                           sessions and people
  objects.py                          object ids, rows, tombstones and vectors
  scene.py                            rooms, surfaces, the catalogue and relations (was object_context.py)
  events.py                           the task's event log
  queries.py                          ObjectRepository, the object reads
  demo.py                             the made-up sample house that db-seed writes (was seed.py)
  store/                              the store's plumbing
    connection.py                     opens the file, and runs transactions (was db.py)
    migrate.py                        applies the migrations
    migrations/                       the schema, as numbered SQL files
    lock.py                           the store's lock and atomic replacement (was store_lock.py)
    ledger.py                         the outcome of each retried write (from object_context.py)
  seeds/                              what a store starts with
    build.py                          builds a seed from reviewed files (was seed_store.py)
    sim.py                            adapts a sim world's files into a seed (was seed_sim.py)
    mujoco_furniture.py               measures a sim world's furniture (was scene_furniture.py)
    restore.py                        resets a stopped store to a seed
  ros/                                the ROS adapters
    messages.py                       records to service messages (was results.py, plus node.py's helpers)
    vision_input.py                   checks detections and moves them into the map (was ingress.py and object_intake.py)
    frames.py                         the TF thread and localize_objects (was localize.py)
    markers.py                        the memory's markers and point cloud (was object_markers.py)
  object_memory/                      detections to remembered objects
    fusion.py                         merges detections into tracks in RAM, no ROS, no SQL (was object_memory.py)
    persistence.py                    saves and loads the tracks, and their relations (was object_memory_store.py)
tools/replay_memory.py                replays a recorded drive through the object memory (same path)
tools/import_interfaces.py            clones the pinned walkie-vision commit (unchanged)
```

A subpackage's `__init__.py` holds only a docstring. No old path re-exports a moved
name: callers moved, then the old name went.

Four import contracts in `[tool.importlinter]` of `pyproject.toml` check the layout,
and `tests/test_import_contracts.py` runs them with the suite:

| Contract | What it forbids |
| -------- | --------------- |
| `ros-stays-in-the-adapters`, "Only the node and the ROS adapters touch ROS" | Every module but `node`, `ros.messages`, `ros.vision_input`, `ros.frames` and `ros.markers` importing `rclpy`, TF or a message package. The test fails when a module, at any depth, is missing from its list |
| `topic-side-runs-no-sql`, "The code that handles topics runs no SQL" | `ros.vision_input`, `ros.frames`, `ros.markers` and `object_memory.fusion` importing `sqlite3`, `sqlite_vec` or one of the 16 modules it lists that run SQL |
| `no-models`, "The database loads no model" | The package importing `torch`, `torchvision`, `transformers`, `open_clip` or `ultralytics` |
| `layers-point-down`, "Each layer imports only the layers below it" | Top first: `node`; `ros`, `seeds`, `demo`; `queries`, `object_memory`; `events`; `people`, `objects`, `scene`; `vector_tables`, `maps`; `store`; `errors`, `geometry`. Modules that share a layer import nothing from each other, except `people`, `objects` and `scene`. The test fails when a module or subpackage at the package top is not in exactly one layer |

These strings stay exactly as they were, because other repositories, stored files or
people depend on them: the node name `walkie_database`, every log line (above all
"The object memory starts with", which walkie-agent-ros's `scripts/chula-sim.sh` waits
for), every SQL text, every migration file and its name, every message, service and
topic name, every refusal text and every pixi task name.

A test file named after a module that no longer exists is renamed after the module's
new home, with the subpackage as prefix: `test_seed_store.py` became
`test_seeds_build.py`, and `test_ingress.py` became `test_ros_vision_input.py`. Other
test files keep their names. No two test files share a basename.

walkie-agent-ros records the decisions behind this layout in its
docs/architecture/mahoraga-demo-decisions.md. The repository owner decided RL-2 (retire
the pair gate, then swap in vcstool) and RL-4 (do the work on `refactor/package-layout`,
cut from 41dae92). The owner delegated RL-6 (`node.py` at the top, the ROS adapters in
`ros/`, the store in `store/`, the object memory last), RL-9 (import-linter checks the
import rules inside pytest) and RL-11 (the pair gate retires in its own commit and
ADR-0030, and the layout gets this ADR). RL-11 is on walkie-agent-ros's
`refactor/agent-layout` branch until that branch lands.

We considered, and rejected:

- **Delete and swap only.** Retire the local pair gate, swap
  `tools/import_interfaces.py` for vcstool, and move no module. Its first half landed
  as [ADR-0030](/architecture/decisions/0030-retire-the-local-pair-gate.md). On its own
  it left the flat folder as it was.
- **Core-and-adapter rings.** A `store/` core with every SQL module and an adapter
  ring around it. `store/` would have become a bucket of 13 modules, as hard to read
  as the flat folder.

**Consequences**

- `scene.py` no longer matches the migration that made its tables,
  `0006_object_context.sql`. Its docstring says why.
- `node.py` stays long, at about 1,060 lines: its handlers, parameters and timers.
  Moving it would change every command that starts the node.
- The replay of a recorded drive, `tools/replay_memory.py` on `chula-drive-01` with
  its seed, gave byte-identical output across every move.
- vcstool replaces `tools/import_interfaces.py` only after walkie-vision's branch is
  on GitHub. Until then the tool, its test and the `import-interfaces` task stay.
- Live files in other repositories name only `walkie_database.node` and pixi task
  names, with two exceptions in walkie-agent-ros: `docs/architecture/harvest.md`
  cites `walkie_database.seed_sim`, and a comment in
  `config/locations.chula_pat14_6.toml` names `seed_sim`. Both mean
  `walkie_database.seeds.sim` now. The files belong to walkie-agent-ros, so the
  fixes land there. Its plans under `plans/` are records and keep the old names.
- walkie-agent-ros's `scripts/chula-sim.sh` finds the object memory by its start log
  line since its commit `f5d2841`. Before that commit it tested for
  `walkie_database/object_memory.py`, which no longer exists. So this layout must not
  reach a walkie-database checkout the simulator uses before `f5d2841` reaches the
  walkie-agent-ros checkout.
- A new module must be added to `ros-stays-in-the-adapters`, or, if it is a ROS
  adapter, to `ROS_ADAPTERS` in `tests/test_import_contracts.py`. At the package top
  it must also go in one layer of `layers-point-down`. Otherwise the suite fails.

**See also:** [Where do I...](/architecture/database.md#where-do-i), the
"Repository layout" table in `README.md`,
[ADR-0030](/architecture/decisions/0030-retire-the-local-pair-gate.md)
<!-- --8<-- [end:body] -->
