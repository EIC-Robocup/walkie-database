# ADR-0030: Retire the local pair gate, and pin the contract in this repository's tests

<!-- --8<-- [start:body] -->
**Status:** Accepted · **Date:** 2026-11-18 · Since `set_object_state` is served, the write test cited below, now in `tests/test_ros_frames.py` ([ADR-0031](/architecture/decisions/0031-package-layout.md)), covers only the other four writes

**Context**

[ADR-0024](/architecture/decisions/0024-local-pair-gate.md) added a local pair gate,
`tools/pair_check.py` with its peers in `tools/contract_peer.py`.
`walkie_database_msgs` nests `walkie_vision_msgs`, a type that differs between the
two sides shows only when the peers meet, and remote CI could not check a pair
before both commits were pushed. The gate built each side in its own Pixi
environment, compared every installed type hash, and ran fake peers of both
repositories on the wire.

It now costs more than it checks:

- **Its peers import both repositories' internals.** `contract_peer.py` imports
  walkie-vision's `fake_publisher`, `convert`, `requests`, `fakes`, `node`,
  `pipeline` and `providers` modules, and this repository's `db`, `ingress`, `node`,
  `object_context`, `objects` and `people`. Each walkie-vision pin bump past a moved or renamed
  module needs `contract_peer.py` edits before the gate runs at all, and this
  repository's own package layout change moves the modules it imports.
- **CI never ran it.** It needs both worktrees and both environments on one
  computer. It passed once, on 2026-11-05, and its report was kept outside Git.
- **The types are pinned anyway.** `tests/test_interfaces.py` pins every type hash
  in `LEGACY_HASHES`, `NEW_HASHES` and `VISION_HASHES`, and checks that the imported
  clone is at the pin. A nested vision type that changes changes those hashes. CI
  runs these tests on pushes to main and on pull requests, once the pinned
  walkie-vision commit is on GitHub. Until then they run only locally.

**Decision**

Delete the gate: `tools/pair_check.py`, `tools/contract_peer.py`,
`tests/test_pair_check.py`, `tests/fixtures/pair/` and setup step 14. Add
`tests/test_cross_repo_contract.py`, which adds to `tests/test_interfaces.py`'s pins
and replaces none of them. It reads walkie-vision's source in the pinned clone with
`ast` and never imports it. When the clone is missing, its tests fail with the
instruction to run `pixi run import-interfaces` and `pixi run build-msgs`. They never
skip. The walkie-ros side agreed to lose the joint wire run.

Each of the gate's checks, and what checks it now (`contract` is
`tests/test_cross_repo_contract.py`):

| The gate's check | What checks it now |
| ---------------- | ------------------ |
| `sources`: both worktrees clean at the given commits | Nothing. It named the commits of a joint run |
| `pin`: the pin is the vision commit, and the clone is at it with no changes | `test_interfaces.py::test_the_imported_clone_is_at_the_pin`, `test_import_interfaces.py::test_this_repository_pins_a_full_commit_and_ignores_the_clone`, `contract::test_the_imported_walkie_vision_clone_has_no_local_changes` |
| `locks`: each `pixi.lock`'s hash, for the report | Nothing. It never passed or failed |
| `build`: both message builds, and a client overlay built in vision's environment | `pixi run build-msgs` before the tests. The overlay is lost |
| `probe.database`: this side imports its own builds and source, and no model library | `test_interfaces.py::test_both_message_packages_import_from_this_worktrees_build`, `test_interfaces.py::test_vision_messages_are_built_from_the_imported_clone`, `contract::test_walkie_database_is_imported_from_this_worktree`, `contract::test_a_started_node_loads_no_model_library` |
| `probe.vision`, `control.import`: vision's side imports its own builds | Lost. They need walkie-vision's environment |
| `hashes`: every installed hash agrees, nested types included | `test_interfaces.py`'s hash pins, `contract::test_every_vision_interface_in_the_pinned_clone_is_installed`, `contract::test_nested_vision_types_hash_as_the_pinned_walkie_vision_describes_them`. The comparison with walkie-vision's own build is lost |
| `control.hash`: the gate's comparison catches an altered hash | Not needed. The pins are plain equality |
| `seed`: the fixtures seed and restore a store | `test_seed_store.py::test_a_seed_holds_the_map_its_rooms_anchors_and_catalogue`, `test_restore.py::test_a_restored_store_has_the_seeds_rows_and_a_fresh_store_id` |
| `observe.nonempty`, `observe.empty`: the fake publisher's arrays pass and are counted | `test_ingress.py::test_a_full_observation_passes`, `test_ingress.py::test_a_successful_empty_frame_passes`, `test_localize.py::test_arrays_on_the_topic_are_counted_and_create_no_rows`, `test_localize.py::test_the_subscription_uses_the_observation_profile`, `contract::test_colour_shares_match_the_colour_names_of_the_pinned_walkie_vision`. Arrays from walkie-vision's own publisher are lost |
| `observe.vector`: a fake model's vectors arrive bit for bit and are refused | `test_ingress.py::test_a_fake_model_is_refused_because_the_store_has_no_table_for_it`. The bit-for-bit transport is lost |
| `observe.malformed`: a cut cloud is refused, not read as empty | `test_ingress.py::test_a_cloud_whose_data_does_not_fit_its_width_is_refused`, `test_localize.py::test_arrays_on_the_topic_are_counted_and_create_no_rows` |
| `localize`: `LocalizeObjects` with a moving camera | `test_localize.py::test_each_array_uses_the_camera_pose_at_its_own_stamp`, `test_a_stamp_past_the_newest_transform_does_not_use_the_newest`, `test_results_keep_the_index_of_each_detection`, `test_with_no_transform_every_entry_says_so`, `test_an_empty_array_succeeds_with_no_results_and_no_transform`, `test_stale_and_future_arrays_are_refused`, `test_another_map_is_refused`, `test_a_fake_model_fails_the_whole_request`. A client built in walkie-vision's environment is lost |
| `database-services`: vision's side calls the database's reads, events and writes | `test_object_services.py::test_the_store_status_in_memory_mode`, `test_list_rooms_sorts_by_name_and_sends_the_outlines`, `test_get_room_contents_lists_one_room`, `test_search_answers_over_the_wire_with_full_summaries`, `test_an_unseen_catalogue_item_is_a_prior_and_not_a_match`, `test_a_vector_of_an_unknown_model_is_unsupported`, `test_get_object_returns_an_anchors_surfaces`, `test_an_event_retry_over_the_wire_answers_the_same_line`, `test_find_events_over_the_wire`, `test_events.py::test_a_request_id_used_again_with_other_fields_is_a_conflict`, `test_localize.py::test_writes_of_the_object_memory_answer_not_ready_and_keep_nothing`, `contract::test_the_node_is_named_walkie_database` |
| `vision-services`: this side calls vision's services with fake providers | Lost here. walkie-vision's own tests check its services |
| `store-rows`: the wire run made no object row and stamped only the seeded anchors, and the node that ran loaded no model library, imported its own builds and stopped on SIGINT | `test_localize.py::test_arrays_on_the_topic_are_counted_and_create_no_rows`, `test_map_gate.py::test_the_refresh_stamps_anchors_once`, `test_map_gate.py::test_the_refresh_leaves_the_revision_alone`, `contract::test_a_started_node_loads_no_model_library` (a memory-mode node started and stopped in its own process), `test_node_shutdown.py::test_ctrl_c_exits_0_when_the_signal_handler_shut_rclpy_down_first`, `test_node_shutdown.py::test_a_second_ctrl_c_does_not_cut_the_final_save_short`. Where a running node imported its builds from is checked only in the test process, by the `probe.database` tests |
| `processes`, `teardown`: every process the gate started stopped | Nothing. They checked the gate's own processes |

`contract::test_the_start_log_line_that_chula_sim_waits_for_is_still_logged` is new.
walkie-agent-ros's `scripts/chula-sim.sh` waits for that line, and the gate never
checked it. The test finds a logger call at info or above that logs it in the
package's source, and the line in the log of a memory-mode node that started.

**Consequences**

- The joint wire run is lost. Nothing runs walkie-vision's code against this node
  before a push: its fake publisher's arrays and QoS on the wire, a client of this
  node's services built in its environment, and its services called from this side.
- This commit removes 62 tests and 3096 lines, 3051 of them in the nine deleted
  files. It adds 8 tests.
- `tools/import_interfaces.py`, its test and the `import-interfaces` task stay.
  vcstool replaces them only after walkie-vision's branch is on GitHub, a vcstool
  import from it builds, and `tests/test_interfaces.py` passes on it.
- A type change still needs a commit on each side and a re-pin. The pins then fail
  until they are updated on purpose.

**See also:** [ADR-0024](/architecture/decisions/0024-local-pair-gate.md),
[Checking the pair](/architecture/database.md#checking-the-pair)
<!-- --8<-- [end:body] -->
