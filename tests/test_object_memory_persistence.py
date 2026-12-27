"""Saving the object memory to the store, and loading it back."""

import json
import sqlite3
from dataclasses import replace

import numpy as np
import pytest
from test_object_memory_fusion import HERE, MODEL, SETTLED, blob, embedding_near, seen, unit, unseen, watch

from walkie_database.errors import Refused, Rejected, WriteConflict
from walkie_database.object_memory import persistence
from walkie_database.object_memory.fusion import (
    ANCHOR,
    HELD,
    MISSING,
    MOVABLE,
    PRESENT,
    Maintenance,
    MergeConfig,
    ObjectMemory,
)
from walkie_database.object_memory.persistence import (
    StateRequest,
    StateResult,
    apply_set_object_state,
    load_tracks,
    save,
    surface_key,
)
from walkie_database.objects import search_object_vectors
from walkie_database.queries import ObjectRepository
from walkie_database.scene import relations, set_room_shape
from walkie_database.store.connection import connect, transaction
from walkie_database.store.migrate import migrate

MAP = "m1"
CONFIG = MergeConfig(confirm_views=2)


@pytest.fixture
def store(tmp_path):
    conn = connect(tmp_path / "walkie.db")
    migrate(conn)
    with transaction(conn):
        conn.execute("INSERT INTO map (id, created_at) VALUES (?, 0)", (MAP,))
        conn.execute("INSERT INTO room (id, map_id, name, key) VALUES (1, ?, 'kitchen', 'kitchen')", (MAP,))
        set_room_shape(conn, 1, [[0, -2], [4, -2], [4, 2], [0, 2]])
    yield conn
    conn.close()


@pytest.fixture
def cup_vector():
    return unit(np.random.default_rng(42).normal(size=512))


def table_points(seed=0):
    top = blob((2.0, 0.0, 0.74), (1.2, 0.8, 0.02), count=1500, seed=seed)
    legs = np.vstack([blob((2.0 + dx, dy, 0.37), (0.04, 0.04, 0.7), count=80, seed=seed + i)
                      for i, (dx, dy) in enumerate(((-0.55, -0.35), (0.55, -0.35), (-0.55, 0.35), (0.55, 0.35)))])
    return np.vstack((top, legs))


def run(memory, store, stamps, detections_at):
    """Add one array per stamp, then one round of upkeep and a save, as the node's timer does."""
    from walkie_database.object_memory.fusion import Maintenance

    for stamp in stamps:
        memory.add(detections_at(stamp))
    maintenance = Maintenance()
    maintenance.merged.extend(memory.maintain(now=stamps[-1]).merged)
    return save(store, memory, maintenance, map_id=MAP)


def test_a_confirmed_object_is_stored_with_its_box_cloud_vector_labels_and_sightings(store, cup_vector):
    memory = ObjectMemory(CONFIG)
    saved = run(memory, store, [1.0, 2.0], lambda t: [
        seen(blob((1.0, 0.5, 0.8), (0.08, 0.08, 0.1), seed=int(t)), stamp=t,
             embedding=embedding_near(cup_vector, int(t)))
    ])
    [object_id] = saved.inserted
    row = store.execute("SELECT * FROM object WHERE id = ?", (object_id,)).fetchone()
    assert (row["label"], row["state"], row["layer"], row["source"]) == ("cup", "present", MOVABLE, "perception")
    assert (row["n_detections"], row["viewpoints"], row["last_verified"]) == (2, 2, 2.0)
    assert row["room_id"] == 1
    assert (row["center_x"], row["center_y"]) == pytest.approx((1.0, 0.5), abs=0.02)
    assert store.execute("SELECT count(*) FROM object_box WHERE id = ?", (object_id,)).fetchone()[0] == 1
    cloud = store.execute("SELECT n_points, length(points) FROM object_cloud WHERE object_id = ?",
                          (object_id,)).fetchone()
    assert cloud[0] > 0 and cloud[1] == cloud[0] * 12
    assert store.execute("SELECT count(*) FROM object_observation WHERE object_id = ?",
                         (object_id,)).fetchone()[0] == 2
    assert dict(store.execute("SELECT label, count FROM object_label WHERE object_id = ?", (object_id,))) == {"cup": 2}
    [match] = search_object_vectors(store, "clip_vit_b16", cup_vector, map_id=MAP, states=("present",))
    assert match.object_id == object_id and match.distance < 0.1


def test_an_unconfirmed_track_is_not_stored(store):
    memory = ObjectMemory(CONFIG)
    saved = run(memory, store, [1.0], lambda t: [seen(blob((1.0, 0.5, 0.8), (0.08, 0.08, 0.1)), stamp=t)])
    assert saved.inserted == []
    assert store.execute("SELECT count(*) FROM object").fetchone()[0] == 0


def test_a_later_view_updates_the_same_row(store):
    memory = ObjectMemory(CONFIG)
    [object_id] = run(memory, store, [1.0, 2.0], lambda t: [
        seen(blob((1.0, 0.5, 0.8), (0.08, 0.08, 0.1), seed=int(t)), stamp=t)]).inserted
    revision = store.execute("SELECT revision FROM object WHERE id = ?", (object_id,)).fetchone()[0]
    saved = run(memory, store, [3.0], lambda t: [seen(blob((1.0, 0.5, 0.8), (0.08, 0.08, 0.1), seed=3), stamp=t)])
    assert saved.inserted == [] and saved.updated == [object_id]
    row = store.execute("SELECT n_detections, last_seen, revision FROM object WHERE id = ?", (object_id,)).fetchone()
    assert (row[0], row[1]) == (3, 3.0) and row[2] > revision


def test_nothing_changed_writes_nothing(store):
    memory = ObjectMemory(CONFIG)
    run(memory, store, [1.0, 2.0], lambda t: [seen(blob((1.0, 0.5, 0.8), (0.08, 0.08, 0.1), seed=int(t)), stamp=t)])
    changes = store.total_changes
    from walkie_database.object_memory.fusion import Maintenance

    assert save(store, memory, Maintenance(), map_id=MAP).updated == []
    assert store.total_changes == changes


def test_a_merge_of_two_stored_objects_leaves_a_tombstone(store):
    memory = ObjectMemory(CONFIG)
    points = blob((1.0, 0.5, 0.8), (0.08, 0.08, 0.1))
    run(memory, store, [1.0, 2.0], lambda t: [seen(points, stamp=t)])
    run(memory, store, [3.0, 4.0], lambda t: [seen(points + [0.5, 0.0, 0.0], stamp=t)])
    first, second = sorted(memory.tracks, key=lambda t: t.object_id)
    # The second cup was a misplaced view of the first: move it back, as a better pose would.
    second.set_points(first.points + 0.003)
    second.n_detections = 1
    saved = run(memory, store, [5.0], lambda t: [])
    assert saved.merged == [(second.object_id, first.object_id)]
    row = store.execute("SELECT state, merged_into FROM object WHERE id = ?", (second.object_id,)).fetchone()
    assert (row["state"], row["merged_into"]) == ("merged", first.object_id)


def test_an_anchor_gets_a_top_surface_and_a_cup_on_it_a_relation(store, cup_vector):
    memory = ObjectMemory(CONFIG)
    saved = run(memory, store, [1.0, 2.0], lambda t: [
        seen(table_points(int(t)), label="table", stamp=t),
        seen(blob((2.1, 0.1, 0.80), (0.07, 0.07, 0.1), seed=int(t)), label="cup", stamp=t,
             embedding=embedding_near(cup_vector, int(t))),
    ])
    tracks = {t.label: t for t in memory.tracks}
    table, cup = tracks["table"], tracks["cup"]
    assert table.layer == ANCHOR
    surface = store.execute("SELECT * FROM surface WHERE key = ?", (surface_key(table.object_id),)).fetchone()
    assert surface["z"] == pytest.approx(0.75, abs=0.02)
    assert len(json.loads(surface["outline"])) == 4
    [row] = relations(store, src_id=cup.object_id)
    assert (row["dst_id"], row["predicate"], row["surface_id"]) == (table.object_id, "on", surface["id"])
    assert saved.relations == {cup.object_id: (table.object_id, surface["id"])}
    record = ObjectRepository(store, map_id=MAP).get_object(cup.object_id, include_cloud=False, now=3.0).record
    assert (record.place, record.place_anchor_id) == (surface_key(table.object_id), table.object_id)


def test_a_table_seen_with_a_bottle_on_it_keeps_its_surface_under_the_bottle(store):
    """The table's mask takes in the bottle, so its box top is the bottle's top."""
    memory = ObjectMemory(CONFIG)

    def bottle(stamp):
        return blob((2.3, -0.1, 0.86), (0.07, 0.07, 0.22), count=400, seed=int(stamp) + 10)

    saved = run(memory, store, [1.0, 2.0], lambda t: [
        seen(np.vstack((table_points(int(t)), bottle(t))), label="table", stamp=t),
        seen(bottle(t), label="bottle", stamp=t),
    ])
    tracks = {t.label: t for t in memory.tracks}
    table, bottle_track = tracks["table"], tracks["bottle"]
    assert table.box.top > 0.85
    surface = store.execute("SELECT * FROM surface WHERE key = ?", (surface_key(table.object_id),)).fetchone()
    assert surface["z"] == pytest.approx(0.75, abs=0.02)
    assert saved.relations == {bottle_track.object_id: (table.object_id, surface["id"])}


def upper_part(stamp):
    """The top 5 cm of a 22 cm bottle on the table, as the camera sees it over an arm."""
    return seen(blob((2.3, -0.1, 0.945), (0.07, 0.07, 0.05), seed=int(stamp)), label="bottle", stamp=stamp)


def test_a_bottle_whose_lower_part_becomes_hidden_stays_on_the_table(store):
    memory = ObjectMemory(CONFIG)
    first = run(memory, store, [1.0, 2.0, 3.0], lambda t: [
        seen(table_points(int(t)), label="table", stamp=t),
        seen(blob((2.3, -0.1, 0.86), (0.07, 0.07, 0.22), count=400, seed=int(t)), label="bottle", stamp=t),
    ])
    bottle = next(t for t in memory.tracks if t.label == "bottle")
    table_id, surface_id = first.relations[bottle.object_id]

    for stamps in ([4.0, 5.0, 6.0], [7.0, 8.0, 9.0]):
        saved = run(memory, store, stamps, lambda t: [upper_part(t)])
        assert bottle.box.bottom > 0.75 + persistence.ON_ABOVE_M
        assert saved.relations == {bottle.object_id: (table_id, surface_id)}
    [row] = relations(store, src_id=bottle.object_id)
    assert (row["dst_id"], row["surface_id"]) == (table_id, surface_id)


def test_a_bottle_never_seen_down_to_the_table_gets_no_relation(store):
    memory = ObjectMemory(CONFIG)
    saved = run(memory, store, [1.0, 2.0, 3.0], lambda t: [
        seen(table_points(int(t)), label="table", stamp=t), upper_part(t)])
    assert {t.label for t in memory.confirmed()} == {"table", "bottle"}
    assert saved.relations == {}


@pytest.mark.parametrize("move", [(0.0, 0.0, 0.5), (0.0, 0.0, 0.3), (0.8, 0.0, 0.15)],
                         ids=["high", "just past a hidden foot", "beside the table"])
def test_a_cup_taken_off_the_table_loses_its_relation(store, move):
    memory = ObjectMemory(CONFIG)
    run(memory, store, [1.0, 2.0], lambda t: [
        seen(table_points(int(t)), label="table", stamp=t),
        seen(blob((2.1, 0.1, 0.80), (0.07, 0.07, 0.1), seed=int(t)), label="cup", stamp=t),
    ])
    cup = next(t for t in memory.tracks if t.label == "cup")
    move = np.array(move)
    cup.set_points(cup.points + move)
    cup.recent = [replace(view, center=view.center + move, points=view.points + move) for view in cup.recent]
    cup.needs_cleanup = cup.dirty = True
    saved = run(memory, store, [3.0], lambda t: [])
    assert saved.relations == {}
    assert relations(store, src_id=cup.object_id) == []


def test_a_restart_loads_the_stored_objects_and_merges_into_them(store, cup_vector):
    memory = ObjectMemory(CONFIG)
    [object_id] = run(memory, store, [1.0, 2.0], lambda t: [
        seen(blob((1.0, 0.5, 0.8), (0.08, 0.08, 0.1), seed=int(t)), stamp=t,
             embedding=embedding_near(cup_vector, int(t)))]).inserted
    restarted = ObjectMemory(CONFIG, load_tracks(store, MAP, CONFIG))
    [track] = restarted.tracks
    assert (track.object_id, track.label, track.n_views, track.fixed) == (object_id, "cup", 2, False)
    assert float(np.dot(track.embedding, cup_vector)) > 0.9
    saved = run(restarted, store, [3.0], lambda t: [
        seen(blob((1.0, 0.5, 0.8), (0.08, 0.08, 0.1), seed=3), stamp=t, embedding=embedding_near(cup_vector, 3))])
    assert saved.inserted == [] and saved.updated == [object_id]


def test_a_restart_keeps_the_weight_of_the_embeddings_and_the_measured_surface(store, cup_vector):
    """A restarted node merges as an uninterrupted one: same embedding sum, same tabletop."""
    memory = ObjectMemory(CONFIG)

    def bottle(stamp):
        return blob((2.3, -0.1, 0.86), (0.07, 0.07, 0.22), count=400, seed=int(stamp) + 10)

    run(memory, store, [1.0, 2.0], lambda t: [
        seen(np.vstack((table_points(int(t)), bottle(t))), label="table", stamp=t),
        seen(blob((1.0, 0.5, 0.8), (0.08, 0.08, 0.1), seed=int(t)), stamp=t, score=0.4,
             embedding=embedding_near(cup_vector, int(t))),
    ])
    tracks = {t.label: t for t in memory.tracks}
    loaded = {t.object_id: t for t in load_tracks(store, MAP, CONFIG)}
    table, cup = loaded[tracks["table"].object_id], loaded[tracks["cup"].object_id]
    assert table.box.top > 0.85
    assert table.surface_z == pytest.approx(tracks["table"].surface_z)
    assert table.surface_z == pytest.approx(0.75, abs=0.02)
    assert cup.surface_z is None
    assert cup.embedding_sum == pytest.approx(tracks["cup"].embedding_sum, abs=1e-5)


def test_a_vector_stored_without_its_weight_loads_as_one_detection(store, cup_vector):
    memory = ObjectMemory(CONFIG)
    [object_id] = run(memory, store, [1.0, 2.0], lambda t: [
        seen(blob((1.0, 0.5, 0.8), (0.08, 0.08, 0.1), seed=int(t)), stamp=t,
             embedding=embedding_near(cup_vector, int(t)))]).inserted
    with transaction(store):
        store.execute("UPDATE object SET fingerprint_weight = 0 WHERE id = ?", (object_id,))
    [track] = load_tracks(store, MAP, CONFIG)
    assert float(np.linalg.norm(track.embedding_sum)) == pytest.approx(1.0)


def test_a_failed_save_changes_nothing_and_the_retry_writes_everything_once(store, monkeypatch):
    from walkie_database.object_memory import persistence
    from walkie_database.object_memory.fusion import Maintenance

    memory = ObjectMemory(CONFIG)
    points = blob((1.0, 0.5, 0.8), (0.08, 0.08, 0.1))
    run(memory, store, [1.0, 2.0], lambda t: [seen(points, stamp=t)])
    run(memory, store, [3.0, 4.0], lambda t: [seen(points + [0.5, 0.0, 0.0], stamp=t)])
    first, second = sorted(memory.tracks, key=lambda t: t.object_id)
    # The second cup was a misplaced view of the first, and a third cup is new.
    second.set_points(first.points + 0.003)
    second.n_detections = 1
    for stamp in (5.0, 6.0):
        memory.add([seen(blob((3.0, 1.0, 0.8), (0.08, 0.08, 0.1), seed=int(stamp)), stamp=stamp)])
    maintenance = Maintenance()
    maintenance.merged.extend(memory.maintain(now=6.0).merged)
    new = next(t for t in memory.tracks if t.object_id is None)
    sightings = len(new.sightings)
    observations = store.execute("SELECT count(*) FROM object_observation").fetchone()[0]
    objects = store.execute("SELECT count(*) FROM object").fetchone()[0]

    def fail(*args, **kwargs):
        raise sqlite3.OperationalError("disk I/O error")

    monkeypatch.setattr(persistence, "_write_relations", fail)
    with pytest.raises(sqlite3.OperationalError):
        save(store, memory, maintenance, map_id=MAP)
    assert (new.object_id, new.dirty, len(new.sightings)) == (None, True, sightings)
    assert first.dirty
    assert maintenance.merged == [(second.object_id, first.object_id)]
    assert store.execute("SELECT state FROM object WHERE id = ?", (second.object_id,)).fetchone()[0] == "present"
    assert store.execute("SELECT count(*) FROM object").fetchone()[0] == objects
    assert store.execute("SELECT count(*) FROM object_observation").fetchone()[0] == observations

    monkeypatch.undo()
    saved = save(store, memory, maintenance, map_id=MAP)
    assert saved.inserted == [new.object_id]
    assert saved.merged == [(second.object_id, first.object_id)]
    assert store.execute("SELECT count(*) FROM object_observation WHERE object_id = ?",
                         (new.object_id,)).fetchone()[0] == sightings
    assert store.execute("SELECT count(*) FROM object_observation").fetchone()[0] == observations + sightings
    assert (maintenance.merged, new.dirty, new.sightings) == ([], False, [])


def test_a_seeded_anchor_loads_as_a_fixed_track_and_keeps_its_geometry(store):
    with transaction(store):
        store.execute(
            """INSERT INTO object (id, map_id, label, source, layer, state, p_exist,
                                   center_x, center_y, center_z, size_x, size_y, size_z,
                                   first_seen, last_seen)
               VALUES (5, ?, 'table', 'map', 'anchor', 'present', 0.95, 2.0, 0.0, 0.37, 1.2, 0.8, 0.75, 0, 0)""",
            (MAP,),
        )
    memory = ObjectMemory(CONFIG, load_tracks(store, MAP, CONFIG))
    [anchor] = memory.tracks
    assert anchor.fixed and anchor.object_id == 5
    saved = run(memory, store, [1.0], lambda t: [seen(table_points(1), label="table", stamp=t)])
    assert saved.inserted == [] and saved.updated == [5]
    row = store.execute("SELECT center_x, size_x, n_detections, last_verified FROM object WHERE id = 5").fetchone()
    # A seeded row starts with one detection, the survey.
    assert tuple(row) == (2.0, 1.2, 2, 1.0)


def stored_views(store, object_id):
    return store.execute("SELECT viewpoints FROM object WHERE id = ?", (object_id,)).fetchone()[0]


def deny_commit(action, operation, *args):
    """An authorizer that fails every COMMIT and leaves the transaction open, as SQLITE_BUSY does."""
    if action == sqlite3.SQLITE_TRANSACTION and operation == "COMMIT":
        return sqlite3.SQLITE_DENY
    return sqlite3.SQLITE_OK


OLD_MODEL = "aaa_b16"  # sorts before MODEL, so a vector left behind would load first


def add_old_model_table(store):
    sql = store.execute(f"SELECT sql FROM sqlite_master WHERE name = 'object_{MODEL}'").fetchone()[0]
    store.execute(sql.replace(f"object_{MODEL}", f"object_{OLD_MODEL}", 1))


def vector_rows(store, object_id):
    """How many vectors the object has in each model's table."""
    return {model: store.execute(f"SELECT count(*) FROM object_{model} WHERE object_id = ?",
                                 (object_id,)).fetchone()[0]
            for model in (OLD_MODEL, MODEL)}


def test_a_save_whose_commit_fails_is_rolled_back_and_the_retry_writes_once(store):
    memory = ObjectMemory(CONFIG)
    cup = blob((1.0, 0.5, 0.8), (0.08, 0.08, 0.1))
    [object_id] = run(memory, store, [1.0, 2.0], lambda t: [seen(cup, stamp=t)]).inserted
    for stamp in (3.0, 4.0):
        memory.add([seen(cup, stamp=stamp)])
    maintenance = Maintenance(merged=memory.maintain(now=4.0).merged)
    [track] = memory.tracks

    store.set_authorizer(deny_commit)
    with pytest.raises(sqlite3.DatabaseError, match="not authorized"):
        save(store, memory, maintenance, map_id=MAP)
    store.set_authorizer(None)
    assert not store.in_transaction
    assert (track.dirty, len(track.sightings), track.n_views) == (True, 2, 4)
    assert store.execute("SELECT count(*) FROM object_observation").fetchone()[0] == 2
    assert stored_views(store, object_id) == 2

    assert save(store, memory, maintenance, map_id=MAP).updated == [object_id]
    assert store.execute("SELECT count(*) FROM object_observation").fetchone()[0] == 4
    assert stored_views(store, object_id) == track.n_views == 4


def test_a_model_change_keeps_only_the_vector_of_the_new_model(store, cup_vector):
    """After a restart the object has the new model's vector and weight, not the old vector."""
    add_old_model_table(store)
    old_vector = unit(np.random.default_rng(7).normal(size=512))
    memory = ObjectMemory(CONFIG)
    cup = blob((1.0, 0.5, 0.8), (0.08, 0.08, 0.1))
    [object_id] = run(memory, store, [1.0, 2.0], lambda t: [
        replace(seen(cup, stamp=t, embedding=embedding_near(old_vector, int(t))), model=OLD_MODEL)]).inserted
    assert vector_rows(store, object_id) == {OLD_MODEL: 1, MODEL: 0}

    run(memory, store, [3.0, 4.0], lambda t: [
        seen(cup, stamp=t, score=0.4, embedding=embedding_near(cup_vector, int(t)))])
    [track] = memory.tracks
    assert track.model == MODEL
    assert vector_rows(store, object_id) == {OLD_MODEL: 0, MODEL: 1}
    [loaded] = load_tracks(store, MAP, CONFIG)
    assert loaded.model == MODEL
    assert loaded.embedding_sum == pytest.approx(track.embedding_sum, abs=1e-5)


def test_a_model_change_whose_save_fails_keeps_the_old_vector_until_the_retry(store, cup_vector):
    """Both models' tables roll back with the save, so the object never loses its vector."""
    add_old_model_table(store)
    old_vector = unit(np.random.default_rng(7).normal(size=512))
    memory = ObjectMemory(CONFIG)
    cup = blob((1.0, 0.5, 0.8), (0.08, 0.08, 0.1))
    [object_id] = run(memory, store, [1.0, 2.0], lambda t: [
        replace(seen(cup, stamp=t, embedding=embedding_near(old_vector, int(t))), model=OLD_MODEL)]).inserted
    for stamp in (3.0, 4.0):
        memory.add([seen(cup, stamp=stamp, score=0.4, embedding=embedding_near(cup_vector, int(stamp)))])
    maintenance = Maintenance(merged=memory.maintain(now=4.0).merged)

    store.set_authorizer(deny_commit)
    with pytest.raises(sqlite3.DatabaseError, match="not authorized"):
        save(store, memory, maintenance, map_id=MAP)
    store.set_authorizer(None)
    assert vector_rows(store, object_id) == {OLD_MODEL: 1, MODEL: 0}
    assert [t.model for t in load_tracks(store, MAP, CONFIG)] == [OLD_MODEL]

    save(store, memory, maintenance, map_id=MAP)
    assert vector_rows(store, object_id) == {OLD_MODEL: 0, MODEL: 1}


def test_stored_objects_that_saw_the_same_arrays_count_them_once_after_a_restart(store):
    """Two objects stored apart, seen in arrays 1 to 3 and 2 to 4, merge into 4 views, not 6."""
    memory = ObjectMemory(CONFIG)
    left = blob((1.0, 0.5, 0.8), (0.08, 0.08, 0.1))
    run(memory, store, [1.0, 2.0, 3.0, 4.0], lambda t: (
        ([seen(left, stamp=t)] if t <= 3.0 else []) + ([seen(left + [0.5, 0.0, 0.0], stamp=t)] if t >= 2.0 else [])))
    assert [stored_views(store, t.object_id) for t in memory.tracks] == [3, 3]

    restarted = ObjectMemory(CONFIG, load_tracks(store, MAP, CONFIG))
    first, second = sorted(restarted.tracks, key=lambda t: t.object_id)
    second.set_points(first.points + 0.003)  # a better localization shows one cup
    maintenance = Maintenance(merged=restarted.maintain(now=5.0).merged)
    assert restarted.tracks == [first]
    assert first.n_views == 6  # in memory the two histories are summed

    assert save(store, restarted, maintenance, map_id=MAP).merged == [(second.object_id, first.object_id)]
    assert stored_views(store, first.object_id) == first.n_views == 4
    [loaded] = load_tracks(store, MAP, CONFIG)
    assert loaded.n_views == 4


def test_three_objects_merged_over_two_rounds_count_each_array_once(store):
    """A merges B, which had merged C, so A's views include the arrays only C saw."""
    memory = ObjectMemory(CONFIG)
    cup = blob((1.0, 0.5, 0.8), (0.08, 0.08, 0.1))
    arrays = {0.0: (1.0, 2.0, 3.0, 4.0, 5.0), 0.5: (4.0, 6.0), 1.0: (6.0, 7.0)}  # x offset -> stamps
    run(memory, store, [float(t) for t in range(1, 8)], lambda t: [
        seen(cup + [dx, 0.0, 0.0], stamp=t) for dx, stamps in arrays.items() if t in stamps])
    # Ids follow the order the tracks were made in, so a is the oldest and c the newest.
    a, b, c = sorted(memory.tracks, key=lambda t: t.object_id)
    assert [stored_views(store, t.object_id) for t in (a, b, c)] == [5, 2, 2]

    c.set_points(b.points + 0.003)  # same detection count: the older b keeps its id
    assert run(memory, store, [8.0], lambda t: []).merged == [(c.object_id, b.object_id)]
    assert stored_views(store, b.object_id) == 3

    b.set_points(a.points + 0.003)  # a has more detections, so it keeps its id
    assert run(memory, store, [9.0], lambda t: []).merged == [(b.object_id, a.object_id)]
    assert memory.tracks == [a]
    assert stored_views(store, a.object_id) == a.n_views == 7
    [loaded] = load_tracks(store, MAP, CONFIG)
    assert loaded.n_views == 7


def test_a_seeded_anchor_counts_its_views_against_its_stored_sightings(store):
    with transaction(store):
        store.execute(
            """INSERT INTO object (id, map_id, label, source, layer, state, p_exist,
                                   center_x, center_y, center_z, size_x, size_y, size_z,
                                   first_seen, last_seen)
               VALUES (5, ?, 'table', 'map', 'anchor', 'present', 0.95, 2.0, 0.0, 0.37, 1.2, 0.8, 0.75, 0, 0)""",
            (MAP,),
        )
    memory = ObjectMemory(CONFIG, load_tracks(store, MAP, CONFIG))
    run(memory, store, [1.0, 2.0], lambda t: [seen(table_points(int(t)), label="table", stamp=t)])
    assert stored_views(store, 5) == memory.tracks[0].n_views == 2

    # Array 2 again, as a replay of the same recording would send it, and a new array 3.
    restarted = ObjectMemory(CONFIG, load_tracks(store, MAP, CONFIG))
    run(restarted, store, [2.0, 3.0], lambda t: [seen(table_points(int(t)), label="table", stamp=t)])
    [anchor] = restarted.tracks
    assert anchor.fixed
    assert stored_views(store, 5) == anchor.n_views == 3


def test_a_seeded_anchor_seen_again_keeps_its_official_name(store):
    with transaction(store):
        store.execute(
            """INSERT INTO object (id, map_id, label, official_name, source, layer, state, p_exist,
                                   center_x, center_y, center_z, size_x, size_y, size_z,
                                   first_seen, last_seen)
               VALUES (5, ?, 'table', 'coffee table', 'map', 'anchor', 'present', 0.95,
                       2.0, 0.0, 0.37, 1.2, 0.8, 0.75, 0, 0)""",
            (MAP,),
        )
    memory = ObjectMemory(CONFIG, load_tracks(store, MAP, CONFIG))
    run(memory, store, [1.0, 2.0], lambda t: [seen(table_points(int(t)), label="table", stamp=t)])
    row = store.execute("SELECT label, official_name, n_detections FROM object WHERE id = 5").fetchone()
    assert (row["label"], row["official_name"]) == ("table", "coffee table")
    assert row["n_detections"] > 0  # the save reached the anchor


def test_the_first_save_after_a_restart_counts_the_stored_views_again(store):
    """A count an older build stored too high is replaced by the count of the stored arrays."""
    memory = ObjectMemory(CONFIG)
    cup = blob((1.0, 0.5, 0.8), (0.08, 0.08, 0.1))
    [object_id] = run(memory, store, [1.0, 2.0], lambda t: [seen(cup, stamp=t)]).inserted
    with transaction(store):
        store.execute("UPDATE object SET viewpoints = 9 WHERE id = ?", (object_id,))
    restarted = ObjectMemory(CONFIG, load_tracks(store, MAP, CONFIG))
    run(restarted, store, [3.0], lambda t: [seen(cup, stamp=t)])
    assert stored_views(store, object_id) == restarted.tracks[0].n_views == 3


def test_a_failed_save_keeps_the_views_it_has_to_count_for_the_retry(store):
    """The retry of a failed first save after a restart still recounts, and still has the new arrays."""
    memory = ObjectMemory(CONFIG)
    cup = blob((1.0, 0.5, 0.8), (0.08, 0.08, 0.1))
    [object_id] = run(memory, store, [1.0, 2.0], lambda t: [seen(cup, stamp=t)]).inserted
    with transaction(store):
        store.execute("UPDATE object SET viewpoints = 9 WHERE id = ?", (object_id,))  # an older build's count
    restarted = ObjectMemory(CONFIG, load_tracks(store, MAP, CONFIG))
    for stamp in (3.0, 4.0):
        restarted.add([seen(cup, stamp=stamp)])
    maintenance = Maintenance(merged=restarted.maintain(now=4.0).merged)
    [track] = restarted.tracks

    store.set_authorizer(deny_commit)
    with pytest.raises(sqlite3.DatabaseError, match="not authorized"):
        save(store, restarted, maintenance, map_id=MAP)
    store.set_authorizer(None)
    assert (track.unsaved_views, track.views_counted) == ({3.0, 4.0}, False)

    save(store, restarted, maintenance, map_id=MAP)
    assert stored_views(store, object_id) == track.n_views == 4


def test_an_array_the_store_already_holds_is_not_counted_again(store):
    """A part split off in array 2 merges after the save that stored array 2 for the object."""
    memory = ObjectMemory(CONFIG)
    cup = blob((1.0, 0.5, 0.8), (0.08, 0.08, 0.1))
    stray = blob((1.6, 0.5, 0.8), (0.08, 0.08, 0.1), seed=5)  # too far to join the cup
    run(memory, store, [1.0, 2.0], lambda t: [seen(cup, stamp=t)] + ([seen(stray, stamp=t)] if t == 2.0 else []))
    stored = next(t for t in memory.tracks if t.object_id is not None)
    part = next(t for t in memory.tracks if t.object_id is None)
    assert (stored.n_views, stored.unsaved_views, part.unsaved_views) == (2, set(), {2.0})

    part.set_points(stored.points + 0.003)
    maintenance = Maintenance(merged=memory.maintain(now=3.0).merged)
    assert memory.tracks == [stored]
    assert stored.n_views == 3  # memory no longer holds array 2 for the stored cup

    save(store, memory, maintenance, map_id=MAP)
    assert stored_views(store, stored.object_id) == stored.n_views == 2


def test_memory_holds_only_the_views_the_store_lacks(store):
    memory = ObjectMemory(CONFIG)
    cup = blob((1.0, 0.5, 0.8), (0.08, 0.08, 0.1))
    for first in range(1, 50, 5):
        run(memory, store, [float(s) for s in range(first, first + 5)], lambda t: [seen(cup, stamp=t)])
        [track] = memory.tracks
        assert track.unsaved_views == set()
    assert stored_views(store, track.object_id) == track.n_views == 50
    [loaded] = load_tracks(store, MAP, CONFIG)
    assert loaded.n_views == 50


# A movable object that moved, after a restart -------------------------------------
#
# The store keeps a track's cloud and box but not its recent views, so a restarted
# memory knows no spot until the object is seen again.


def upkeep_and_save(memory, store, now):
    maintenance = memory.maintain(now=now)
    save(store, memory, maintenance, map_id=MAP)
    return maintenance


def test_after_a_restart_a_moved_object_never_absorbs_one_that_its_old_and_new_places_enclose(store):
    memory = ObjectMemory()
    stamp = watch(memory, [HERE] * 10)
    stamp = watch(memory, [(2.05, -1.40, 0.9)] * 10, start=stamp)
    upkeep_and_save(memory, store, stamp)
    merged = []
    for x, y in ((1.80, -1.45), (1.80, -1.60), (1.95, -1.60), (2.10, -1.60)):
        stamp = watch(memory, [(x, y, 0.9)] * 3, start=stamp)
        merged += upkeep_and_save(memory, store, stamp).merged
    assert merged == []
    restarted = ObjectMemory(tracks=load_tracks(store, MAP, MergeConfig()))
    assert len(restarted.tracks) == 2
    result = restarted.maintain(now=stamp + 1)  # no detection at all
    assert result.merged == []
    assert len(restarted.tracks) == 2
    for track in restarted.tracks:
        assert max(track.box.size[:2]) < 0.1


def test_after_a_restart_a_bottle_put_between_two_places_of_a_moved_one_is_another_object(store):
    """Each move seen from a new viewpoint, so no move is seen and the stored cloud keeps two places.

    The first place is seen with the bottle's centre jittering 2 cm, so its cluster
    outnumbers each later place's, and the denoising keeps it beside the newest spot.
    The bottle set down between them lies 0.225 m from both, inside the box around
    them: only a match by points keeps it out.
    """
    memory = ObjectMemory()
    stamp = watch(memory, [(1.8 + 0.01 * (i % 5 - 2), -1.3, 0.9) for i in range(10)])
    upkeep_and_save(memory, store, stamp)
    for i, y in enumerate((-1.45, -1.60, -1.75)):
        stamp = watch(memory, [(1.8, y, 0.9)] * SETTLED, camera=(0.6 + 0.2 * i, -0.1, 1.2), start=stamp)
        upkeep_and_save(memory, store, stamp)
    restarted = ObjectMemory(tracks=load_tracks(store, MAP, MergeConfig()))
    [moved] = restarted.tracks
    y = moved.points[:, 1]
    assert y.max() > -1.3 and y.min() < -1.75 and not np.any((y > -1.65) & (y < -1.40))  # two places, apart
    stamp = watch(restarted, [(1.8, -1.525, 0.9)] * 3, start=stamp)
    restarted.maintain(now=stamp)
    assert len(restarted.tracks) == 2
    assert moved.box.center[:2] == pytest.approx((1.8, -1.75), abs=0.015)


def test_after_a_restart_a_bottle_put_where_a_moved_one_stood_is_another_object(store):
    memory = ObjectMemory()
    stamp = watch(memory, [HERE] * 10)
    upkeep_and_save(memory, store, stamp)
    for y in (-1.45, -1.60, -1.75):
        stamp = watch(memory, [(1.8, y, 0.9)] * SETTLED, start=stamp)
        upkeep_and_save(memory, store, stamp)
    restarted = ObjectMemory(tracks=load_tracks(store, MAP, MergeConfig()))
    [moved] = restarted.tracks
    stamp = watch(restarted, [HERE] * 3, start=stamp)
    restarted.maintain(now=stamp)
    assert len(restarted.tracks) == 2
    assert moved.box.center[:2] == pytest.approx((1.8, -1.75), abs=0.015)


@pytest.mark.xfail(strict=True, reason="the recent views and the waiting move are in memory only, so after a restart "
                                       "during settle_s no viewpoint has seen the move, and the cloud keeps the place "
                                       "left")
def test_a_restart_while_a_move_waits_for_settle_s_still_forgets_the_place_left(store):
    memory = ObjectMemory()
    stamp = watch(memory, [HERE] * 10)
    upkeep_and_save(memory, store, stamp)
    stamp = watch(memory, [(1.8, -1.42, 0.9)] * 3, start=stamp)  # one camera saw it move
    upkeep_and_save(memory, store, stamp)
    restarted = ObjectMemory(tracks=load_tracks(store, MAP, MergeConfig()))
    [moved] = restarted.tracks
    assert moved.points[:, 1].max() > -1.3  # the store holds both places
    stamp = watch(restarted, [(1.8, -1.42, 0.9)] * 2 * SETTLED, start=stamp)
    restarted.maintain(now=stamp)
    assert restarted.tracks == [moved]
    assert moved.box.center[:2] == pytest.approx((1.8, -1.42), abs=0.015)
    assert moved.points[:, 1].max() < -1.37


# States -----------------------------------------------------------------------

HAND = "openarm_right_hand_tcp"
OTHER_HAND = "openarm_left_hand_tcp"
HANDS = (HAND, OTHER_HAND)


def cup_on_table(store, config=CONFIG):
    """A memory that stored a table and a cup on it. Returns the memory and the cup's track."""
    memory = ObjectMemory(config)
    run(memory, store, [1.0, 2.0], lambda t: [
        seen(table_points(int(t)), label="table", stamp=t),
        seen(blob((2.1, 0.1, 0.80), (0.07, 0.07, 0.1), seed=int(t)), label="cup", stamp=t),
    ])
    return memory, next(t for t in memory.tracks if t.label == "cup")


def object_row(store, object_id):
    return store.execute("SELECT * FROM object WHERE id = ?", (object_id,)).fetchone()


def state_request(store, object_id, operation, *, hand=HAND, request_id="r1", revision=None, has_pose=False):
    if revision is None:
        revision = object_row(store, object_id)["revision"]
    return StateRequest(request_id=request_id, task_id="t1", cause="test", object_id=object_id,
                        expected_revision=revision, operation=operation, gripper_frame=hand, has_pose=has_pose)


def set_state(store, memory, request, *, now=5.0, map_id=MAP):
    return apply_set_object_state(store, memory, request, map_id=map_id, now=now, gripper_frames=HANDS)


def grasp(store, memory, object_id, *, hand=HAND, request_id="grasp", now=5.0):
    return set_state(store, memory, state_request(store, object_id, "grasp_succeeded", hand=hand,
                                                  request_id=request_id), now=now)


def test_a_grasp_makes_the_object_held_with_its_event_and_request_in_one_go(store):
    memory, cup = cup_on_table(store)
    revision = object_row(store, cup.object_id)["revision"]
    result = grasp(store, memory, cup.object_id)
    assert result == StateResult(cup.object_id, "held", revision + 1, replayed=False)
    row = object_row(store, cup.object_id)
    assert (row["state"], row["gripper_frame"], row["geometry_valid"], row["revision"]) == (
        "held", HAND, 0, revision + 1)
    assert row["p_exist"] >= 0.9
    assert store.execute("SELECT count(*) FROM object_box WHERE id = ?", (cup.object_id,)).fetchone()[0] == 0
    assert relations(store, src_id=cup.object_id) == []
    events = store.execute("SELECT old_state, new_state, ts, cause, task_id FROM object_event WHERE object_id = ?",
                           (cup.object_id,)).fetchall()
    assert [tuple(e) for e in events] == [("present", "held", 5.0, "test", "t1")]
    request = store.execute("SELECT task_id, operation FROM write_request WHERE request_id = 'grasp'").fetchone()
    assert tuple(request) == ("t1", "set_object_state")
    assert (cup.state, cup.gripper_frame, cup.held_since) == (HELD, HAND, 5.0)


def test_a_retry_answers_as_the_first_time_and_writes_nothing(store):
    memory, cup = cup_on_table(store)
    request = state_request(store, cup.object_id, "grasp_succeeded")
    first = set_state(store, memory, request)
    changes = store.total_changes
    again = set_state(store, memory, request, now=9.0)
    assert again == replace(first, replayed=True)
    assert store.total_changes == changes
    assert cup.held_since == 5.0


def test_a_request_id_used_for_another_request_is_a_conflict(store):
    memory, cup = cup_on_table(store)
    set_state(store, memory, state_request(store, cup.object_id, "grasp_succeeded", request_id="r1"))
    with pytest.raises(WriteConflict):
        set_state(store, memory, state_request(store, cup.object_id, "grip_lost", request_id="r1"))
    assert object_row(store, cup.object_id)["state"] == "held"


def test_a_stale_revision_is_a_conflict_and_changes_nothing(store):
    memory, cup = cup_on_table(store)
    revision = object_row(store, cup.object_id)["revision"]
    changes = store.total_changes
    with pytest.raises(WriteConflict):
        set_state(store, memory, state_request(store, cup.object_id, "grasp_succeeded", revision=revision - 1))
    assert store.total_changes == changes
    assert cup.state == PRESENT


@pytest.mark.parametrize("operation", ["grip_lost", "place_succeeded", "hand_over_succeeded"])
def test_an_operation_on_an_object_that_is_not_held_is_invalid(store, operation):
    memory, cup = cup_on_table(store)
    with pytest.raises(Refused) as refused:
        set_state(store, memory, state_request(store, cup.object_id, operation))
    assert not isinstance(refused.value, Rejected)  # INVALID
    assert object_row(store, cup.object_id)["state"] == "present"


def test_a_grasp_of_an_object_already_held_is_invalid(store):
    memory, cup = cup_on_table(store)
    grasp(store, memory, cup.object_id)
    with pytest.raises(Refused) as refused:
        grasp(store, memory, cup.object_id, hand=OTHER_HAND, request_id="again")
    assert not isinstance(refused.value, Rejected)
    assert object_row(store, cup.object_id)["gripper_frame"] == HAND


@pytest.mark.parametrize("operation", ["grip_lost", "place_succeeded", "hand_over_succeeded"])
def test_another_hand_than_the_one_holding_it_is_invalid_and_it_stays_held(store, operation):
    memory, cup = cup_on_table(store)
    grasp(store, memory, cup.object_id)
    with pytest.raises(Refused) as refused:
        set_state(store, memory, state_request(store, cup.object_id, operation, hand=OTHER_HAND))
    assert not isinstance(refused.value, Rejected)
    row = object_row(store, cup.object_id)
    assert (row["state"], row["gripper_frame"]) == ("held", HAND)
    assert (cup.state, cup.gripper_frame) == (HELD, HAND)


@pytest.mark.parametrize("hand", ["", "  ", "base_link"])
def test_a_grasp_needs_a_gripper_frame_of_this_robot(store, hand):
    memory, cup = cup_on_table(store)
    with pytest.raises(Refused) as refused:
        grasp(store, memory, cup.object_id, hand=hand)
    assert not isinstance(refused.value, Rejected)
    assert object_row(store, cup.object_id)["state"] == "present"


@pytest.mark.parametrize(("operation", "has_pose"), [
    ("begin_grasp", False), ("grasp_failed", False), ("prepare_place", False), ("throw", False),
    ("place_succeeded", True),
])
def test_an_operation_it_does_not_do_or_a_pose_is_unsupported(store, operation, has_pose):
    memory, cup = cup_on_table(store)
    grasp(store, memory, cup.object_id)
    with pytest.raises(Rejected) as rejected:
        set_state(store, memory, state_request(store, cup.object_id, operation, has_pose=has_pose))
    assert rejected.value.code == "UNSUPPORTED"
    assert object_row(store, cup.object_id)["state"] == "held"


def test_an_unknown_object_is_not_found_and_another_map_is_the_wrong_map(store):
    memory, cup = cup_on_table(store)
    with pytest.raises(Rejected) as rejected:
        set_state(store, memory, StateRequest("r1", "t1", "test", 999, 1, "grasp_succeeded", HAND))
    assert rejected.value.code == "NOT_FOUND"
    with pytest.raises(Rejected) as rejected:
        set_state(store, memory, state_request(store, cup.object_id, "grasp_succeeded", request_id="r2"),
                  map_id="m2")
    assert rejected.value.code == "WRONG_MAP"


def test_a_lost_grip_or_a_place_makes_it_missing_without_geometry(store):
    memory, cup = cup_on_table(store)
    grasp(store, memory, cup.object_id)
    result = set_state(store, memory, state_request(store, cup.object_id, "grip_lost", request_id="lost"), now=6.0)
    assert result.state == "missing"
    row = object_row(store, cup.object_id)
    assert (row["state"], row["gripper_frame"], row["geometry_valid"], row["p_exist"]) == (
        "missing", None, 0, pytest.approx(0.1))
    assert (cup.state, cup.gripper_frame, len(cup.points), cup.box) == (MISSING, None, 0, None)
    # Grasped again from where it was lost, then put down somewhere unknown.
    grasp(store, memory, cup.object_id, request_id="again", now=7.0)
    set_state(store, memory, state_request(store, cup.object_id, "place_succeeded", request_id="put"), now=8.0)
    assert object_row(store, cup.object_id)["state"] == "missing"
    events = store.execute("SELECT old_state, new_state FROM object_event WHERE object_id = ? ORDER BY ts",
                           (cup.object_id,)).fetchall()
    assert [tuple(e) for e in events] == [
        ("present", "held"), ("held", "missing"), ("missing", "held"), ("held", "missing")]


def test_a_hand_over_takes_it_out_of_the_memory_and_keeps_its_row(store):
    memory, cup = cup_on_table(store)
    grasp(store, memory, cup.object_id)
    set_state(store, memory, state_request(store, cup.object_id, "hand_over_succeeded", request_id="give"))
    assert cup.object_id not in {t.object_id for t in memory.tracks}
    row = object_row(store, cup.object_id)
    assert (row["state"], row["gripper_frame"], row["geometry_valid"]) == ("handed_over", None, 0)
    assert cup.object_id not in {t.object_id for t in load_tracks(store, MAP, CONFIG)}


def test_without_a_memory_only_the_store_changes(store):
    _, cup = cup_on_table(store)
    grasp(store, None, cup.object_id)
    assert object_row(store, cup.object_id)["state"] == "held"
    assert cup.state == PRESENT


def test_a_held_object_reloads_held_without_its_box(store):
    memory, cup = cup_on_table(store)
    grasp(store, memory, cup.object_id)
    [track] = [t for t in load_tracks(store, MAP, CONFIG) if t.object_id == cup.object_id]
    assert (track.state, track.gripper_frame, track.held_since) == (HELD, HAND, 5.0)
    assert track.p_exist >= 0.9
    assert not track.matchable


def test_a_save_after_a_grasp_keeps_the_object_held_and_puts_back_no_box(store):
    memory, cup = cup_on_table(store)
    grasp(store, memory, cup.object_id)
    cup.dirty = True  # a change of its own waits for the next save
    saved = run(memory, store, [6.0, 7.0], lambda t: [
        seen(blob((2.1, 0.1, 0.80), (0.07, 0.07, 0.1), seed=int(t)), label="cup", stamp=t)])
    assert cup.object_id in saved.updated
    row = object_row(store, cup.object_id)
    assert (row["state"], row["gripper_frame"], row["geometry_valid"]) == ("held", HAND, 0)
    assert store.execute("SELECT count(*) FROM object_box WHERE id = ?", (cup.object_id,)).fetchone()[0] == 0
    assert relations(store, src_id=cup.object_id) == []
    # The cup seen where the held one stood is another object.
    [new_id] = saved.inserted
    assert object_row(store, new_id)["state"] == "present"


def test_a_held_object_that_times_out_is_saved_missing_with_its_event(store):
    memory, cup = cup_on_table(store, replace(CONFIG, held_timeout_s=10.0))
    grasp(store, memory, cup.object_id)
    cloud = store.execute("SELECT n_points FROM object_cloud WHERE object_id = ?", (cup.object_id,)).fetchone()[0]
    saved = run(memory, store, [16.0], lambda t: [])
    assert cup.object_id in saved.updated
    row = object_row(store, cup.object_id)
    assert (row["state"], row["gripper_frame"], row["geometry_valid"], row["last_verified"]) == (
        "missing", None, 0, 2.0)
    assert store.execute("SELECT n_points FROM object_cloud WHERE object_id = ?",
                         (cup.object_id,)).fetchone()[0] == cloud
    events = store.execute("SELECT old_state, new_state, ts, cause FROM object_event WHERE object_id = ? ORDER BY ts",
                           (cup.object_id,)).fetchall()
    assert [tuple(e) for e in events][-1] == ("held", "missing", 16.0, "held_timeout")
    assert cup.state_changes == []
    run(memory, store, [17.0], lambda t: [])
    assert store.execute("SELECT count(*) FROM object_event WHERE object_id = ?", (cup.object_id,)).fetchone()[0] == 2


# A camera 1.2 m up that looks down at the cup on the table from about 1.2 m away.
EYE = (1.0, 0.1, 1.2)


def lose_from_view(memory, track, *, start=10.0):
    """Six empty arrays over 2.5 s from a still camera that looks at *track*: the memory turns it missing."""
    unseen(memory, [start + 0.5 * i for i in range(6)], camera=EYE, at=track.box.center, classes=(track.label,))
    assert track.state == MISSING


def events_of(store, object_id):
    return [tuple(e) for e in store.execute(
        "SELECT old_state, new_state, ts, cause FROM object_event WHERE object_id = ? ORDER BY id", (object_id,))]


def test_a_missing_object_that_absorbs_a_new_track_keeps_its_row_and_turns_present(store):
    memory, cup = cup_on_table(store)
    lose_from_view(memory, cup)
    run(memory, store, [13.0], lambda t: [])
    assert object_row(store, cup.object_id)["state"] == "missing"
    # A wide mask named bowl around the cup: too little of it lies near the cup to join it
    # under another name, so it starts a track, which merges with the cup at upkeep.
    saved = run(memory, store, [14.0, 14.5], lambda t: [
        seen(blob(cup.box.center, (0.36, 0.36, 0.1), count=600, seed=int(2 * t)), label="bowl", stamp=t)])
    assert (saved.inserted, saved.merged) == ([], [])
    row = object_row(store, cup.object_id)
    assert (row["state"], row["merged_into"], row["p_exist"]) == ("present", None, pytest.approx(0.9))
    assert events_of(store, cup.object_id) == [
        ("present", "missing", 12.5, "not_seen_in_view"), ("missing", "present", 14.5, "seen_again")]


@pytest.mark.parametrize("anchor", ["made by the memory", "seeded"])
def test_an_anchor_is_never_held_and_the_refusal_writes_nothing(store, anchor):
    if anchor == "seeded":
        with transaction(store):
            store.execute(
                """INSERT INTO object (id, map_id, label, source, layer, state, p_exist,
                                       center_x, center_y, center_z, size_x, size_y, size_z,
                                       first_seen, last_seen)
                   VALUES (5, ?, 'table', 'map', 'anchor', 'present', 0.95, 2.0, 0.0, 0.37, 1.2, 0.8, 0.75, 0, 0)""",
                (MAP,),
            )
        memory = ObjectMemory(CONFIG, load_tracks(store, MAP, CONFIG))
        [table] = memory.tracks
    else:
        memory, _ = cup_on_table(store)
        [table] = [t for t in memory.tracks if t.layer == ANCHOR]
    row = dict(object_row(store, table.object_id))
    changes = store.total_changes

    with pytest.raises(Refused) as refused:
        grasp(store, memory, table.object_id)

    assert not isinstance(refused.value, Rejected)  # INVALID
    assert store.total_changes == changes
    assert dict(object_row(store, table.object_id)) == row
    assert (table.state, table.gripper_frame) == (PRESENT, None) and table.box is not None


def test_a_grasp_drops_the_state_change_the_memory_has_not_saved_yet(store):
    memory, cup = cup_on_table(store)
    lose_from_view(memory, cup)  # in the memory only: the store still has the cup present
    grasp(store, memory, cup.object_id, now=13.0)
    run(memory, store, [14.0], lambda t: [])
    assert object_row(store, cup.object_id)["state"] == "held"
    assert events_of(store, cup.object_id) == [("present", "held", 13.0, "test")]


def test_a_grasp_of_a_missing_object_the_memory_did_not_load_brings_it_into_the_memory_held(store):
    memory, cup = cup_on_table(store, replace(CONFIG, held_timeout_s=60.0))
    grasp(store, memory, cup.object_id)
    set_state(store, memory, state_request(store, cup.object_id, "grip_lost", request_id="lost"), now=6.0)
    # After a restart the memory does not hold a missing object without geometry.
    restarted = ObjectMemory(memory.config, load_tracks(store, MAP, memory.config))
    assert cup.object_id not in {t.object_id for t in restarted.tracks}
    count = len(restarted.tracks)

    grasp(store, restarted, cup.object_id, request_id="again", now=7.0)

    [held] = [t for t in restarted.tracks if t.object_id == cup.object_id]
    assert (held.state, held.gripper_frame, held.held_since) == (HELD, HAND, 7.0)
    assert len(restarted.tracks) == count + 1 and len({t.key for t in restarted.tracks}) == count + 1
    # It takes the detections of the cup in the hand, and times out like any held object.
    [joined] = restarted.add([seen(blob((2.1, 0.1, 0.95), (0.07, 0.07, 0.1), seed=9), label="cup", stamp=8.0)],
                             hand_positions={HAND: (2.1, 0.1, 1.0)})
    assert joined is held and len(restarted.tracks) == count + 1
    run(restarted, store, [70.0], lambda t: [])
    assert object_row(store, cup.object_id)["state"] == "missing"
    assert events_of(store, cup.object_id)[-1] == ("held", "missing", 70.0, "held_timeout")


def test_a_grasp_whose_reload_fails_writes_nothing_so_its_retry_brings_the_object_back(store, monkeypatch):
    memory, cup = cup_on_table(store)
    grasp(store, memory, cup.object_id)
    set_state(store, memory, state_request(store, cup.object_id, "grip_lost", request_id="lost"), now=6.0)
    restarted = ObjectMemory(memory.config, load_tracks(store, MAP, memory.config))
    before = tuple(object_row(store, cup.object_id))
    events = events_of(store, cup.object_id)

    def failing_read(*args, **kwargs):
        raise sqlite3.OperationalError("disk I/O error")

    with monkeypatch.context() as patch:
        patch.setattr(persistence, "load_tracks", failing_read)
        with pytest.raises(sqlite3.OperationalError):
            grasp(store, restarted, cup.object_id, request_id="again", now=7.0)

    # The store and the memory still agree that the cup is missing and not held.
    assert tuple(object_row(store, cup.object_id)) == before
    assert events_of(store, cup.object_id) == events
    assert cup.object_id not in {t.object_id for t in restarted.tracks}
    # The ledger holds no answer for the request, so its retry is a fresh grasp.
    result = grasp(store, restarted, cup.object_id, request_id="again", now=7.5)
    assert (result.state, result.replayed) == (HELD, False)
    [held] = [t for t in restarted.tracks if t.object_id == cup.object_id]
    assert (held.state, held.gripper_frame, held.held_since) == (HELD, HAND, 7.5)
