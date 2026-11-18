"""The task's log, and RememberEvent and FindEvents on top of it.

A retried request gets the first answer and writes nothing. The ledger holds ids and
a time and never the text, so a retry after the session was forgotten gets no text
back (ADR-0022). The server cannot check that text has no personal details.
"""

from __future__ import annotations

import math
import sqlite3
from collections.abc import Callable
from dataclasses import dataclass

from walkie_database.errors import Refused, Rejected
from walkie_database.geometry import FramePose, yaw_of
from walkie_database.objects import require_transaction
from walkie_database.people import open_session
from walkie_database.scene import current_object, room_at
from walkie_database.store.connection import integrity_as_refused, transaction
from walkie_database.store.ledger import find_write, record_write

REMEMBER_EVENT = "remember_event"
EVENT_KINDS = ("action", "note", "error", "handover")
MAX_EVENT_TEXT = 512
MAX_EVENT_RESULTS = 100  # per find_events call


# The task's log --------------------------------------------------------------


def add_event(
    conn: sqlite3.Connection,
    map_id: str,
    kind: str,
    text: str,
    now: float,
    *,
    pose: tuple[float, float, float] | None = None,
    room_id: int | None = None,
    object_id: int | None = None,
    person_id: int | None = None,
    session_id: int | None = None,
    task_id: str | None = None,
    cause: str | None = None,
) -> int:
    """Add one event to the log, and return its id.

    *pose* is x, y and yaw in the map, or None when it is not known. A person who
    belongs to a session can be named only with that session, so that forgetting
    it finds the event. The text must carry no personal details. Length and kind
    can be checked here, and the meaning of free text cannot (ADR-0022).

    The id is one that no event has ever had, also after a delete or a restart
    (migration 0007).
    """
    require_transaction(conn, "add_event")
    if kind not in EVENT_KINDS:
        raise Refused(f"An event's kind is one of {', '.join(EVENT_KINDS)}, not {kind}.")
    text = text.strip()
    if not 1 <= len(text) <= MAX_EVENT_TEXT:
        raise Refused(f"An event's text is 1 to {MAX_EVENT_TEXT} characters, not {len(text)}.")
    if "\x00" in text:
        raise Refused("An event's text has a NUL character.")
    if pose is not None and not all(math.isfinite(value) for value in pose):
        raise Refused("An event's pose has a NaN or infinite value.")
    for table, row_id in (("room", room_id), ("object", object_id)):
        if row_id is not None:
            row = conn.execute(f"SELECT map_id FROM {table} WHERE id = ?", (row_id,)).fetchone()
            if row is None:
                raise Refused(f"The event names {table} {row_id}, which does not exist.")
            if row["map_id"] != map_id:
                raise Refused(f"The event's {table} {row_id} is not on map {map_id}.")
    if person_id is not None:
        person = conn.execute("SELECT session_id FROM person WHERE id = ?", (person_id,)).fetchone()
        if person is None:
            raise Refused(f"The event names person {person_id}, who does not exist.")
        if person["session_id"] is not None and person["session_id"] != session_id:
            raise Refused(f"Person {person_id} belongs to session {person['session_id']}.")
    x, y, yaw = pose if pose is not None else (None, None, None)
    with integrity_as_refused():
        return conn.execute(
            """INSERT INTO event (id, ts, kind, text, map_id, x, y, yaw, room_id, object_id,
                                  person_id, session_id, task_id, cause)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (_next_event_id(conn), now, kind, text, map_id, x, y, yaw, room_id, object_id,
             person_id, session_id, task_id, cause),
        ).lastrowid


def _next_event_id(conn: sqlite3.Connection) -> int | None:
    """The id after the largest one any event has had.

    A store before migration 0007 has no event counter. None then lets SQLite choose
    the id, as it did at that schema.
    """
    row = conn.execute("SELECT id + 1 FROM last_id WHERE table_name = 'event'").fetchone()
    return None if row is None else row[0]


def _match_terms(text: str) -> str:
    """Words as FTS5 strings, so that a caller's text is never MATCH syntax."""
    words = text.replace("\x00", " ").split()
    return " ".join('"' + word.replace('"', '""') + '"' for word in words)


def find_events(
    conn: sqlite3.Connection,
    map_id: str,
    *,
    text: str = "",
    since: float | None = None,
    room_id: int | None = None,
    max_results: int = 20,
) -> tuple[list[sqlite3.Row], bool]:
    """Events of *map_id*, newest first, and whether more matched than were returned.

    Every word of *text* must match, in any word form. Blank *text* means any.
    """
    if not 1 <= max_results <= MAX_EVENT_RESULTS:
        raise Refused(f"max_results must be from 1 to {MAX_EVENT_RESULTS}, not {max_results}.")
    where = "e.map_id = ?"
    parameters: list[object] = [map_id]
    terms = _match_terms(text)
    if terms:
        where += " AND e.id IN (SELECT rowid FROM event_fts WHERE event_fts MATCH ?)"
        parameters.append(terms)
    if since is not None:
        where += " AND e.ts >= ?"
        parameters.append(since)
    if room_id is not None:
        where += " AND e.room_id = ?"
        parameters.append(room_id)
    rows = conn.execute(
        f"SELECT e.* FROM event AS e WHERE {where} ORDER BY e.ts DESC, e.id DESC LIMIT ?",
        [*parameters, max_results + 1],
    ).fetchall()
    return rows[:max_results], len(rows) > max_results


# RememberEvent and FindEvents ------------------------------------------------


@dataclass(frozen=True)
class NewEvent:
    request_id: str
    task_id: str
    cause: str
    kind: str
    text: str
    object_id: int = 0
    person_id: int = 0
    session_id: int = 0


@dataclass(frozen=True)
class EventRecord:
    id: int
    ts: float
    kind: str
    text: str
    map_id: str
    pose: tuple[float, float, float] | None = None  # x, y and yaw in the map
    room_id: int = 0
    object_id: int = 0
    person_id: int = 0
    session_id: int = 0
    task_id: str = ""
    cause: str = ""


def event_record(row: sqlite3.Row) -> EventRecord:
    known = row["x"] is not None and row["y"] is not None and row["yaw"] is not None
    return EventRecord(
        id=row["id"],
        ts=row["ts"],
        kind=row["kind"],
        text=row["text"],
        map_id=row["map_id"],
        pose=(row["x"], row["y"], row["yaw"]) if known else None,
        room_id=row["room_id"] or 0,
        object_id=row["object_id"] or 0,
        person_id=row["person_id"] or 0,
        session_id=row["session_id"] or 0,
        task_id=row["task_id"] or "",
        cause=row["cause"] or "",
    )


def remember_event(
    conn: sqlite3.Connection,
    new: NewEvent,
    *,
    map_id: str,
    now: float,
    locate: Callable[[], FramePose | None],
) -> EventRecord:
    """Add one line to the log, or answer a retry. *locate* gives the robot's pose now.

    A missing pose still records the line, with no pose and no room. TF is looked up
    outside the transaction, and only for a request that is not a retry.
    """
    for name, value in (("request_id", new.request_id), ("task_id", new.task_id), ("cause", new.cause)):
        if not value.strip():
            raise Refused(f"A write needs a {name}.")
    for name, value in (("object_id", new.object_id), ("person_id", new.person_id), ("session_id", new.session_id)):
        if value < 0:
            raise Refused(f"{name} must not be negative, not {value}.")
    payload = {
        "map_id": map_id,
        "task_id": new.task_id,
        "cause": new.cause,
        "kind": new.kind,
        "text": new.text,
        "object_id": new.object_id,
        "person_id": new.person_id,
        "session_id": new.session_id,
    }
    outcome = find_write(conn, new.request_id, REMEMBER_EVENT, payload)
    if outcome is not None:
        return _recorded(conn, new, outcome, map_id)
    object_id = current_object(conn, map_id, new.object_id)["id"] if new.object_id else None
    person_id, session_id = _person_and_session(conn, new)
    frame = locate()
    pose, room_id = None, None
    if frame is not None:
        pose = (frame.position[0], frame.position[1], yaw_of(frame.orientation))
        room_id = room_at(conn, map_id, pose[0], pose[1])
    with transaction(conn):
        event_id = add_event(
            conn,
            map_id,
            new.kind,
            new.text,
            now,
            pose=pose,
            room_id=room_id,
            object_id=object_id,
            person_id=person_id,
            session_id=session_id,
            task_id=new.task_id,
            cause=new.cause,
        )
        record_write(
            conn,
            new.request_id,
            new.task_id,
            REMEMBER_EVENT,
            payload,
            {"event_id": event_id, "ts": now},
            now,
        )
    return event_record(conn.execute("SELECT * FROM event WHERE id = ?", (event_id,)).fetchone())


def _recorded(conn: sqlite3.Connection, new: NewEvent, outcome: dict, map_id: str) -> EventRecord:
    """The first answer to a retried request.

    An event id is never given twice (migration 0007), so the row with the recorded
    id is the recorded line, and no row means the line was forgotten. The time and
    the task are compared too. That only matters for an id that SQLite gave twice
    before migration 0007, or that a writer outside the node let SQLite choose. A
    line that is gone keeps its id and time and has no text. The retry's own text is
    not stored or echoed, because the line was forgotten on purpose.
    """
    row = conn.execute("SELECT * FROM event WHERE id = ?", (outcome["event_id"],)).fetchone()
    if row is not None and row["ts"] == outcome["ts"] and row["task_id"] == new.task_id:
        return event_record(row)
    return EventRecord(
        id=outcome["event_id"],
        ts=outcome["ts"],
        kind=new.kind,
        text="",
        map_id=map_id,
        task_id=new.task_id,
        cause=new.cause,
    )


def _person_and_session(conn: sqlite3.Connection, new: NewEvent) -> tuple[int | None, int | None]:
    """The person and session a line names, checked against each other.

    A session of 0 selects the open one only when the line names a person. A person
    kept across sessions needs no session.
    """
    if new.session_id:
        found = conn.execute("SELECT id FROM session WHERE id = ?", (new.session_id,)).fetchone()
        if found is None:
            raise Rejected("NOT_FOUND", f"Session {new.session_id} does not exist.")
    if not new.person_id:
        return None, new.session_id or None
    person = conn.execute("SELECT session_id FROM person WHERE id = ?", (new.person_id,)).fetchone()
    if person is None:
        raise Rejected("NOT_FOUND", f"Person {new.person_id} does not exist.")
    session_id: int | None = new.session_id
    if not session_id:
        session = open_session(conn)
        session_id = None if session is None else session["id"]
    if person["session_id"] is not None and person["session_id"] != session_id:
        raise Refused(f"Person {new.person_id} belongs to session {person['session_id']}, not this line's.")
    return new.person_id, session_id
