"""The write ledger: the recorded outcome of each write that carries a request_id.

A request may arrive twice, after a lost reply. The write records its outcome in the
same transaction, and a retry gets that outcome back (ADR-0022). The ledger keeps a
hash of the payload and a small JSON outcome, never raw data.
"""

from __future__ import annotations

import hashlib
import json
import math
import sqlite3

from walkie_database.errors import Refused, WriteConflict
from walkie_database.store.connection import require_transaction

MAX_REQUEST_ID = 128
# JSON for the write ledger. The array and string limits keep a vector, a crop or
# a mask out, whatever it is called.
MAX_PAYLOAD_JSON = 16 * 1024
MAX_OUTCOME_JSON = 4 * 1024
MAX_JSON_ARRAY = 64
MAX_JSON_STRING = 1024
MAX_JSON_DEPTH = 8


def _check_json(value: object, where: str, depth: int = 0) -> None:
    """Refuse anything that is not small, plain JSON."""
    if depth > MAX_JSON_DEPTH:
        raise Refused(f"{where} is nested over {MAX_JSON_DEPTH} levels.")
    if value is None or isinstance(value, (bool, int)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise Refused(f"{where} has a NaN or infinite value.")
    elif isinstance(value, str):
        if len(value) > MAX_JSON_STRING:
            raise Refused(f"{where} has a string over {MAX_JSON_STRING} characters.")
    elif isinstance(value, (list, tuple)):
        if len(value) > MAX_JSON_ARRAY:
            raise Refused(f"{where} has an array over {MAX_JSON_ARRAY} items. Raw data stays out.")
        for item in value:
            _check_json(item, where, depth + 1)
    elif isinstance(value, dict):
        if len(value) > MAX_JSON_ARRAY:
            raise Refused(f"{where} has an object over {MAX_JSON_ARRAY} keys.")
        for key, item in value.items():
            if not isinstance(key, str):
                raise Refused(f"{where} has a key that is not a string.")
            _check_json(key, where, depth + 1)
            _check_json(item, where, depth + 1)
    else:
        raise Refused(f"{where} holds {type(value).__name__}, which is not JSON.")


def canonical_json(value: object, *, limit: int, where: str = "The value") -> str:
    """*value* as one exact JSON text: sorted keys, no spaces, at most *limit* bytes."""
    _check_json(value, where)
    text = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                      allow_nan=False)
    try:
        size = len(text.encode())
    except UnicodeEncodeError:
        raise Refused(f"{where} has text that is not valid Unicode.") from None
    if size > limit:
        raise Refused(f"{where} is over {limit} bytes of JSON.")
    return text


def payload_hash(payload: object) -> str:
    """The SHA-256 of a request's canonical JSON, as lowercase hex."""
    text = canonical_json(payload, limit=MAX_PAYLOAD_JSON, where="The payload")
    return hashlib.sha256(text.encode()).hexdigest()


def find_write(
    conn: sqlite3.Connection, request_id: str, operation: str, payload: object
) -> dict | None:
    """The recorded outcome of this same request, or None when it is new.

    Raises WriteConflict when the id was used with another operation or payload.
    """
    if not 1 <= len(request_id) <= MAX_REQUEST_ID:
        raise Refused(f"A request id is 1 to {MAX_REQUEST_ID} characters, not {len(request_id)}.")
    digest = payload_hash(payload)
    row = conn.execute(
        "SELECT operation, payload_hash, outcome_json FROM write_request WHERE request_id = ?",
        (request_id,),
    ).fetchone()
    if row is None:
        return None
    if row["operation"] != operation:
        raise WriteConflict(f"Request {request_id} was already used for {row['operation']}.")
    if row["payload_hash"] != digest:
        raise WriteConflict(f"Request {request_id} was already used with a different payload.")
    return json.loads(row["outcome_json"])


def record_write(
    conn: sqlite3.Connection,
    request_id: str,
    task_id: str,
    operation: str,
    payload: object,
    outcome: dict[str, object],
    now: float,
) -> dict:
    """Record a write's outcome, in the transaction of the write it describes.

    Returns the outcome to answer with: the earlier one, when this same request was
    already recorded. The outcome is ids and statuses. An event's text or a person's
    details stay out of it, because forgetting a session does not read this table.
    """
    require_transaction(conn, "record_write")
    if not isinstance(outcome, dict):
        raise Refused("A write's outcome is a JSON object.")
    earlier = find_write(conn, request_id, operation, payload)
    if earlier is not None:
        return earlier
    text = canonical_json(outcome, limit=MAX_OUTCOME_JSON, where="The outcome")
    conn.execute(
        """INSERT INTO write_request
               (request_id, task_id, operation, payload_hash, outcome_json, committed_at)
           VALUES (?, ?, ?, ?, ?, ?)""",
        (request_id, task_id, operation, payload_hash(payload), text, now),
    )
    return json.loads(text)
