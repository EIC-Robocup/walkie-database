"""The vector tables in the schema, and the unit vectors they take.

A vector names its model, and only vectors of one model are compared
(ADR-0006, ADR-0007). The models are found in the schema on every call: a
model is one vec0 table named ``<kind>_<model>``. A model string from a
request is only ever looked up in that list. It never goes into SQL text.
"""

from __future__ import annotations

import re
import sqlite3
from collections.abc import Sequence
from typing import NamedTuple

import numpy as np

from walkie_database.errors import Refused

# The vec0 shadow tables (*_chunks, *_rowids and so on) are plain CREATE
# TABLE, so the LIKE leaves them out.
_VEC0_TABLES_SQL = """
SELECT name, sql FROM sqlite_master
WHERE type = 'table' AND sql LIKE 'CREATE VIRTUAL TABLE % USING vec0(%'
ORDER BY name
"""
_EMBEDDING_LENGTH = re.compile(r"\bembedding\s+float\[(\d+)\]", re.IGNORECASE)


class VectorTables(NamedTuple):
    # Model name -> how many values its vectors have.
    lengths: dict[str, int]
    # vec0 tables of the kind whose embedding column could not be read. Their
    # models are not used.
    unreadable: list[str]


def vector_tables(conn: sqlite3.Connection, kind: str) -> VectorTables:
    """The models of one kind (face or appearance) that have a vector table."""
    prefix = f"{kind}_"
    lengths: dict[str, int] = {}
    unreadable: list[str] = []
    for row in conn.execute(_VEC0_TABLES_SQL):
        name = row["name"]
        if not name.startswith(prefix):
            continue
        match = _EMBEDDING_LENGTH.search(row["sql"])
        if match is None:
            unreadable.append(name)
        else:
            lengths[name.removeprefix(prefix)] = int(match.group(1))
    return VectorTables(lengths, unreadable)


def unit_vector(
    values: Sequence[float], *, model: str, tables: VectorTables, kind: str, where: str
) -> bytes:
    """*values* scaled to length 1, as the bytes vec0 takes.

    *where* names the field in the request, for example ``faces[3]``.
    Raises Refused for an unknown model, a wrong length, NaN or infinity, or
    all zeros, in that order.
    """
    length = tables.lengths.get(model)
    if length is None:
        known = ", ".join(sorted(tables.lengths)) or "none"
        message = (
            f"{where} names the model '{model}', which has no {kind} table. "
            f"{kind.capitalize()} models in the database: {known}."
        )
        if f"{kind}_{model}" in tables.unreadable:
            message += (
                f" The table {kind}_{model} exists, but the node cannot read "
                "the length of its embedding column."
            )
        raise Refused(message)
    v = np.asarray(values, dtype=np.float64).ravel()
    if v.size != length:
        raise Refused(f"{where} has {v.size} values, but {model} vectors have {length}.")
    if not np.isfinite(v).all():
        raise Refused(f"{where} has a NaN or infinite value.")
    # In float64, because the square of a large float32 value can overflow.
    norm = float(np.linalg.norm(v))
    if norm == 0.0:
        raise Refused(f"{where} is all zeros, so it has no direction.")
    # Cast before tobytes(): the bytes of a float64 array read as a vector
    # twice as long, and vec0 refuses it.
    return (v / norm).astype(np.float32).tobytes()
