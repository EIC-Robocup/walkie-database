"""The refusals a caller may show.

The database raises these for a request it will not run. str(e) is the message for
the caller, and Rejected also carries its OperationStatus code.
"""

from __future__ import annotations


class Refused(Exception):
    """A request the database will not run. str(e) is the message for the caller."""


class WriteConflict(Refused):
    """A request id came back with a different operation or payload."""


class Rejected(Refused):
    """A refusal with its own OperationStatus code, named as text, such as NOT_FOUND."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
