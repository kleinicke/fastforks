"""What Python 3.10 (the Python of NVIDIA's JetPack 6) lacks and fastforks uses from 3.11."""

from __future__ import annotations

import sys
from typing import TYPE_CHECKING

if sys.version_info >= (3, 11):
    import tomllib
else:
    import tomli as tomllib

if TYPE_CHECKING:  # annotations only: nothing to install for it
    from typing_extensions import Self  # noqa: TC004 - re-exported, for annotations only

__all__ = ["Self", "add_note", "tomllib"]


def add_note(error: BaseException, note: str) -> None:
    """`error.add_note(note)`; Python 3.10 stores the note in `__notes__`, which its tracebacks do not print."""
    if sys.version_info >= (3, 11):
        error.add_note(note)
    else:
        setattr(error, "__notes__", [*getattr(error, "__notes__", []), note])  # noqa: B010 - not a 3.10 attribute
