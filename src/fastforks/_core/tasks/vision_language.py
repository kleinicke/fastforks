"""Prompt-driven image understanding with decoded text and source-image coordinates."""

from fastforks._core.tasks._base import VALUE_KEYS, TaskSpec

SPEC = TaskSpec(
    standard=("token_ids", "text", "parsed"),
    extras=False,
    required=frozenset({"token_ids"}),
    output_keys={},
    io_keys=VALUE_KEYS,
    order=53,
    export_size=(768, 768),
)
