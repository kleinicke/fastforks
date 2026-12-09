"""Liveness of the values of an operator-list interpreter (Paddle program, TFLite graph).

An interpreter that keeps every intermediate in its value table until the end holds the sum of all activations,
not their peak. At large inputs that is many times the network's real need: PP-OCRv6-medium's detector held
~15 GB at 4000 x 2848 on CUDA instead of ~3 GB. `release_after` gives, per step, the values to drop once the step ran.
"""

from collections.abc import Collection, Iterable, Sequence


def release_after(steps: Iterable[tuple[Sequence[int], Sequence[int]]], keep: Collection[int]) -> list[tuple[int, ...]]:
    """Per step `(inputs, outputs)`: the value ids no later step reads, to drop from the table after the step.

    A value is dropped after its last read, or after the step that writes it if nothing reads it. `keep` (the
    program outputs) is never dropped. Ids that are not in the table (parameters, constants) are listed too:
    drop with `table.pop(i, None)`.
    """
    steps = list(steps)
    last: dict[int, int] = {}
    for k, (ins, outs) in enumerate(steps):
        for i in outs:
            last.setdefault(i, k)
        for i in ins:
            last[i] = k
    drop: list[list[int]] = [[] for _ in steps]
    for i, k in last.items():
        if i not in keep:
            drop[k].append(i)
    return [tuple(d) for d in drop]
