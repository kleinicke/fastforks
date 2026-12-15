"""A concept tracker group reuses its slot layout until its live members change."""

from unittest.mock import Mock

import torch

from fastforks.promptable_segmentation.models.sam3.session_tracking import Group, add_objects


def test_group_rebuilds_layout_on_birth_and_retirement() -> None:
    tracker = Mock()
    tracker.m.output_valid_embed = torch.tensor(2.0)
    tracker.m.output_invalid_embed = torch.tensor(-3.0)

    def layout(count, *, mask_prompt):
        assert mask_prompt
        valid = torch.arange(16).view(1, 16, 1) < count
        return count, torch.arange(count), valid, torch.where(valid, 2.0, -3.0)

    tracker._slot_layout.side_effect = layout
    group = Group(0, [0, 1])
    first = group._layout(tracker)
    assert group._layout(tracker) is first
    add_objects([group], 1, [2])
    second = group._layout(tracker)
    assert second[1] == [0, 1, 2]
    group.prune({1})
    third = group._layout(tracker)
    assert third[1] == [0, 2]
    assert third[2].flatten()[:3].tolist() == [True, False, True]
    assert third[3].flatten()[:3].tolist() == [2.0, -3.0, 2.0]
    assert group._layout(tracker) is third
    assert tracker._slot_layout.call_count == 3
