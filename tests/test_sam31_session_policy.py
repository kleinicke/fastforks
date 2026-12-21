"""Release capacity and chronological identity rules for multiplexed concept tracks."""

from unittest.mock import Mock

import numpy as np
import torch

from fastforks.promptable_segmentation.models.sam3.session31 import ForwardSession, Propagated
from fastforks.promptable_segmentation.models.sam3.session_policy import TrackSet, session_queries
from fastforks.promptable_segmentation.models.sam3.session_tracking import Group


def test_new_tracks_use_the_capacity_before_same_frame_removals() -> None:
    session = ForwardSession(Mock(), (1, 4), 20, max_objects=3)
    ids = session.tracks.add(0, [0.9, 0.9])
    session.groups = [Group(0, ids.copy())]
    session.tracks.objects[0].unmatched = 7
    masks = torch.eye(4)
    prior = Propagated(ids, masks[:2, None, None], torch.empty(2, 0), torch.ones(2, 1))
    update = session._associate(1, torch.tensor([0.9, 0.8, 0.8]), masks[1:, None], prior)
    assert session.tracks.objects[0].removed == 1
    assert update.births == [2]
    assert update.birth_rows.tolist() == [2]


def test_duplicate_retirement_uses_birth_order_across_groups() -> None:
    tracks = TrackSet()
    first = tracks.add(0, [1.0])[0]
    later = tracks.add(1, [1.0])[0]
    for t in range(2, 10):
        tracks.update(t, [later, first], np.ones((1, 2), dtype=bool), np.zeros(2, dtype=bool))
    assert tracks.objects[first].removed is None
    assert tracks.objects[later].removed == 9


def test_initial_births_preserve_post_nms_boundary_order() -> None:
    scores = torch.tensor([0.7, 0.95, 0.8, 0.99, 0.5])
    queries = torch.tensor([3, 1, 2, 0, 4])
    nms_keep = torch.tensor([False, True, True, True, True])
    interior = torch.tensor([True, False, True, False, False])
    visible = torch.tensor([False, False, True, False, False])
    order = visible.argsort(descending=True)
    eligible = torch.tensor([True, True, True, False, False])
    assert torch.equal(session_queries(scores, queries, nms_keep, interior, initial=True), order[eligible[order]])
    assert session_queries(scores, queries, nms_keep, interior, initial=False).tolist() == [2]
