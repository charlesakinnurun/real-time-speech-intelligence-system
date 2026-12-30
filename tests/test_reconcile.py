from __future__ import annotations

import numpy as np

from rt_speech.diarization.base import EmbeddedTurn, l2_normalize
from rt_speech.diarization.online import OnlineClusterer
from rt_speech.diarization.reconcile import Reconciler, agglomerate_complete_linkage


def emb(*values: float) -> np.ndarray:
    return l2_normalize(np.array(values, dtype=np.float32))


def test_agglomerate_groups_similar_and_separates_distinct() -> None:
    turns = [
        EmbeddedTurn(0.0, 1.0, emb(1.0, 0.02, 0.0)),
        EmbeddedTurn(1.0, 2.0, emb(1.0, 0.0, 0.02)),
        EmbeddedTurn(2.0, 3.0, emb(0.0, 1.0, 0.02)),
    ]
    labels = agglomerate_complete_linkage(turns, threshold=0.5)
    assert labels[0] == labels[1]
    assert labels[2] != labels[0]


def test_agglomerate_handles_empty_and_single() -> None:
    assert agglomerate_complete_linkage([], threshold=0.5) == []
    assert agglomerate_complete_linkage([EmbeddedTurn(0, 1, emb(1.0, 0))], threshold=0.5) == [0]


def test_reconciliation_merges_a_split_speaker() -> None:
    """The exact failure reconciliation exists for: one person, two live ids."""

    # A tight live threshold splits the speaker into two ids...
    clusterer = OnlineClusterer(threshold=0.02, max_speakers=4)
    first = clusterer.assign(emb(1.0, 0.0, 0.0), duration_s=1.0)
    second = clusterer.assign(emb(1.0, 0.25, 0.0), duration_s=1.2)
    assert first.speaker_id != second.speaker_id

    # ...and a permissive reconciliation threshold proves they are one voice.
    reconciler = Reconciler(
        clusterer=clusterer, window_s=60.0, interval_s=10.0, threshold=0.6, min_turn_s=0.1
    )
    reconciler.observe(
        EmbeddedTurn(0.0, 1.0, emb(1.0, 0.0, 0.0), speaker=first.speaker_id), now_s=1.0
    )
    reconciler.observe(
        EmbeddedTurn(1.0, 2.2, emb(1.0, 0.25, 0.0), speaker=second.speaker_id), now_s=2.2
    )

    remaps = reconciler.reconcile(now_s=20.0)
    assert len(remaps) == 1
    # The side with more evidence keeps its id; assert the invariant, not the direction.
    assert remaps[0].reason == "reconciliation_merge"
    assert clusterer.resolve(remaps[0].old) == remaps[0].new
    assert clusterer.resolve(first.speaker_id) == clusterer.resolve(second.speaker_id)
    assert len(clusterer.speaker_ids) == 1


def test_reconciliation_keeps_genuinely_distinct_speakers() -> None:
    clusterer = OnlineClusterer(threshold=0.45)
    a = clusterer.assign(emb(1.0, 0.0, 0.0), duration_s=1.0)
    b = clusterer.assign(emb(0.0, 1.0, 0.0), duration_s=1.0)

    reconciler = Reconciler(clusterer=clusterer, window_s=60.0, interval_s=10.0, threshold=0.45)
    reconciler.observe(EmbeddedTurn(0.0, 1.0, emb(1.0, 0.0, 0.0), speaker=a.speaker_id), now_s=1.0)
    reconciler.observe(EmbeddedTurn(1.0, 2.0, emb(0.0, 1.0, 0.0), speaker=b.speaker_id), now_s=2.0)

    assert reconciler.reconcile(now_s=20.0) == []
    assert len(clusterer.speaker_ids) == 2


def test_due_respects_interval_and_turn_count() -> None:
    clusterer = OnlineClusterer()
    reconciler = Reconciler(clusterer=clusterer, window_s=60.0, interval_s=10.0)
    reconciler.observe(EmbeddedTurn(0.0, 1.0, emb(1.0, 0.0), speaker="SPEAKER_00"), now_s=1.0)
    assert not reconciler.due(5.0)  # too early and only one turn

    reconciler.observe(EmbeddedTurn(1.0, 2.0, emb(1.0, 0.0), speaker="SPEAKER_00"), now_s=2.0)
    assert not reconciler.due(5.0)
    assert reconciler.due(15.0)


def test_window_pruning_drops_old_turns() -> None:
    clusterer = OnlineClusterer()
    reconciler = Reconciler(clusterer=clusterer, window_s=10.0, interval_s=1.0)
    reconciler.observe(EmbeddedTurn(0.0, 1.0, emb(1.0, 0.0), speaker="SPEAKER_00"), now_s=1.0)
    reconciler.observe(EmbeddedTurn(100.0, 101.0, emb(1.0, 0.0), speaker="SPEAKER_00"), now_s=101.0)
    assert reconciler.pending_turns == 1


def test_short_turns_are_not_remembered() -> None:
    clusterer = OnlineClusterer()
    reconciler = Reconciler(clusterer=clusterer, window_s=60.0, interval_s=1.0, min_turn_s=0.5)
    reconciler.observe(EmbeddedTurn(0.0, 0.1, emb(1.0, 0.0), speaker="SPEAKER_00"), now_s=0.1)
    assert reconciler.pending_turns == 0
