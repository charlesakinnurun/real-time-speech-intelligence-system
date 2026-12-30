"""LocalAgreement-2: publish only the prefix two consecutive hypotheses agree on.

Why this and not fixed-window replacement text: a sliding-window decoder revises the tail
of its hypothesis constantly. Rendering that directly makes the transcript visibly flicker
and, worse, trains users to distrust text that later becomes final. Agreement gating gives
a monotonic, append-only view with a clearly marked speculative tail.

The committed prefix never shrinks. That is the property the UI and the store rely on, and
it is property-tested rather than assumed.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, field

_PUNCT = re.compile(r"[^\w']+", re.UNICODE)


def normalize_token(token: str) -> str:
    """Comparison key only. Rendering always uses the original surface form."""

    return _PUNCT.sub("", token).strip().lower()


def longest_common_prefix(a: Sequence[str], b: Sequence[str]) -> int:
    """Length of the longest common prefix, comparing normalised tokens."""

    limit = min(len(a), len(b))
    index = 0
    while index < limit and normalize_token(a[index]) == normalize_token(b[index]):
        index += 1
    return index


@dataclass(frozen=True, slots=True)
class PartialState:
    committed: tuple[str, ...]
    newly_committed: tuple[str, ...]
    display: str
    stable: str

    @property
    def changed(self) -> bool:
        return bool(self.newly_committed)


@dataclass
class AgreementState:
    """Per-segment agreement tracker. One instance per ``segment_id``."""

    _committed: list[str] = field(default_factory=list)
    _previous: list[str] | None = None

    @property
    def committed(self) -> tuple[str, ...]:
        return tuple(self._committed)

    def observe(self, hypothesis: Sequence[str]) -> PartialState:
        current = [token for token in hypothesis if token.strip()]
        previous = self._previous

        if previous is None:
            self._previous = current
            stable = " ".join(self._committed)
            return PartialState(
                committed=tuple(self._committed),
                newly_committed=(),
                display=" ".join(current),
                stable=stable,
            )

        common = longest_common_prefix(previous, current)
        self._previous = current

        newly: list[str] = []
        if common > len(self._committed):
            newly = current[len(self._committed) : common]
            self._committed.extend(newly)

        committed_len = len(self._committed)
        tail = current[committed_len:] if len(current) > committed_len else []
        display_words = self._committed + tail if tail else list(self._committed)
        return PartialState(
            committed=tuple(self._committed),
            newly_committed=tuple(newly),
            display=" ".join(display_words),
            stable=" ".join(self._committed),
        )

    def finalize(self, final_text: str) -> str:
        """Reset for reuse. The final text is authoritative and never derived from here."""

        self._committed.clear()
        self._previous = None
        return final_text
