"""Token budget allocation.

The window is a real constraint with a real allocator, not a truncation. Tiers
get ceilings rather than fixed sizes: a question that touches one file should
not be forced to spend 25% of the window on skeletons it does not need, and the
unspent share flows down to bodies.
"""

from __future__ import annotations

from dataclasses import dataclass

DEFAULT_WINDOW = 200_000
DEFAULT_OUTPUT_RESERVE = 8_000
PROMPT_OVERHEAD = 2_000


@dataclass(frozen=True)
class Budget:
    total: int
    card_share: float = 0.06
    module_share: float = 0.08
    skeleton_share: float = 0.25

    @classmethod
    def for_model(
        cls,
        window: int = DEFAULT_WINDOW,
        output_reserve: int = DEFAULT_OUTPUT_RESERVE,
        overhead: int = PROMPT_OVERHEAD,
    ) -> "Budget":
        return cls(total=max(1_000, window - output_reserve - overhead))

    def ceiling(self, tier: str) -> int:
        share = {
            "card": self.card_share,
            "module": self.module_share,
            "skeleton": self.skeleton_share,
        }.get(tier)
        return self.total if share is None else int(self.total * share)
