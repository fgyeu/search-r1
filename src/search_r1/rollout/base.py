"""Rollout backend protocol and shared turn generation outputs."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, Sequence


@dataclass
class TurnGeneration:
    """Single generated turn from any rollout backend (HF or vLLM)."""

    token_ids: list[int]
    logprobs: list[float] | None = None
    finish_reason: str = ""


class RolloutBackend(Protocol):
    """Unified multi-turn generation interface decoupled from SearchEnv state machine.

    M1 uses HFRolloutBackend (greedy eval); M2/M3 plug in VLLMRolloutBackend (sleep mode
    + LoRA hot-swap + logprobs) or fall back to HFRolloutBackend with zero SearchEnv edits.
    """

    def generate_turn(
        self,
        prompt_token_ids_batch: Sequence[Sequence[int]],
        *,
        max_new_tokens: int,
        stop_strings: Sequence[str],
        temperature: float = 0.0,
        top_p: float = 1.0,
        return_logprobs: bool = False,
    ) -> list[TurnGeneration]: ...
