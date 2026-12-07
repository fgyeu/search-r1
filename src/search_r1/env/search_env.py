"""Pure-state-machine turn-synchronous batched multi-turn search environment.

Decoupled from any specific LLM implementation: calls `backend.generate_turn(...)`
exclusively on active trajectories, executes ONE deduplicated batched retrieval at
each turn boundary, and advances every trajectory purely in Token-ID space.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

from search_r1.env.observation import find_duplicate_query_turn, format_observation_block
from search_r1.env.trajectory import TokenizerLike, TrajectoryBuilder, TrajectoryState
from search_r1.prompts import build_search_messages
from search_r1.retrieval.base import BaseRetriever
from search_r1.rollout.base import RolloutBackend


@dataclass
class SearchEnvConfig:
    """Shared multi-turn environment budget and observation settings."""

    top_k: int = 3
    max_doc_words: int = 100
    max_search_calls: int = 4
    max_tokens_per_turn: int = 256
    max_seq_len: int = 3584
    dup_query_jaccard_threshold: float = 0.85


class BatchSearchEnv:
    """Turn-synchronous batched Search-R1 environment shared across Eval, SFT-synth, and RL."""

    STOP_STRINGS = ["</search>", "</answer>", "<information>"]

    def __init__(
        self,
        retriever: BaseRetriever,
        tokenizer: TokenizerLike,
        config: SearchEnvConfig | None = None,
    ) -> None:
        self.retriever = retriever
        self.tokenizer = tokenizer
        self.config = config or SearchEnvConfig()
        self.builder = TrajectoryBuilder(
            tokenizer=tokenizer,
            max_search_calls=self.config.max_search_calls,
            max_seq_len=self.config.max_seq_len,
        )

    def encode_initial_prompt(self, question: str) -> list[int]:
        """Encode initial Search-R1 chat messages into exact prompt token IDs."""
        messages = build_search_messages(question, max_search_calls=self.config.max_search_calls)
        if hasattr(self.tokenizer, "apply_chat_template"):
            encoded = self.tokenizer.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=True,
            )
            # Handle transformers versions returning BatchEncoding/dict or list[int]
            if isinstance(encoded, dict):
                return list(encoded["input_ids"])
            if hasattr(encoded, "input_ids"):
                return list(encoded.input_ids)
            return list(encoded)
        # Fallback for simple unit-test mock tokenizers
        flat = f"{messages[0]['content']}\n\n{messages[1]['content']}\n"
        return list(self.tokenizer.encode(flat, add_special_tokens=False))

    def run_batch(
        self,
        items: Sequence[dict[str, Any]],
        backend: RolloutBackend,
        *,
        temperature: float = 0.0,
        top_p: float = 1.0,
        return_logprobs: bool = False,
        prompt_token_ids_override: Sequence[Sequence[int]] | None = None,
    ) -> list[TrajectoryState]:
        """Execute multi-turn batched rollouts over `items` until all trajectories terminate."""
        if not items:
            return []

        states: list[TrajectoryState] = []
        for idx, item in enumerate(items):
            p_ids = (
                prompt_token_ids_override[idx]
                if prompt_token_ids_override is not None
                else self.encode_initial_prompt(item["question"])
            )
            states.append(
                self.builder.init_trajectory(
                    sample_id=str(item.get("id", f"sample_{idx}")),
                    question=str(item["question"]),
                    ground_truth=str(item.get("answer", "")),
                    supporting_titles=list(item.get("supporting_titles", [])),
                    prompt_token_ids=p_ids,
                )
            )

        # Max model turns = max_search_calls + 1 (final turn forced to answer)
        max_model_turns = self.config.max_search_calls + 1

        for _ in range(max_model_turns):
            active_indices = [i for i, st in enumerate(states) if not st.done]
            if not active_indices:
                break

            active_prompts = [states[i].token_ids for i in active_indices]
            generations = backend.generate_turn(
                active_prompts,
                max_new_tokens=self.config.max_tokens_per_turn,
                stop_strings=self.STOP_STRINGS,
                temperature=temperature,
                top_p=top_p,
                return_logprobs=return_logprobs,
            )
            if len(generations) != len(active_indices):
                raise RuntimeError(
                    f"Backend returned {len(generations)} generations for {len(active_indices)} active prompts."
                )

            pending_search_indices: list[int] = []
            pending_queries: list[str] = []
            pending_dup_turns: list[int | None] = []

            for state_idx, gen in zip(active_indices, generations):
                st = states[state_idx]
                prev_queries = list(st.search_queries)
                turn_rec = self.builder.append_model_turn(
                    st,
                    gen_token_ids=gen.token_ids,
                    gen_logprobs=gen.logprobs,
                )
                if not st.done and turn_rec.action_type == "search" and turn_rec.search_query:
                    dup_turn = find_duplicate_query_turn(
                        turn_rec.search_query,
                        prev_queries,
                        threshold=self.config.dup_query_jaccard_threshold,
                    )
                    pending_search_indices.append(state_idx)
                    pending_queries.append(turn_rec.search_query)
                    pending_dup_turns.append(dup_turn)

            # Turn-boundary batched retrieval (dedup + LRU cached inside retriever)
            if pending_search_indices:
                retrieved_batch = self.retriever.batch_search(
                    pending_queries,
                    top_k=self.config.top_k,
                )
                for state_idx, docs, dup_turn in zip(
                    pending_search_indices, retrieved_batch, pending_dup_turns
                ):
                    st = states[state_idx]
                    obs_block = format_observation_block(
                        docs,
                        max_doc_words=self.config.max_doc_words,
                        searches_used=st.searches_used,
                        max_search_calls=st.max_search_calls,
                        duplicate_of_turn=dup_turn,
                        seen_titles=st.seen_titles,
                    )
                    self.builder.append_observation(
                        st,
                        obs_block,
                        retrieved_titles=[d.title for d in docs],
                        is_duplicate_query=(dup_turn is not None),
                    )

        # Any trajectory still unfinished after max_model_turns is marked exhausted
        for st in states:
            if not st.done:
                st.done = True
                st.format_valid = False
                st.finish_reason = "max_turns_exhausted"
            st.assert_aligned()

        return states
