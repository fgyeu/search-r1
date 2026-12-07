"""Unified prompt templates shared byte-for-byte across Eval, SFT, and RL.

All three evaluation paradigms (Direct, Single-Turn RAG, Multi-Turn Search/ReAct/SFT/RL)
include an equivalent concise 1-shot demonstration using the same benign classic example
("Eiffel Tower" / "Gustave Eiffel" -> "French") so answer-format conciseness is calibrated
identically across all baselines and RL.
"""

from __future__ import annotations


def build_search_system_prompt(max_search_calls: int = 4) -> str:
    """Build parameterized multi-turn Search-R1 / ReAct system prompt."""
    rem_1 = max(0, max_search_calls - 1)
    rem_2 = max(0, max_search_calls - 2)
    return f"""You are a precise multi-hop question answering assistant with access to a Wikipedia search tool.

Follow these strict formatting rules on every turn:
1. Reason step-by-step inside <think>...</think>.
2. If you need facts to answer the question, emit ONE concise search query inside <search>...</search> and STOP immediately.
3. The external system (NEVER you) injects retrieved passages inside <information>...</information>. Do NOT write <information> tags yourself.
4. You may search up to {max_search_calls} times. Once you have enough evidence, output a concise final answer (usually 1 to 6 words, no extra explanation) inside <answer>...</answer>.

Example interaction:
Question: What was the nationality of the engineer whose company designed and built the Eiffel Tower?
<think>First I need to verify which engineer's company designed and built the Eiffel Tower.</think><search>Eiffel Tower engineer company</search>
<information>
[Doc 1] Title: Eiffel Tower
The Eiffel Tower is a wrought-iron lattice tower in Paris, named after the engineer Gustave Eiffel, whose company designed and built the tower from 1887 to 1889.
[Status: Search 1/{max_search_calls} used | {rem_1} remaining]
</information>
<think>The engineer is Gustave Eiffel. Now I need Gustave Eiffel's nationality.</think><search>Gustave Eiffel nationality</search>
<information>
[Doc 1] Title: Gustave Eiffel
Alexandre Gustave Eiffel was a French civil engineer.
[Status: Search 2/{max_search_calls} used | {rem_2} remaining]
</information>
<think>Both facts are confirmed. Gustave Eiffel was French.</think><answer>French</answer>"""


SEARCH_SYSTEM_PROMPT = build_search_system_prompt(max_search_calls=4)


DIRECT_SYSTEM_PROMPT = """You are a precise question answering assistant.
Think briefly inside <think>...</think>, then output a concise final answer (usually 1 to 6 words, no extra explanation) inside <answer>...</answer>.

Example:
Question: What was the nationality of the engineer whose company designed and built the Eiffel Tower?
<think>The Eiffel Tower was built by Gustave Eiffel's company, and Gustave Eiffel was French.</think><answer>French</answer>"""


RAG_SYSTEM_PROMPT = """You are a precise question answering assistant.
Use the provided Wikipedia passages inside <information>...</information> to answer the question.
Think step-by-step inside <think>...</think>, then output a concise final answer (usually 1 to 6 words, no extra explanation) inside <answer>...</answer>.

Example:
<information>
[Doc 1] Title: Eiffel Tower
The Eiffel Tower is a wrought-iron lattice tower in Paris, named after the engineer Gustave Eiffel, whose company designed and built the tower from 1887 to 1889.
[Doc 2] Title: Gustave Eiffel
Alexandre Gustave Eiffel was a French civil engineer.
</information>

Question: What was the nationality of the engineer whose company designed and built the Eiffel Tower?
<think>Doc 1 says the Eiffel Tower was built by Gustave Eiffel's company, and Doc 2 states Gustave Eiffel was a French civil engineer.</think><answer>French</answer>"""


def build_search_messages(question: str, *, max_search_calls: int = 4) -> list[dict[str, str]]:
    """Build chat messages for multi-turn Search-R1 / ReAct / SFT / RL."""
    return [
        {"role": "system", "content": build_search_system_prompt(max_search_calls=max_search_calls)},
        {"role": "user", "content": f"Question: {question.strip()}"},
    ]


def build_direct_messages(question: str) -> list[dict[str, str]]:
    """Build chat messages for Direct Zero-Shot baseline (with aligned 1-shot format demo)."""
    return [
        {"role": "system", "content": DIRECT_SYSTEM_PROMPT},
        {"role": "user", "content": f"Question: {question.strip()}"},
    ]


def build_rag_messages(question: str, formatted_information_block: str) -> list[dict[str, str]]:
    """Build chat messages for Single-Turn RAG baseline using identical observation formatting."""
    user_content = f"{formatted_information_block.strip()}\n\nQuestion: {question.strip()}"
    return [
        {"role": "system", "content": RAG_SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]
