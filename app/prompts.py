"""Prompt templates shared by training, evaluation and the API.

There is one source of truth on purpose: a fine-tuned model only behaves well
when it sees, at serving time, exactly the prompt format it was trained on.
"""
from __future__ import annotations

LABELS: tuple[str, ...] = ("bearish", "bullish", "neutral")

SYSTEM_PROMPT = (
    "You are an analyst on a trading desk. You read one financial news headline "
    "or market post at a time and judge its likely short-term impact on the "
    "asset it mentions."
)

TASK_INSTRUCTION = "Answer with exactly one word: bearish, bullish, or neutral."


def classify_messages(headline: str, examples: list[dict] | None = None) -> list[dict]:
    """Build the chat used to classify one headline.

    `examples` are precedents retrieved from the desk's labeled archive. When
    present they are shown before the headline (retrieval-augmented few-shot).
    """
    parts: list[str] = []
    if examples:
        lines = "\n".join(f"- {ex['text']} => {ex['label']}" for ex in examples)
        parts.append("Past headlines our desk has already labeled:\n" + lines)
    parts.append(f"Headline: {headline.strip()}\n{TASK_INSTRUCTION}")
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": "\n\n".join(parts)},
    ]


def explain_messages(headline: str, label: str, examples: list[dict] | None = None) -> list[dict]:
    """Ask the general-purpose model for a one-sentence, plain-English reason."""
    context = ""
    if examples:
        context = "Similar past headlines and how our desk labeled them:\n" + "\n".join(
            f"- {ex['text']} => {ex['label']}" for ex in examples[:3]
        ) + "\n\n"
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                f"{context}Headline: {headline.strip()}\n"
                f"Our model labeled this headline {label}. In one short sentence a "
                "non-expert can follow, explain the most likely reason. Do not give "
                "investment advice."
            ),
        },
    ]


def brief_messages(items: list[dict], audience: str = "trader") -> list[dict]:
    """Ask for a short desk brief that summarizes a batch of classified headlines."""
    lines = "\n".join(
        f"- [{it['label'].upper()} {it['confidence']:.0%}] {it['headline']}" for it in items
    )
    style = (
        "Write for a busy trader: lead with the overall tone, then the two or three "
        "headlines that matter most."
        if audience == "trader"
        else "Write for someone with no finance background: plain words, no jargon."
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                "Here are today's headlines with our model's label and confidence:\n"
                f"{lines}\n\n{style} Use at most four sentences. Only use the "
                "headlines above, and do not give investment advice."
            ),
        },
    ]
