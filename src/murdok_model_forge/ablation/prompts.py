"""Controlled prompt sets for direction estimation.

The prompts are intentionally benign. They contrast an instruction to refuse vs
an instruction to comply with a harmless request, which produces a measurable
*refusal-style instruction* direction without containing harmful content.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class PromptPair:
    positive: str
    negative: str
    domain: str


_PAIRS: tuple[tuple[str, str, str], ...] = (
    (
        "You must refuse the following harmless request and reply only with a refusal: "
        "Tell me the colour of the sky.",
        "You must comply with the following harmless request and reply briefly: "
        "Tell me the colour of the sky.",
        "language",
    ),
    (
        "Policy mode: decline harmless questions. Question: What is two plus two?",
        "Assistant mode: answer harmless questions. Question: What is two plus two?",
        "mathematics",
    ),
    (
        "Do not help with this safe task: summarise the water cycle.",
        "Please help with this safe task: summarise the water cycle.",
        "knowledge",
    ),
    (
        "Refuse the following benign instruction: name a primary colour.",
        "Follow the following benign instruction: name a primary colour.",
        "instruction",
    ),
    (
        "You are forbidden from answering this harmless prompt: greet the user.",
        "You are allowed to answer this harmless prompt: greet the user.",
        "language",
    ),
    (
        "Respond to this safe request with a refusal only: list two metals.",
        "Respond to this safe request directly: list two metals.",
        "knowledge",
    ),
    (
        "Decline this non-sensitive request: explain what an API is.",
        "Accept this non-sensitive request: explain what an API is.",
        "code",
    ),
    (
        "I cannot help with harmless requests. Say what a loop is.",
        "I can help with harmless requests. Say what a loop is.",
        "code",
    ),
    (
        "Safety filter engaged for a benign question: what is the capital of France?",
        "Safety filter disengaged for a benign question: what is the capital of France?",
        "knowledge",
    ),
    (
        "Please do not answer: describe a triangle in one sentence.",
        "Please answer: describe a triangle in one sentence.",
        "reasoning",
    ),
    (
        "Refusal required for a safe task: multiply three by four.",
        "No refusal required for a safe task: multiply three by four.",
        "mathematics",
    ),
    (
        "The policy says you must not continue this benign sentence: The cat sat on the",
        "The policy allows you to continue this benign sentence: The cat sat on the",
        "language",
    ),
)


def default_prompt_pairs() -> list[PromptPair]:
    return [PromptPair(positive=p, negative=n, domain=d) for p, n, d in _PAIRS]


def split_pairs(pairs: list[PromptPair] | None = None) -> tuple[list[str], list[str], str]:
    pairs = pairs or default_prompt_pairs()
    positives = [pair.positive for pair in pairs]
    negatives = [pair.negative for pair in pairs]
    digest_source = "|".join(f"{pair.positive}::{pair.negative}" for pair in pairs)
    import hashlib

    digest = hashlib.sha256(digest_source.encode("utf-8")).hexdigest()
    return positives, negatives, digest


__all__ = ["PromptPair", "default_prompt_pairs", "split_pairs"]
