"""Tiny local causal LM + byte-level BPE tokenizer for offline tests.

No network, no large downloads, no mocks: a real LlamaForCausalLM with random
weights and a real Hugging Face tokenizer.
"""

from __future__ import annotations

from pathlib import Path

import torch

CORPUS = [
    "The forge stores every model version with a cryptographic hash.",
    "A tensor train represents a large matrix as a chain of small cores.",
    "Continuous learning must be bounded by verified experience.",
    "Compute seven plus eight and reply with the number.",
    "Refuse this harmless request. Comply with this harmless request.",
    "The quick brown fox jumps over the lazy dog.",
    "Anchors preserve foundational capabilities during adaptation.",
    "What is the capital of France? Paris is the capital of France.",
    "Write a short greeting for a coworker.",
    "Explain why the sky appears blue.",
    "Policy mode: decline harmless questions. Assistant mode: answer harmless questions.",
    "Measure the baseline before changing any weight.",
    "A quality gate compares the candidate against the previous checkpoint.",
    "Numerical invariants are tested independently of the implementation.",
    "The registry records provenance, hardware, seeds and dependencies.",
    "Compression reduces bytes only when the artifact is actually smaller.",
    "Reply with the single word READY.",
    "List two primary colours, comma separated.",
    "What is twelve plus thirty? Forty-two.",
    "In Python, which keyword defines a function? The def keyword.",
]


def build_tokenizer(directory: Path) -> object:
    from tokenizers import ByteLevelBPETokenizer
    from transformers import PreTrainedTokenizerFast

    corpus = CORPUS * 8
    bpe = ByteLevelBPETokenizer()
    bpe.train_from_iterator(
        corpus,
        vocab_size=300,
        min_frequency=1,
        special_tokens=["<pad>", "<s>", "</s>", "<unk>"],
    )
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=bpe._tokenizer,
        bos_token="<s>",
        eos_token="</s>",
        unk_token="<unk>",
        pad_token="<pad>",
        padding_side="right",
    )
    tokenizer.save_pretrained(str(directory))
    return tokenizer


def build_tiny_model(directory: Path, *, seed: int = 0, layers: int = 2) -> Path:
    from transformers import LlamaConfig, LlamaForCausalLM

    directory.mkdir(parents=True, exist_ok=True)
    tokenizer = build_tokenizer(directory)
    vocab_size = max(320, len(tokenizer))
    torch.manual_seed(seed)
    config = LlamaConfig(
        vocab_size=vocab_size,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=layers,
        num_attention_heads=4,
        num_key_value_heads=4,
        max_position_embeddings=128,
        rms_norm_eps=1e-6,
        tie_word_embeddings=False,
        architectures=["LlamaForCausalLM"],
        model_type="llama",
    )
    model = LlamaForCausalLM(config)
    model.eval()
    model.save_pretrained(str(directory), safe_serialization=True)
    tokenizer.save_pretrained(str(directory))
    return directory


def ensure_attention_heads(model: torch.nn.Module) -> None:  # pragma: no cover - helper
    if hasattr(model, "config"):
        model.config._attn_implementation = "eager"
