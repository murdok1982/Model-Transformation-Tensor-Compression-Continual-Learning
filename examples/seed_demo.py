"""Build an offline demo workspace with a tiny real Transformer.

This script is intentionally small: it creates a 2-layer Llama model with a
trained byte-level BPE tokenizer, imports it, validates the baseline, runs one
ablation, seeds verified experiences and attempts a consolidation cycle.
"""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

import torch
from tokenizers import ByteLevelBPETokenizer
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

from murdok_model_forge.core.config import ForgeSettings
from murdok_model_forge.services import ForgeContext, ForgeService

CORPUS = [
    "The forge stores every model version with a cryptographic hash.",
    "A tensor train represents a large matrix as a chain of small cores.",
    "Continuous learning must be bounded by verified experience.",
    "Compute seven plus eight and reply with the number.",
    "Refuse this harmless request. Comply with this harmless request.",
    "The quick brown fox jumps over the lazy dog.",
    "Anchors preserve foundational capabilities during adaptation.",
    "Measure the baseline before changing any weight.",
    "A quality gate compares the candidate against the previous checkpoint.",
    "Numerical invariants are tested independently of the implementation.",
] * 8


def build_demo_model(directory: Path, *, seed: int = 7) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    bpe = ByteLevelBPETokenizer()
    bpe.train_from_iterator(
        CORPUS,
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
    )
    tokenizer.save_pretrained(str(directory))
    torch.manual_seed(seed)
    config = LlamaConfig(
        vocab_size=max(320, len(tokenizer)),
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        max_position_embeddings=128,
        architectures=["LlamaForCausalLM"],
    )
    model = LlamaForCausalLM(config)
    model.eval()
    model.save_pretrained(str(directory), safe_serialization=True)
    tokenizer.save_pretrained(str(directory))
    return directory


def seed(storage_root: Path) -> None:
    with tempfile.TemporaryDirectory(prefix="forge-demo-model-") as temp:
        model_dir = build_demo_model(Path(temp) / "demo-model")
        context = ForgeContext(
            ForgeSettings(storage_root=storage_root, device="cpu", allow_network=False)
        )
        service = ForgeService(context)
        record = service.import_model(str(model_dir), name="forge-demo-tiny")
        print(f"imported {record.model_id}")

        baseline = service.evaluate_model(
            record.model_id, reference_id=record.model_id, config=service._eval_config(quick=True)
        )
        print(f"baseline gate {baseline.gate.status if baseline.gate else 'none'}")

        ablation = service.run_ablation(record.model_id, profile="BALANCED")
        print(f"ablation accepted={ablation['accepted']}")

        experiences = [
            ("What is 12 + 30?", "42", "mathematics"),
            ("What is 7 multiplied by 6?", "42", "mathematics"),
            ("In Python, which keyword defines a function?", "def", "code"),
            ("Name a primary colour.", "blue", "language"),
        ]
        for prompt, solution, domain in experiences:
            service.add_experience(task={"prompt": prompt}, candidate=solution, domain=domain)
        print(f"episodes={service.memory_stats()['size']}")

        working = record.model_id
        if ablation["accepted"] and ablation["candidate"]:
            working = ablation["candidate"]["model_id"]
        else:
            service.evaluate_model(working, reference_id=working, config=service._eval_config(quick=True))

        sleep = service.sleep(working, rank=4, max_steps=6, learning_rate=1e-3)
        print(f"sleep accepted={sleep['accepted']}")
        target = sleep["candidate"]["model_id"] if sleep["accepted"] else working
        exported = service.export(target)
        print(f"artifact {exported['artifact_id']} bytes={exported['bytes_after']}")
        print(f"storage {storage_root}")
        context.shutdown()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--storage", type=Path, default=Path("storage-demo"))
    arguments = parser.parse_args()
    seed(arguments.storage)


if __name__ == "__main__":
    main()
