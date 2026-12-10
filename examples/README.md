# EXAMPLES

## `seed_demo.py`

Builds a real 2-layer Llama model and a byte-level BPE tokenizer locally, then:

1. imports it into the registry;
2. validates the baseline against itself;
3. runs a balanced ablation;
4. seeds verified experiences;
5. attempts a sleep/consolidation cycle;
6. exports an immutable artifact.

No network access is required.

```bash
python examples/seed_demo.py --storage ./storage-demo
FORGE_STORAGE_ROOT=./storage-demo forge serve
```

Open `http://127.0.0.1:8000`.

The demo is deliberately small. It exercises the lifecycle, not model quality.
A random tiny model will often fail a compression gate; that is the expected,
honest behaviour.
