# PERFORMANCE TARGETS & MEASUREMENTS

- **Host:** CPU x86_64, 4 physical / 8 logical cores, 15.4 GiB RAM, **sin GPU**.
- **Regla:** no se compara hardware distinto como si fuera homogéneo. Lo no medido se declara `NOT_MEASURED`.

---

## 1. Objetivos de ingeniería (no promesas)

| Área | Objetivo | Estado |
| :--- | :--- | :--- |
| Abliteration en modelo ≤ 1B | < 10 min CPU, RAM ≤ 8 GiB | NO_MEDIDO (sin modelo 1B) |
| TT-SVD por matriz 4096² | < 5 s CPU, sin reconstrucción densa en forward | NO_MEDIDO (solo matrices de test) |
| Compresión end-to-end ≤ 1B | < 30 min CPU | NO_MEDIDO |
| Sleep LoRA (r=8, 100 steps) | < 15 min CPU, pico ≤ 8 GiB | NO_MEDIDO |
| Inferencia tiny (2 capas) | > 100 tok/s CPU | MEDIDO ~280–370 tok/s |
| API local | < 50 ms para metadatos | MEDIDO en demo (< 10 ms) |
| UI build | < 15 s | MEDIDO 6–8 s |
| Gate | < 2 s en modelo diminuto | MEDIDO ~0.3–0.6 s |

---

## 2. Mediciones reales del demo (modelo diminuto)

Modelo Llama 2 capas, hidden 32, 41.120 parámetros, tokenizer BPE byte-level.

| Métrica | Valor | Método |
| :--- | ---: | :--- |
| Parámetros | 41.120 | `count_parameters` |
| Artefacto denso | ~171.9 KiB | `artifact_bytes` |
| Perplejidad baseline | ~321–324 | corpus fijo de 4 textos |
| Latencia forward | ~3.8–4.7 ms | batch fijo, 2 repeticiones |
| Generación streaming | ~280–370 tok/s | 8 tokens, CPU |
| Tokens/s batch | variable | medido por petición |
| Compresión planificada | 51.0 % de reducción en 4 capas | rank planner |
| Error de reconstrucción | ~74 % | **rechazado por el gate** |
| Ablation BALANCED | gate PASS en demo | métricas completas |
| Sleep (4 steps) | gate PASS; pérdida 5.7655 → 5.7709 | adapter efímero |
| Memoria episódica | 4/500 | SQLite |
| Anclas | 15 | JSONL con lock |

> El error de reconstrucción del 74 % no es un fallo oculto: es la razón por la que el gate rechaza la compresión de pesos aleatorios. Un modelo real con espectro decayente es el caso de uso; no se simula.

---

## 3. Lo que no se mide

- VRAM, kernels CUDA, throughput GPU.
- Modelos 1B/7B/13B.
- Latencia de MPO frente a `nn.Linear` en producción.
- Calidad de modelos reales ajustados.
- Coste energético.

Estos huecos están en `TECHNICAL_DEBT.md` y `RESEARCH_BACKLOG.md` con condiciones de reentrada.
