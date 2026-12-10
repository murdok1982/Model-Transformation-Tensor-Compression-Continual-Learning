# INTEGRATION MATRIX

| Subsistema | Origen | Acción | Estado | Evidencia / módulo destino |
| :--- | :--- | :--- | :--- | :--- |
| Abliteration (direcciones, ortogonalización) | Abliteration | Integrar y refactorizar | IMPLEMENTED | `ablation/` |
| Captura de activaciones | Abliteration | Integrar, unificar contrato por capa | IMPLEMENTED | `ablation/capture.py` |
| Descubrimiento de proyecciones residuales | Abliteration | Integrar, soportar MoE y pesos atados | IMPLEMENTED | `models/adapters.py` |
| Evaluación de rechazos | Abliteration | Integrar como señal heurística, no como gate único | IMPLEMENTED | `evaluation/safety.py` |
| TT-SVD | TensorCompact | Integrar, desacoplar tipos | IMPLEMENTED | `compression/tt_svd.py` |
| Tensorización / padding | TensorCompact | Integrar convención normativa | IMPLEMENTED | `compression/tensorize.py` |
| MPO / MPOLinear | TensorCompact | Integrar, forward sin materializar denso | IMPLEMENTED | `compression/mpo.py` |
| Búsqueda de factorizaciones | TensorCompact | Integrar versión acotada y auditable | IMPLEMENTED | `compression/shape_search.py` |
| Sensitivity profiling | TensorCompact | Integrar; proxy norm + activaciones | IMPLEMENTED | `compression/sensitivity.py` |
| Rank planning | TensorCompact | Nuevo planificador por sensibilidad y presupuesto | IMPLEMENTED | `compression/rank_planner.py` |
| Cuantización | TensorCompact + nuevo | FP16/BF16/INT8 reales; GGUF no prometido | IMPLEMENTED (GGUF: NOT_AVAILABLE) | `compression/quantization.py` |
| Recuperación de calidad | TensorCompact | Destilación + calibración acotada | IMPLEMENTED | `recovery/distillation.py` |
| Model loader | Ambos | Adaptador común HF/local/safetensors | IMPLEMENTED | `models/loader.py` |
| Model registry | Ambos (parcial) | Registro único SQLite + máquina de estados | IMPLEMENTED | `models/registry.py` |
| Artifacts / manifiestos / hashes | Ambos | Contrato Pydantic + almacén inmutable | IMPLEMENTED | `artifacts/` |
| Evaluation engine | Ambos | Motor común perplexity/KL/capacidades/regresión | IMPLEMENTED | `evaluation/` |
| CLI | Ambos | CLI única `forge` | IMPLEMENTED | `cli.py` |
| API | Nuevo | FastAPI local-first | IMPLEMENTED | `api/` |
| UI | Nuevo | React + Vite, 9 módulos | IMPLEMENTED | `apps/web/` |
| Continual learning | Paper + nuevo | CS-CLM acotado: wake/sleep/EWC/OGD/gate | IMPLEMENTED | `continual/` |
| Inference | TensorCompact + nuevo | Generación HF y streaming SSE | IMPLEMENTED | `inference/` |
| Verificador externo | Paper + nuevo | AST math, schema, unit-test runner | IMPLEMENTED | `continual/verifier.py` |
| Memoria episódica | Paper + nuevo | SQLite acotada, dedupe, estratificada | IMPLEMENTED | `continual/episodic.py` |
| Memoria de anclas | Paper + nuevo | Corpus inmutable por dominio | IMPLEMENTED | `continual/anchors.py` |
| RLVR / GRPO | Paper | No implementado como requisito inicial | RESEARCH | `RESEARCH_BACKLOG.md` |
| GGUF / AWQ / GPTQ | TensorCompact | Sin exportador validado → no se promete | NOT_AVAILABLE | `compression/quantization.py` |
| GPU kernels | TensorCompact | Sin CUDA en el host → bloqueado | BLOCKED (hardware) | `PERFORMANCE_TARGETS.md` |

## Reglas de integración

1. Ningún módulo del nuevo producto importa `tensorcompact` ni `abliteration` en tiempo de ejecución. Los algoritmos se reimplementan bajo los contratos nuevos; los repos originales quedan como procedencia y contraste numérico.
2. Todo artefacto atravesa el mismo `ArtifactManifest` y la misma verificación SHA-256.
3. Toda operación destructiva requiere checkpoint previo y confirmación explícita en la API.
4. Una transformación no implica validación: los estados `ABLITERATED`/`COMPRESSED` no equivalen a `VALIDATED`.
5. Los resultados no medidos se etiquetan `NOT_MEASURED`; nunca se rellenan con estimaciones.
