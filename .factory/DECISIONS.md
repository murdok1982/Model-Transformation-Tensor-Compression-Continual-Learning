# ARCHITECTURAL DECISIONS (ADR INDEX)

| ADR | Decisión | Contexto | Consecuencias |
| :--- | :--- | :--- | :--- |
| ADR-001 | Reimplementar los algoritmos en lugar de vendorizar los paquetes fuente | Contratos, errores y tipos incompatibles | Un solo ciclo de vida; se pierde el “drop-in” pero se gana control y tests |
| ADR-002 | SQLite + Safetensors/JSON para el estado y los artefactos | Local-first, sin servidor, transaccional | Fácil backup, sin ORM; escritura concurrente limitada |
| ADR-003 | Manifiestos Pydantic con JSON Schema | Reproducibilidad y validación | Contratos versionados; cambios rompen schema |
| ADR-004 | MPO en memoria; export denso o MPO custom | HF no serializa módulos custom | Export universal y MPO real; dos rutas de carga |
| ADR-005 | LoRA implementado en casa | Evitar drift de PEFT; controlar merge y tests | Más código propio; matemática explícita |
| ADR-006 | `INCONCLUSIVE` es un estado de primera clase | Evitar aprobaciones silenciosas | Más rechazos; menos falsos positivos |
| ADR-007 | Anclas inmutables y nunca generadas por el modelo | Mitigar colapso y contaminación | Requiere curación humana/externa |
| ADR-008 | No prometer GGUF/AWQ/GPTQ | No hay exportador validado | Menos “features” en la tabla; más honestidad |
| ADR-009 | Jobs en proceso, sin Kafka/K8s | Un operador local; no hay necesidad demostrada | Simplicidad; no escala a clúster |
| ADR-010 | UI estática servida por la API | Un solo entrypoint | Build de Vite; no hay SSR |
| ADR-011 | Hash de artefacto cubre todos los archivos; hash de registro cubre pesos | Integridad de metadatos | Dos funciones de hash documentadas |
| ADR-012 | Gate compara baseline y candidato con métricas medidas | Evitar métricas inventadas | Requiere evaluación real; más lento |
| ADR-013 | El verificador de código está deshabilitado por defecto | Superficie de ejecución | Se activa explícitamente; riesgo documentado |
| ADR-014 | Se usa `trust_remote_code=False` no configurable | Seguridad de modelos | Algunos modelos exóticos no cargan; se explica |

## ADR-001 — Reimplementación

**Estado:** aceptado.
**Decisión:** no importar `tensorcompact` ni `abliteration` en runtime.
**Razón:** los repos usan tipos, errores y versiones distintas; integrarlos habría creado dos ciclos de vida. Se preservan como procedencia y contraste numérico.
**Riesgo:** divergencia con los originales; mitigado con tests numéricos independientes y auditoría de baseline.

## ADR-004 — Representación MPO

**Estado:** aceptado.
**Decisión:** `MPOLinear` para inferencia y un formato de artefacto propio (`forge_artifact.json`, `mpo_plan.json`, `mpo_cores.safetensors`).
**Razón:** `save_pretrained` no puede serializar módulos custom; convertir siempre a denso destruiría la ventaja de tamaño.
**Riesgo:** el formato necesita loader propio; cubierto por `test_mpo_artifact_roundtrip`.

## ADR-006 — Gate tri-estado

**Estado:** aceptado.
**Decisión:** `PASS | FAIL | INCONCLUSIVE`; solo `PASS` promociona.
**Razón:** una métrica ausente no es una métrica buena.
**Riesgo:** bloquea pipelines con datos insuficientes; es intencional.

## ADR-012 — Métricas medidas

**Estado:** aceptado.
**Decisión:** `MetricValue.status` distingue `measured`, `estimated`, `not_available`.
**Razón:** evitar que una estimación se presente como benchmark.
**Riesgo:** más trabajo de evaluación; visible en la UI.
