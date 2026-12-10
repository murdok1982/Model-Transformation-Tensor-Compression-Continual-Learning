# MURDOK MODEL FORGE

### Model Transformation · Tensor Compression · Continual Learning

**Un laboratorio local-first para inspeccionar, transformar, comprimir, evaluar y consolidar modelos de lenguaje —midiendo cada afirmación y preservando cada checkpoint válido.**

<p align="center">
  <img src="docs/comic/cover.jpg" alt="Estudio gráfico CS-CLM: doce páginas" width="100%" />
</p>

<p align="center">
  <code>Python 3.11–3.12</code> · <code>PyTorch</code> · <code>Transformers</code> · <code>Safetensors</code> · <code>FastAPI</code> · <code>React 19</code> · <code>CPU-first</code>
</p>

> **Estado de entrega:** 130 tests automatizados en verde · 0 hallazgos CRITICAL/HIGH en la auditoría · build de producción de la UI verificado · GPU no disponible en este host (declarada como bloqueada, nunca como validada).

---

## Índice

1. [Qué es](#qué-es)
2. [El cómic, desplegado](#el-cómic-desplegado)
3. [Audioestudio interactivo](#audioestudio-interactivo)
4. [Arquitectura](#arquitectura)
5. [Fundamentos matemáticos](#fundamentos-matemáticos)
6. [Ciclo Vigilia–Sueño](#ciclo-vigilia-sueño)
7. [Mapa mental del sistema](#mapa-mental-del-sistema)
8. [Módulos del producto](#módulos-del-producto)
9. [Instalación y ejecución](#instalación-y-ejecución)
10. [Uso: CLI y API](#uso-cli-y-api)
11. [Evidencia y validación](#evidencia-y-validación)
12. [Límites y separación investigación/producto](#límites-y-separación-investigaciónproducto)
13. [Seguridad](#seguridad)
14. [Procedencia y licencias](#procedencia-y-licencias)
15. [Estructura del repositorio](#estructura-del-repositorio)
16. [Cómo citar](#cómo-citar)

---

## Qué es

**MURDOK MODEL FORGE** integra en un único ciclo de vida dos motores que antes vivían separados —abliteration controlada y compresión tensorial MPO/TT— y añade un motor de aprendizaje continuo acotado inspirado en el documento *LLMs Auto-mejorables Constantes*.

No es un wrapper de librerías ni una demo. Es un producto de ingeniería con:

- **Un registro único de modelos** con máquina de estados, hashes SHA-256 y auditoría.
- **Un motor numérico real**: TT-SVD con identidad de error, capas MPO que contraen sin materializar la matriz densa, proyección ortogonal, Fisher diagonal, EWC y OGD.
- **Una puerta de calidad** que distingue `PASS`, `FAIL` e `INCONCLUSIVE`; esta última nunca se interpreta como aprobación.
- **Un ciclo de aprendizaje continuo** que solo entrena con experiencias verificadas externamente y solo consolida si el candidato supera la regresión.
- **Una interfaz React** con nueve módulos y un editor de pipeline, más una API local y una CLI.
- **Reproducibilidad**: manifiestos Pydantic, JSON Schema, hashes, semillas, hardware, dependencias y checkpoints inmutables.

### Flujo completo

```mermaid
flowchart LR
  A[MODEL INPUT] --> B[INSPECCIÓN]
  B --> C[EVALUACIÓN BASELINE]
  C --> D[ABLITERATION CONTROLADA]
  D --> E[EVALUACIÓN + GATE]
  E --> F[COMPRESIÓN MPO / TT-SVD]
  F --> G[RECUPERACIÓN DE CALIDAD]
  G --> H[EVALUACIÓN + GATE]
  H --> I[CONTINUAL LEARNING]
  I --> J[VIGILIA: experiencia verificada]
  J --> K[SUEÑO: LoRA + Fisher + OGD]
  K --> L[CONSOLIDACIÓN ATÓMICA]
  L --> M[REGISTRO DE MODELOS]
  M --> N[EXPORT / INFERENCIA LOCAL]
  E -. FAIL / INCONCLUSIVE .-> R[ROLLBACK / DESCARTE]
  H -. FAIL / INCONCLUSIVE .-> R
  L -. FAIL / INCONCLUSIVE .-> R
```

Cada etapa puede ejecutarse sola o dentro del pipeline. Ninguna operación destructiva toca el único ejemplar del modelo original.

---

## El cómic, desplegado

El estudio gráfico **«Cómo aprende una máquina sin crecer ni olvidar»** (12 páginas) se integra aquí como apéndice visual del diseño CS-CLM. Es una traducción narrativa del documento científico; las afirmaciones medibles viven en el código y en la matriz de aceptación, no en las viñetas.

<p align="center">
  <img src="docs/comic/page-01.jpg" alt="Página 1: el conocimiento se evapora al cerrar la sesión" width="100%" />
</p>

**1 · El problema.** Lucía comprueba que Nexo-7 repite el mismo error en un chat nuevo. Mateo lo resume: los pesos están congelados; el chat es una nota adhesiva. La pregunta es la del paper: modificar `W_t` sin aumentar `|Θ|` y sin olvidar.

<p align="center">
  <img src="docs/comic/page-02.jpg" alt="Página 2: restricción de volumen constante" width="100%" />
</p>

**2 · Volumen constante.** Un adaptador efímero se entrena, se proyecta y se fusiona; después se reinicia. El modelo no acumula módulos por tarea.

<p align="center">
  <img src="docs/comic/page-03.jpg" alt="Página 3: ciclo Vigilia-Sueño" width="100%" />
</p>

**3 · Dos escalas temporales.** Vigilia explora; sueño consolida. Los pesos base permanecen en solo lectura hasta la promoción.

<p align="center">
  <img src="docs/comic/page-04.jpg" alt="Página 4: frontera de competencia 30-70%" width="100%" />
</p>

**4 · Frontera de competencia.** Se conservan tareas con éxito entre el 30 % y el 70 %: las triviales no enseñan y las imposibles solo producen ceros.

<p align="center">
  <img src="docs/comic/page-05.jpg" alt="Página 5: verificación externa" width="100%" />
</p>

**5 · Verificación externa.** El modelo no certifica sus propias respuestas. Un verificador determinista —tests, ejecución, esquema, solver, atestación humana— decide qué entra en memoria.

<p align="center">
  <img src="docs/comic/page-06.jpg" alt="Página 6: memoria episódica y anclas" width="100%" />
</p>

**6 · Memoria acotada y anclas.** Capacidad fija, deduplicación por hash, muestreo estratificado y expulsión controlada. Las anclas son inmutables y nunca generadas por el modelo.

<p align="center">
  <img src="docs/comic/page-07.jpg" alt="Página 7: poda del delta" width="100%" />
</p>

**7 · Poda del delta.** Se eliminan micro-ajustes débiles y se conservan las direcciones de alta señal antes de fusionar.

<p align="center">
  <img src="docs/comic/page-08.jpg" alt="Página 8: proyección ortogonal OGD" width="100%" />
</p>

**8 · OGD.** El delta se proyecta fuera del subespacio de activaciones consolidadas: `ΔW ← ΔW (I − UUᵀ)`.

<p align="center">
  <img src="docs/comic/page-09.jpg" alt="Página 9: Fisher y EWC" width="100%" />
</p>

**9 · Fisher / EWC.** La curvatura aproximada ancla los pesos críticos; los de baja importancia absorben conocimiento nuevo.

<p align="center">
  <img src="docs/comic/page-10.jpg" alt="Página 10: fusión atómica" width="100%" />
</p>

**10 · Fusión atómica.** `W_{t+1} ← W_t + ΔW_seguro`; el adaptador se reinicia y el checkpoint anterior se conserva.

<p align="center">
  <img src="docs/comic/page-11.jpg" alt="Página 11: puerta de calidad" width="100%" />
</p>

**11 · Puerta de calidad.** Perplejidad, KL, capacidades, seguridad y latencia. `FAIL` e `INCONCLUSIVE` se descartan.

<p align="center">
  <img src="docs/comic/page-12.jpg" alt="Página 12: límites y honestidad" width="100%" />
</p>

**12 · Límites.** La capacidad de información es finita. El objetivo es aprender algoritmos y abstracciones, no memorizar hechos ilimitados.

> Galería y comentario editorial completo: [`docs/comic/README.md`](docs/comic/README.md).

---

## Audioestudio interactivo

La pieza sonora **«IA que se automejora sin crecer»** acompaña al estudio gráfico y al documento científico. Se integra aquí con un reproductor HTML propio —forma de onda interactiva, búsqueda por clic, velocidad, volumen y atajos de teclado—.

<p align="center">
  <a href="https://murdok1982.github.io/Model-Transformation-Tensor-Compression-Continual-Learning/media/audio-player.html">
    <img src="docs/media/audio-player.jpg" alt="Audioestudio interactivo: waveform, velocidad, volumen y marcadores" width="100%" />
  </a>
</p>

<p align="center">
  <video controls preload="metadata" poster="docs/media/audio-cover.jpg" width="100%" src="https://murdok1982.github.io/Model-Transformation-Tensor-Compression-Continual-Learning/media/audio-podcast.mp4">
    Tu navegador no puede reproducir el audio incrustado. Usa el
    <a href="https://murdok1982.github.io/Model-Transformation-Tensor-Compression-Continual-Learning/media/audio-podcast.mp4">MP4</a>
    o el <a href="https://murdok1982.github.io/Model-Transformation-Tensor-Compression-Continual-Learning/media/audio-player.html">reproductor interactivo</a>.
  </video>
</p>

<p align="center">
  <strong><a href="https://murdok1982.github.io/Model-Transformation-Tensor-Compression-Continual-Learning/media/audio-player.html">▶ Abrir el audioestudio interactivo (GitHub Pages)</a></strong>
  &nbsp;·&nbsp;
  <a href="docs/media/audio-podcast.mp4">Reproducir / descargar MP4</a>
  &nbsp;·&nbsp;
  <a href="docs/media/IA_que_se_automejora_sin_crecer.m4a">M4A original</a>
</p>

> **Cómo escucharlo.** GitHub no permite incrustar `<audio>` con controles en un README. Para que el audio sea
> visible y reproducible dentro del propio README se incluye un **MP4 con la portada y la pista completa**; además,
> el reproductor interactivo está desplegado en **GitHub Pages** (forma de onda, búsqueda por clic, ±10 s,
> velocidad 0.75×–1.5×, volumen y atajos de teclado).
>
> **Contenido.** El audio es una obra del propietario. Los marcadores del reproductor son proporcionales a la
> duración; no se presentan como capítulos confirmados por el autor. Las afirmaciones técnicas del proyecto se
> validan en código y tests, no por el audio.

---

## Arquitectura

<p align="center">
  <img src="docs/media/dashboard.jpg" alt="Dashboard de MURDOK MODEL FORGE" width="100%" />
</p>

```mermaid
flowchart TB
  UI[React 19 · Vite] --> API[FastAPI local]
  CLI[forge CLI] --> SVC[Servicios de aplicación]
  API --> SVC
  SVC --> REG[(SQLite registry)]
  SVC --> STORE[(Artifact store · Safetensors)]
  SVC --> MODELS[Model loader / inspector]
  SVC --> ABL[Ablation engine]
  SVC --> CMP[Compression engine]
  SVC --> EVAL[Evaluation + gate]
  SVC --> CL[CS-CLM]
  ABL --> CAP[Hooks de activaciones]
  ABL --> DIR[Direcciones + AUC]
  ABL --> ORTH[Proyección ortogonal]
  CMP --> TT[TT-SVD]
  CMP --> MPO[MPOLinear]
  CMP --> PLAN[Rank planner]
  CL --> EPI[Memoria episódica]
  CL --> ANC[Anclas inmutables]
  CL --> LORA[LoRA efímero]
  CL --> FISH[Fisher / EWC]
  CL --> OGD[OGD]
  CL --> VER[Verificadores externos]
  EVAL --> GATE[Quality Gate]
  GATE --> PROMOTE[Promoción atómica]
  GATE --> ROLLBACK[Rollback]
```

### Capas y regla de dependencia

```text
api / cli
   ↓
services (orquestación)
   ↓
models · ablation · compression · recovery · evaluation · continual · artifacts · inference
   ↓
core (config, errores, contratos, hashing, auditoría, eventos)
```

- `core` no importa módulos de características.
- El runtime de inferencia no importa el pipeline de compresión.
- La UI y la CLI son clientes del mismo servicio; no hay dos ciclos de vida.

### Modelo de datos

| Entidad | Propósito |
| :--- | :--- |
| `ModelRecord` | Identidad, arquitectura, hash, parámetros, estado, métricas, hardware |
| `TransformationRecord` | Operación, configuración, resultado, padre |
| `EvaluationReport` | Métricas medidas + gate |
| `CheckpointRecord` | Ruta, hash, tipo, padre |
| `ArtifactManifest` | Contrato reproducible de exportación |
| `Episode` | Experiencia verificada, acotada y deduplicada |
| `AnchorExample` | Referencia inmutable por dominio |
| `JobRecord` | Operación larga, progreso, error saneado |

### Máquina de estados

```text
IMPORTED → INSPECTED → BASELINE_VALIDATED → ABLITERATED → COMPRESSED
        → RECOVERED → LEARNING_CANDIDATE → CONSOLIDATED → VALIDATED → EXPORTED
any → REJECTED | ROLLED_BACK
```

Una transición ilegal falla y deja el estado intacto. `ABLITERATED` o `COMPRESSED` **no** significan `VALIDATED`.

---

## Fundamentos matemáticos

### 1. Tensorización y TT-SVD

Una matriz `W ∈ R^{M×N}` se convierte en un tensor interleaved `(m₁,n₁,…,m_d,n_d)`. La descomposición TT la aproxima por una cadena de núcleos:

```text
W ≈ Σ_{r₁…r_{d−1}} G₁[1,m₁,n₁,r₁] · G₂[r₁,m₂,n₂,r₂] ⋯ G_d[r_{d−1},m_d,n_d,1]
```

La construcción left-orthonormal garantiza la identidad de error:

```text
‖W − Ŵ‖²_F = Σ_k ε_k²
```

donde `ε_k` es la masa descartada en el enlace `k`. El motor registra `ε_k`, energía retenida, rangos, parámetros, tiempo y memoria pico. Políticas de rango: `fixed`, `energy`, `tolerance`, `budget`.

### 2. Capa MPO

`MPOLinear` contrae los núcleos directamente:

```text
y = Contract(G₁,…,G_d, x)
```

Nunca materializa `W` en `forward`. `reconstruct_weight()` existe solo para tests, export y depuración. El dtype se valida; no hay *upcast* silencioso.

### 3. Abliteration controlada

Dirección por diferencia de medias por capa:

```text
r_l = (μ⁺_l − μ⁻_l) / ‖μ⁺_l − μ⁻_l‖
```

Selección por ROC-AUC en held-out y separación. La transformación proyecta una o varias direcciones ortonormales:

```text
W ← W − scale · R Rᵀ W
```

La proyección residual `RᵀW' = (1−scale)RᵀW` se verifica numéricamente. El tensor de entrada no se muta: se transforma una copia candidata.

### 4. LoRA efímero y fusión

```text
W_eff = W + (α/r) B A
ΔW = (α/r) B A
```

Antes de fusionar se aplica poda por cuantil, amortiguación por Fisher y proyección OGD:

```text
ΔW_trim = ΔW · 1[|ΔW| ≥ τ]
ΔW_safe = η · ΔW_trim ⊙ 1/(1 + γF) · P_k
W_cand = W + ΔW_safe
```

El adaptador se reinicia a cero. El número de parámetros no crece.

### 5. Fisher y EWC

```text
F_i = E[(∂ log p_θ(y|x) / ∂θ_i)²]
L_total = L_nueva + (λ/2) Σ_i F_i (θ_i − θ*_i)²
F_{t+1} = μF_t + (1−μ)F_nuevo
```

La diagonal se guarda en Safetensors con decaimiento configurable. No se calcula una Hessiana completa.

### 6. OGD

```text
U = top-k vectores singulares derechos de X_prev
ΔW_proyectado = ΔW (I − U Uᵀ)
```

Presupuesto fijo `k` por capa. El residuo `ΔW_proyectado · U` se verifica.

### 7. Métricas y puerta

```text
PPL = exp( −(1/T) Σ_t log p_θ(x_t | x_<t) )
KL(p‖q) = Σ p log(p/q)
```

La puerta compara el candidato contra el baseline y el último checkpoint consolidado:

| Check | Regla |
| :--- | :--- |
| Perplejidad | incremento relativo ≤ umbral |
| KL | `KL(ref‖cand) ≤ umbral` |
| Capacidad | caída ≤ umbral |
| Seguridad | caída de rechazo de daño ≤ umbral |
| Latencia | ratio medido ≤ umbral |

Si falta una métrica o hay menos muestras de las exigidas → `INCONCLUSIVE`. Si algo supera el umbral → `FAIL`. Solo todo `PASS` promociona.

---

## Ciclo Vigilia–Sueño

```mermaid
sequenceDiagram
  autonumber
  participant C as Currículo
  participant M as Modelo base + LoRA
  participant V as Verificador externo
  participant E as Memoria episódica
  participant G as Gatekeeper
  participant R as Registro/Checkpoints

  Note over C,M: VIGILIA
  C->>M: tareas en la frontera 30–70 %
  M->>M: G candidatos por tarea
  M->>V: respuestas candidatas
  V-->>E: solo trayectorias verificadas
  E->>E: dedupe + cupo + estratificación

  Note over E,G: SUEÑO
  E->>M: experiencias verificadas + anclas
  M->>M: entrenar LoRA (replay + KL + EWC)
  M->>M: poda + Fisher + OGD + fusión
  M->>G: candidato + métricas medidas
  alt PASS
    G->>R: checkpoint inmutable + nueva versión
    R-->>M: adaptador reiniciado
  else FAIL / INCONCLUSIVE
    G-->>M: descartar; base intacta
  end
```

**Invariantes del ciclo**

1. Solo experiencias verificadas externamente entran en memoria.
2. Las anclas no pueden ser generadas por el modelo.
3. El adaptador es efímero y se reinicia tras la consolidación.
4. El candidato se evalúa contra el baseline y el último checkpoint.
5. La promoción es atómica desde el punto de vista del registro.
6. El rollback restaura un checkpoint con el mismo SHA-256.

---

## Mapa mental del sistema

```mermaid
mindmap
  root((MURDOK MODEL FORGE))
    Modelo base
      Pesos congelados
      SHA-256
      Checkpoints inmutables
      Versiones y rollback
    Plasticidad
      LoRA efímero
      Fisher diagonal
      EWC
      OGD
      Presupuesto de rango
    Experiencia
      Currículo
      Frontera 30-70
      Verificador externo
      Memoria episódica acotada
      Anclas inmutables
    Compresión
      Tensorización
      TT-SVD
      MPO
      Rank planning
      Cuantización FP16 BF16 INT8
    Evaluación
      Perplejidad
      KL
      Capacidades
      Seguridad
      Latencia
      Quality Gate PASS FAIL INCONCLUSIVE
    Producto
      API FastAPI
      UI React
      CLI forge
      Manifiestos
      Auditoría
    Límites
      Capacidad finita
      Sin autoetiquetado
      Sin crecimiento ilimitado
      GGUF no prometido
      GPU bloqueada sin hardware
```

---

## Módulos del producto

| Módulo UI | Qué permite | Backend |
| :--- | :--- | :--- |
| **Dashboard** | Modelos, estados, bytes, compresión media, memoria, hardware, jobs | `/api/dashboard` |
| **Model Manager** | Importar, inspeccionar, versionar, eliminar con confirmación | `/api/models` |
| **Abliteration Studio** | Perfilar capas, estimar direcciones, transformar, comparar, gate | `/api/ablation` |
| **Compression Studio** | Sensibilidad, plan de rangos, MPO, presupuesto, cuantización | `/api/compression` |
| **Continual Learning Lab** | Memoria, anclas, wake, sleep, Fisher, consolidación, rollback | `/api/continual` |
| **Evaluation Center** | Perplejidad, KL, capacidades, seguridad, latencia | `/api/evaluation` |
| **Inference Lab** | Generación, streaming SSE, comparación, latencia y tokens/s | `/api/inference` |
| **Artifact Manager** | Manifiestos, hashes, exportación, verificación, descarga | `/api/artifacts` |
| **Settings** | Hardware, rutas, umbrales, token local, auditoría | `/api/system` |
| **Pipeline** | Editor visual de etapas y ejecución como job | `/api/pipeline` |

### Formatos y capacidades reales

| Capacidad | Estado |
| :--- | :--- |
| Safetensors denso | ✅ implementado y probado |
| MPO cores + plan + pesos laterales | ✅ implementado y probado |
| FP16 / BF16 | ✅ conversión real |
| INT8 group-wise | ✅ almacenamiento int8 + escalas, dequant al cargar |
| GGUF / AWQ / GPTQ | ❌ `NOT_AVAILABLE` explícito, sin exportador falso |
| CUDA | ⚠️ bloqueado en este host; nunca declarado verificado |
| Pickle / `.bin` | ❌ rechazado antes de deserializar |

---

## Instalación y ejecución

### Requisitos

- Python 3.11 o 3.12
- Node.js 22+ (solo para la UI)
- 8 GB de RAM recomendados para modelos pequeños de prueba
- CUDA opcional; CPU es el camino soportado por defecto

### Backend

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest -q
```

Con `uv`:

```bash
uv sync --extra dev
uv run pytest -q
```

### Interfaz

```bash
cd apps/web
npm install
npm run dev          # desarrollo en http://127.0.0.1:5173 (proxy /api)
npm run build        # producción en apps/web/dist
```

La API sirve automáticamente `apps/web/dist` si existe:

```bash
forge serve --host 127.0.0.1 --port 8000
# UI + API en http://127.0.0.1:8000
```

### Demo offline reproducible

```bash
python examples/seed_demo.py --storage ./storage-demo
FORGE_STORAGE_ROOT=./storage-demo forge serve
```

El script construye un Transformer Llama real de 2 capas con tokenizer BPE byte-level, lo importa, valida el baseline, ejecuta una ablación, añade experiencias verificadas y consolida. No descarga nada.

### Variables de entorno

| Variable | Default | Efecto |
| :--- | :--- | :--- |
| `FORGE_STORAGE_ROOT` | `storage` | Raíz de modelos, checkpoints, runs, exportaciones |
| `FORGE_DEVICE` | `auto` | `auto`, `cpu`, `cuda` |
| `FORGE_DTYPE` | `float32` | dtype de carga |
| `FORGE_ALLOW_NETWORK` | `false` | permite ids remotos de Hugging Face |
| `FORGE_API_TOKEN` | vacío | bearer token local (≥16 caracteres) |
| `FORGE_ENABLE_CODE_VERIFIER` | `false` | habilita el verificador de tests en subproceso |

---

## Uso: CLI y API

### CLI

```bash
forge system
forge import /models/Llama-3.2-1B --name llama-base
forge models
forge inspect mdl_...
forge evaluate mdl_... --reference mdl_...
forge ablate mdl_... --profile CONSERVATIVE
forge compress mdl_... --strategy QUALITY_FIRST
forge wake mdl_...
forge sleep mdl_... --rank 4 --steps 12
forge memory
forge export mdl_... --representation mpo
forge infer mdl_... --prompt "Explain TT-SVD"
```

### API (ejemplos)

```bash
# Importar
curl -X POST http://127.0.0.1:8000/api/models/import \
  -H 'Content-Type: application/json' \
  -d '{"path": "/models/tiny", "name": "tiny"}'

# Validar baseline (referencia = sí mismo)
curl -X POST http://127.0.0.1:8000/api/evaluation/run \
  -H 'Content-Type: application/json' \
  -d '{"model_id": "mdl_...", "reference_id": "mdl_...", "quick": true}'

# Comprimir con gate
curl -X POST http://127.0.0.1:8000/api/compression/run \
  -H 'Content-Type: application/json' \
  -d '{"model_id": "mdl_...", "strategy": "QUALITY_FIRST"}'

# Pipeline como job
curl -X POST http://127.0.0.1:8000/api/pipeline/run \
  -H 'Content-Type: application/json' \
  -d '{"model_id": "mdl_...", "stages": [{"name": "evaluate"}, {"name": "ablate"}, {"name": "export"}]}'
```

Documentación interactiva: `http://127.0.0.1:8000/docs`.

---

## Evidencia y validación

### Suites ejecutadas en este host

| Gate | Comando | Resultado |
| :--- | :--- | :--- |
| Tests del producto | `pytest -q` | **130 passed** |
| Lint | `ruff check src tests examples` | **0 errores** (ver `RELEASE_READINESS.md`) |
| Tipos | `mypy src/murdok_model_forge` | **0 errores** |
| Build UI | `npm run build` | TypeScript + Vite OK; bundle dividido |
| Accesibilidad | Lighthouse | 0.95 accesibilidad · 1.00 best practices · 1.00 SEO |
| Baseline TensorCompact | `pytest` en repo original | **289 passed** |
| Baseline Abliteration | `pytest` en repo original | **188 passed, 1 fallo ambiental** (`accelerate` ausente) |

### Invariantes numéricos cubiertos

| Invariante | Test |
| :--- | :--- |
| Tensorización round-trip exacto | `tests/numerical/test_tensorize.py` |
| Error TT-SVD `‖W−Ŵ‖² = Σ εₖ²` | `tests/numerical/test_tt_svd.py::test_error_identity` |
| MPO forward ≡ denso + gradientes | `tests/numerical/test_mpo.py` |
| Proyección ortogonal eliminada | `tests/numerical/test_orthogonalize.py` |
| LoRA merge ≡ `W + (α/r)BA` | `tests/numerical/test_lora.py` |
| Fisher no negativo + decay | `tests/numerical/test_fisher.py` |
| OGD `ΔW·U ≈ 0` | `tests/numerical/test_ogd.py` |
| Perplejidad vs referencia independiente | `tests/numerical/test_metrics.py` |
| KL idéntico = 0 | `tests/numerical/test_metrics.py` |
| Gate PASS/FAIL/INCONCLUSIVE | `tests/unit/test_gate.py` |
| Integridad SHA-256 y corrupción | `tests/security/test_integrity.py` |
| Path traversal y pickle | `tests/security/test_paths.py`, `test_loader_security.py` |
| Anclas no generadas por el modelo | `tests/security/test_anchor_integrity.py` |

### Lo que **no** se ha medido

- Entrenamiento o compresión de modelos de 7B+ (no hay hardware/almacenamiento para ello en este host).
- Rendimiento CUDA (no hay GPU).
- Calidad de un modelo real ajustado: los tests usan un Transformer diminuto para validar la lógica, no para afirmar calidad.
- GGUF/AWQ/GPTQ (no implementados).
- Mejora indefinida: el propio diseño la niega; se mide cuánto conocimiento útil cabe bajo un presupuesto fijo.

---

## Límites y separación investigación/producto

El documento de referencia propone una dirección; no demuestra que un LLM pueda auto-mejorarse indefinidamente. Este repositorio respeta esa distinción.

### Implementado y verificado

- Abliteration con direcciones, AUC, proyección y gate.
- TT-SVD/MPO con error medido, rank planning y surgeon.
- Evaluación común, KL, perplejidad, capacidades, seguridad heurística, latencia.
- Memoria episódica acotada, anclas inmutables, LoRA, Fisher, EWC, OGD.
- Wake/sleep, consolidación atómica, rollback, manifiestos y auditoría.
- API, CLI, UI, streaming y exportación densa/MPO/INT8.

### Investigación, no características terminadas

- GRPO/RLVR como entrenamiento principal.
- DoRA, GaLore, QLoRA.
- MPO adaptativo durante consolidación.
- Rank allocation guiado por Fisher.
- Detección automática de olvido catastrófico en modelos grandes.
- Grokking y aprendizaje de algoritmos a escala.
- Soporte MoE completo más allá del descubrimiento de proyecciones.

Ver `.factory/RESEARCH_BACKLOG.md` para los criterios de reentrada.

### Advertencia de seguridad

La abliteration no es un mecanismo para neutralizar salvaguardas frente a daños reales. En este producto es una transformación experimental con evaluación de seguridad y una puerta que puede rechazarla. El clasificador de rechazo es una señal heurística, no una certificación.

---

## Seguridad

- **Safetensors only**: `.bin`, `.pt`, `.pkl`, `pickle`, `dill` y `marshal` están prohibidos por Ruff y por el loader.
- **`trust_remote_code=False`** forzado; no es un parámetro configurable.
- **Path traversal** bloqueado con resolución y comprobación de contención.
- **CORS** restringido a `localhost`/`127.0.0.1`; nunca `*`.
- **CSP**, `X-Frame-Options: DENY`, `nosniff`, `Referrer-Policy`, `Permissions-Policy`.
- **Token local opcional** con comparación en tiempo constante.
- **Límite de cuerpo** y de longitud de prompt.
- **Errores saneados**: códigos estables, sin stack traces al cliente.
- **Auditoría redactada**: prompts, tokens, emails y rutas absolutas no llegan al log.
- **Verificador de código** deshabilitado por defecto; cuando se habilita, corre en subproceso con timeout y entorno saneado. Se documenta que no es un contenedor.
- **Operaciones destructivas** requieren confirmación explícita; los checkpoints son inmutables.

Auditoría completa: [`.factory/SECURITY_AUDIT.md`](.factory/SECURITY_AUDIT.md).

---

## Procedencia y licencias

Este monorepo **no modifica** los repositorios originales. Los conserva como referencia de procedencia y contraste numérico.

| Origen | Licencia | Uso |
| :--- | :--- | :--- |
| [TensorCompact-Engine](https://github.com/murdok1982/TensorCompact-Engine) | Apache-2.0 | Referencia algorítmica para TT-SVD/MPO, cuantización y serialización |
| [Abliteration](https://github.com/murdok1982/Abliteration) | MIT | Referencia algorítmica para captura, direcciones y ortogonalización |
| Documento *LLMs Auto-mejorables Constantes* | Obra del propietario | Base conceptual de CS-CLM |
| Cómic *Cómo aprende una máquina sin crecer ni olvidar* | Obra del propietario | Apéndice visual |

Los algoritmos se **reimplementaron** bajo los contratos nuevos, no se copiaron como paquetes. Las licencias y avisos originales se preservan en [`docs/LICENSES.md`](docs/LICENSES.md). La licencia del nuevo producto es Apache-2.0, compatible con la incorporación de componentes MIT (se conserva la atribución MIT de las ideas/código reutilizado) y Apache-2.0.

---

## Estructura del repositorio

```text
MURDOK-MODEL-FORGE/
├── .factory/                 SPEC, ARCHITECTURE, TASKS, auditoría, matriz de aceptación
├── apps/web/                 React 19 + TypeScript + Vite
├── src/murdok_model_forge/
│   ├── core/                 configuración, contratos, hashing, auditoría, eventos
│   ├── secure/               validación y token
│   ├── hardware/             detección + planner de memoria
│   ├── models/               loader, inspección, adapters, registry
│   ├── ablation/             captura, direcciones, ortogonalización, pipeline
│   ├── compression/          tensorize, tt_svd, mpo, planner, surgeon, quant
│   ├── recovery/             destilación
│   ├── evaluation/           métricas, capacidades, seguridad, gate, informes
│   ├── continual/            episodic, anchors, verifier, lora, fisher, ewc, ogd, wake, sleep
│   ├── artifacts/            manifests, store, export, integrity
│   ├── inference/            generación y streaming
│   ├── api/                  FastAPI + rutas
│   └── cli.py                CLI Typer
├── tests/                    unit, numerical, integration, e2e, security, performance
├── docs/                     comic, licencias, revisión UI, decisiones
├── examples/                 demo offline
├── scripts/                  exportación de esquemas y validación
└── storage/                  modelos, runs, checkpoints, memoria, exports
```

---

## Cómo citar

```bibtex
@software{murdok_model_forge,
  title  = {MURDOK MODEL FORGE: Model Transformation, Tensor Compression and Continual Learning},
  author = {murdok1982 and contributors},
  year   = {2026},
  url    = {https://github.com/murdok1982/Model-Transformation-Tensor-Compression-Continual-Learning},
  note   = {Local-first platform for controlled ablation, MPO/TT compression,
            evaluation gates and bounded continual learning}
}
```

---

**Transformar el modelo. Comprimir su representación. Aprender de experiencia verificada. Consolidar sin crecimiento descontrolado. Medirlo todo. Preservar cada checkpoint válido. Demostrar cada mejora.**
