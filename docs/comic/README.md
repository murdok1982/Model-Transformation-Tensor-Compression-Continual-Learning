# Estudio gráfico — *Cómo aprende una máquina sin crecer ni olvidar*

**Autoría del material original:** murdok1982 · documento aportado por el propietario.
**Integración editorial:** MURDOK MODEL FORGE · apéndice visual del *README*.

Este cómic de doce páginas traduce a narrativa gráfica la arquitectura **CS-CLM** (Constant-Size Continual Learning Model): un modelo que aprende de experiencias verificadas, consolida el conocimiento en sus pesos existentes y se niega a crecer en parámetros o a degradar sus capacidades sin pasar una puerta de calidad.

> **Nota científica.** El cómic es una pieza de comunicación, no una fuente de resultados experimentales. Las afirmaciones cuantitativas del producto están en `README.md` y en `.factory/ACCEPTANCE_MATRIX.md`; aquí solo se ilustra el diseño.

---

## Galería completa

### 1. El problema: el conocimiento se evapora al cerrar la sesión

![Página 1](page-01.jpg)

Lucía Navarro, ingeniera de IA, comprueba que Nexo-7 repite el mismo error en un chat nuevo. Mateo Soler, arquitecto de sistemas, lo resume: los pesos están congelados y el chat es una nota adhesiva. La pregunta que abre el cómic es exactamente la del documento científico: **¿cómo modificar `W_t` sin aumentar `|Θ|` y sin olvidar?**

---

### 2. La restricción de volumen constante

![Página 2](page-02.jpg)

La solución no es añadir otro adaptador permanente por tarea. Es un **adaptador efímero** que se entrena, se proyecta, se fusiona y se reinicia. El volumen del modelo permanece constante tras cada ciclo.

---

### 3. El ciclo Vigilia–Sueño

![Página 3](page-03.jpg)

Dos escalas temporales: exploración durante la vigilia, consolidación durante el sueño. El modelo base permanece en **solo lectura** hasta que el candidato supera la puerta.

---

### 4. Vigilia: la frontera de competencia

![Página 4](page-04.jpg)

Se generan varias trayectorias por tarea y se conservan las que caen en la **frontera del 30–70 % de éxito**. Las tareas triviales no aportan gradiente; las imposibles solo aportan ceros.

---

### 5. Verificación externa

![Página 5](page-05.jpg)

Ninguna respuesta entra en memoria porque el propio modelo la declare correcta. Un verificador externo —tests, ejecución, solver, esquema, atestación humana— decide. Es la defensa contra el *model collapse* y el *reward hacking*.

---

### 6. Memoria episódica acotada

![Página 6](page-06.jpg)

La memoria no crece sin límite: capacidad fija, deduplicación por hash, muestreo estratificado y expulsión controlada. Las **anclas** son inmutables y nunca generadas por el modelo.

---

### 7. Poda del delta

![Página 7](page-07.jpg)

Antes de fusionar, el delta se poda: se eliminan micro-ajustes débiles y se conservan las direcciones de alta señal. Sin ruido aleatorio, la interferencia cae en picado.

---

### 8. Proyección ortogonal (OGD)

![Página 8](page-08.jpg)

El delta se proyecta fuera del subespacio de activaciones consolidadas: `ΔW ← ΔW (I − UUᵀ)`. Las salidas anteriores quedan casi invariantes sin añadir parámetros.

---

### 9. Fisher y consolidación elástica (EWC)

![Página 9](page-09.jpg)

La diagonal de Fisher aproxima la curvatura: los pesos importantes para competencias previas se anclan; los de baja curvatura absorben conocimiento nuevo. La EWC penaliza el movimiento en las direcciones críticas.

---

### 10. Fusión atómica

![Página 10](page-10.jpg)

`W_{t+1} ← W_t + ΔW_seguro`. El adaptador se reinicia. El número de parámetros no cambia. El checkpoint anterior se conserva para rollback.

---

### 11. La puerta de calidad

![Página 11](page-11.jpg)

El candidato se mide contra el modelo base y el último checkpoint consolidado: perplejidad, KL, capacidades, seguridad, latencia. `FAIL` e `INCONCLUSIVE` se descartan. Nunca se promociona por entusiasmo.

---

### 12. Límites y honestidad

![Página 12](page-12.jpg)

Un modelo de volumen constante tiene capacidad de información finita. No puede memorizar hechos ilimitados. El objetivo es aprender **algoritmos y abstracciones** transferibles, no acumular datos. El cómic cierra con la misma tesis del documento: la mejora sostenible nace de la orquestación entre exploración, verificación y contención.

---

## Cómo se implementa cada viñeta en el repositorio

| Viñeta | Mecanismo del cómic | Implementación verificable |
| :--- | :--- | :--- |
| 1 | El conocimiento se pierde al cerrar el chat | `continual/episodic.py` conserva experiencias verificadas en SQLite |
| 2 | Adaptador efímero, volumen constante | `continual/lora.py`, `continual/sleep.py` |
| 3 | Vigilia y sueño | `continual/wake.py`, `continual/sleep.py` |
| 4 | Frontera 30–70 % | `WakeConfig.min_success/max_success` |
| 5 | Verificador externo | `continual/verifier.py` (AST, esquema, tests, atestación) |
| 6 | Memoria y anclas acotadas | `continual/episodic.py`, `continual/anchors.py` |
| 7 | Poda del delta | `SleepConfig.trim_quantile` |
| 8 | OGD | `continual/ogd.py` |
| 9 | Fisher / EWC | `continual/fisher.py`, `continual/ewc.py` |
| 10 | Fusión segura | `continual/sleep.py::build_safe_candidate` |
| 11 | Puerta de calidad | `evaluation/gate.py` |
| 12 | Límites y honestidad | `.factory/RESEARCH_BACKLOG.md`, `README.md §Límites` |

---

*Las imágenes se incluyen con fines documentales y educativos. El PDF original permanece como referencia de procedencia del propietario.*
