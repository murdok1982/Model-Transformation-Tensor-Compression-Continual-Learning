# UI REVIEW — MURDOK MODEL FORGE

**Fecha:** 2026-12-10
**Revisión:** build de producción (`apps/web/dist`), servido por FastAPI en `127.0.0.1:8010`.
**Herramientas:** navegador integrado (Chromium), Lighthouse, auditoría de viewport con iframes reales.

---

## 1. Veredicto

| Gate | Resultado |
| :--- | :--- |
| Design system coherente | **PASS** |
| Estados loading / empty / error | **PASS** |
| Responsive 375 / 768 / 1440 sin overflow | **PASS** |
| Accesibilidad Lighthouse | **1.00** |
| Best practices Lighthouse | **1.00** |
| SEO Lighthouse | **1.00** |
| Consola del navegador | **0 errores** en Dashboard, Model Manager, Compression, Continual, Evaluation, Inference, Artifacts, Settings, Pipeline |

<p align="center">
  <img src="media/dashboard.jpg" alt="Dashboard en escritorio" width="100%" />
</p>

<p align="center">
  <img src="media/responsive.jpg" alt="Auditoría responsive 375/768/1440" width="100%" />
</p>

---

## 2. Identidad visual

- **Dirección:** panel de instrumentación técnica, no “AI slop”.
- **Fondo:** grafito `#0b0f0e` con retícula sutil y dos glows radiales de baja opacidad.
- **Superficies:** `#131917` / `#17201d`, borde `#26302c`, radios 8–16 px.
- **Acento único:** verde `#3ddc91`; azul/violeta/ámbar solo para estados semánticos.
- **Tipografía:** Inter para texto, JetBrains Mono para IDs, hashes, métricas y código.
- **Jerarquía:** eyebrow mono → H1 26 px → lede 13 px → paneles con título 16 px.
- **Movimiento:** transiciones de 120–200 ms, `prefers-reduced-motion` respetado.

No hay imágenes decorativas externas, ni gradientes arcoíris, ni tarjetas flotantes sin función. La interfaz prioriza densidad de información legible.

---

## 3. Estados obligatorios

Cada vista de datos pasa por `AsyncState`:

| Estado | Implementación |
| :--- | :--- |
| **Loading** | Skeletons estructurales (`SkeletonPage`, bloques de tabla) — nunca pantalla en blanco |
| **Empty** | `EmptyState` con icono, explicación y CTA (importar modelo, exportar, etc.) |
| **Error** | `ErrorBanner` recuperable con `Retry`; respeta `hint` del backend |
| **Success** | Tablas, métricas, gates y gráficos |

Los errores de API muestran código y mensaje saneado, sin stack traces.

---

## 4. Responsive audit

Se construyó una página de auditoría real con tres iframes (`apps/web/public/ui-check.html`), servida por la propia API. Cada iframe aplica las media queries como un viewport independiente y mide:

```text
scrollWidth > clientWidth  →  overflow horizontal
```

Resultado medido:

| Viewport | scrollWidth | clientWidth | Sidebar | Veredicto |
| ---: | ---: | ---: | ---: | :--- |
| 375 px | 375 px | 375 px | 0 px | **sin overflow** |
| 768 px | 768 px | 768 px | 0 px | **sin overflow** |
| 1440 px | 1440 px | 1440 px | 252 px | **sin overflow** |

Breakpoints:

- `≥ 1101 px`: sidebar fija de 252 px, grids de 4/3/2 columnas.
- `901–1100 px`: grids pasan a 2 columnas; layout lateral a una columna.
- `≤ 900 px`: sidebar off-canvas, barra móvil, contenido a ancho completo.
- `≤ 620 px`: grids a 1 columna, métricas apiladas, botones flexibles.

---

## 5. Accesibilidad

Lighthouse (Chromium, build de producción):

```text
Accessibility     1.00
Best practices    1.00
SEO               1.00
```

Correcciones aplicadas:

- `<dl>` real para listas de definición (se eliminaron `div` intermedios).
- `aria-label` en todos los `<select>` sin `<label>` asociado.
- `aria-label` / `aria-valuenow` en medidores y botones de icono.
- `:focus-visible` global con outline verde.
- Contraste de texto principal `#e8ede9` sobre `#0b0f0e` ≈ 15:1; muted `#8fa39a` ≈ 6:1.
- Navegación completa por teclado; el sidebar colapsable conserva foco visible.

---

## 6. Revisión funcional por vista

| Vista | Comprobación realizada | Resultado |
| :--- | :--- | :--- |
| Dashboard | Datos reales del registro, gráfico de estados, hardware, jobs | PASS |
| Model Manager | Importación real, inspector, inventario de capas, borrado con confirmación | PASS |
| Abliteration | Análisis de direcciones, plan, gate, métricas antes/después | PASS |
| Compression | Sensibilidad, plan de rangos, MPO, métricas separadas, rechazo honesto | PASS |
| Continual | Memoria 4/500, anclas 15, wake/sleep vía UI, gate PASS, telemetría | PASS |
| Evaluation | Métricas medidas, gate, historial | PASS |
| Inference | Generación streaming SSE, latencia, tokens/s, comparación | PASS |
| Artifacts | 6 manifiestos, verificación de hash, descarga JSON | PASS |
| Settings | Hardware, umbrales, token local, auditoría redactada | PASS |
| Pipeline | Editor de etapas, job en background, resultados por etapa | PASS |

---

## 7. Limitaciones de la revisión

- La auditoría de viewport mide overflow del documento, no cada componente individual.
- Lighthouse no emula dispositivos; la comprobación responsive se hizo con iframes de ancho fijo.
- Las capturas corresponden a un modelo de demostración diminuto; la UI no depende de su calidad.
- No se validó en Safari/Firefox; el CSS evita APIs exclusivas y usa fallbacks del sistema.

**Veredicto final: APPROVED para release candidate.**
