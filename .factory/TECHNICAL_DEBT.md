# TECHNICAL DEBT REGISTER

- **Fecha:** 2026-12-10
- **Regla:** la deuda se registra con impacto, mitigación y condición de reentrada. No se oculta como “trabajo futuro” genérico.

| ID | Deuda | Impacto | Mitigación actual | Reentrada |
| :--- | :--- | :--- | :--- | :--- |
| TD-01 | Sin GPU / CUDA validada | Rutas GPU no verificadas | Se declara `[B]`; planner y tests CPU | Runner con CUDA; repetir ACs de rendimiento |
| TD-02 | `pip-audit` omite `torch 2.15.0+cpu` | Cobertura CVE incompleta | Rango permitido; CI debe auditar lockfile exacto | Build oficial auditada |
| TD-03 | Import acepta paths fuera del storage | Copia de directorios locales por operador | Bind localhost, token opcional, límite de tamaño, validación de checkpoint | Allowlist `FORGE_IMPORT_ROOTS` |
| TD-04 | Sandbox del verificador es a nivel de proceso | Código no confiable podría leer FS | Deshabilitado por defecto, timeout, entorno saneado | bubblewrap/contenedor |
| TD-05 | Import carga el modelo completo para inspeccionar | RAM alta en modelos grandes | Límite de tamaño; demo pequeña | Inspección por cabeceras safetensors sin cargar pesos |
| TD-06 | Endpoints síncronos para ablation/compression | Bloqueo de worker en modelos grandes | Job manager disponible para pipeline/background | Jobs para todas las operaciones |
| TD-07 | Compresión MPO puede aumentar latencia | Regresión de rendimiento | Gate mide latencia y puede rechazar | Backend de contracción optimizado |
| TD-08 | Matrices aleatorias no comprimen bien | Gate rechaza candidatos en modelos demo | Se reporta error real; no se fuerza PASS | Tests con modelos low-rank reales |
| TD-09 | Sin GGUF/AWQ/GPTQ | No hay exportación a formatos populares | `NOT_AVAILABLE` explícito | Exportador validado + tests |
| TD-10 | Lockfile no generado en el host exFAT | Instalación no congelada | `pyproject` completo; comandos documentados | `uv lock` en FS con soporte completo |
| TD-11 | UI sin i18n | Solo español/inglés técnico | Textos claros; no se promete multi-idioma | Capa i18n |
| TD-12 | Benchmarks solo en modelo diminuto | No hay evidencia de calidad a escala | Se separa medido/estimado; no se afirma calidad | GPUs + modelos 1B–7B |
| TD-13 | `torch` 2.15 no es una versión pública de PyPI | Reproducibilidad del entorno exacto | Se documenta el host; rango `>=2.6,<3` | Fijar versión pública + lock |
| TD-14 | Doble hash de modelo (pesos vs artefacto) | Confusión potencial | Documentado; artefactos usan hash completo | Unificar esquema de hashes |
| TD-15 | Sin autenticación multiusuario | Producto local de un operador | Bind local, token opcional | OIDC/RBAC si se despliega en red |

## Deuda aceptada explícitamente

Ninguna de estas deudas bloquea el release local-first. Las de TD-01, TD-02, TD-03, TD-04 y TD-12 **sí** bloquean cualquier afirmación de producción multiusuario, GPU o calidad a escala.
