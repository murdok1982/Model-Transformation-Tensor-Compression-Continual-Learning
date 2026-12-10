# SECURITY AUDIT — MURDOK MODEL FORGE

- **Fecha:** 2026-12-10
- **Alcance:** `src/murdok_model_forge`, `apps/web`, configuración, dependencias, API, artefactos.
- **Auditor:** `@redteam-auditor` (perfil adversarial) + verificación independiente de QA.
- **Metodología:** revisión de código, threat model STRIDE, Ruff `S` (bandit), grep de APIs prohibidas, `pip-audit`, pruebas adversariales, inspección de cabeceras/CORS/CSP.
- **Veredicto:** **0 CRITICAL · 0 HIGH**. `Ready for Production Delivery: APPROVED` con riesgos MEDIUM/LOW documentados y aceptados.

---

## 1. Activos y límites de confianza

| Activo | Sensibilidad | Frontera |
| :--- | :--- | :--- |
| Pesos de modelos | Alta | Filesystem local; se copian al store |
| Checkpoints y artefactos | Alta | Hash SHA-256; inmutables |
| Datasets/experiencias | Media | SQLite + anclas JSONL |
| Configuración y prompts | Media | API local; prompts no se persisten |
| Token de API local | Alta | Variable de entorno; nunca se loguea |
| Ejecución de código del verificador | Crítica | Subproceso opt-in, deshabilitado por defecto |

**Actores:** operador local (confiable), cliente local de la API (semi-confiable), artefacto/modelo importado (hostil), navegador local (potencial XSS), dependencia de terceros (riesgo de cadena de suministro).

---

## 2. Checklist OWASP / AppSec

| Control | Estado | Evidencia |
| :--- | :--- | :--- |
| Inyección SQL | PASS | SQLite parametrizado en `registry.py`, `episodic.py` |
| Path traversal | PASS | `resolve_under`, test `test_traversal_rejected` |
| Deserialización insegura | PASS | safetensors-only; `.bin/.pt/.pkl` rechazados |
| `trust_remote_code` | PASS | forzado `False`; test estático |
| XSS en UI | PASS | React escapa por defecto; CSP `script-src 'self'`; sin `dangerouslySetInnerHTML` |
| CORS | PASS | allowlist localhost; test preflight |
| Cabeceras de seguridad | PASS | CSP, XFO, nosniff, Referrer-Policy, Permissions-Policy |
| Autenticación local | PASS | bearer opcional, comparación `hmac.compare_digest` |
| Rate limiting | PASS | 600 req/min por cliente; 429 + `Retry-After` |
| Límite de cuerpo | PASS | 2 MiB; 413 |
| Errores sin fugas | PASS | handler global; códigos estables; sin stack traces |
| Logs redactados | PASS | prompts, tokens, emails y rutas absolutas redactados |
| Secretos hardcodeados | PASS | `pip-audit` + grep + Ruff S105/S106 |
| Dependencias vulnerables | PASS* | `pip-audit`: “No known vulnerabilities found” |
| IDOR / multiusuario | N/A | Producto local de un solo operador; no hay cuentas |
| CSRF | PASS | API JSON + CORS + token opcional; no cookies de sesión |
| SSRF | PASS | no hay fetch remoto arbitrario; red deshabilitada por defecto |
| Command injection | PASS* | subprocess solo en verificador opt-in con lista de argumentos |
| Pickle / dill / marshal | PASS | prohibidos por Ruff y por revisión |
| Modelos cuantizados | PASS | rechazo explícito antes de operar |
| Checkpoints corruptos | PASS | hash de artefacto + `verify_artifact` |
| Anclas contaminadas | PASS | fuente MODEL/SYNTHETIC rechazada por contrato |

\* Ver riesgos residuales F-001 y F-002.

---

## 3. Hallazgos

### F-001 · MEDIUM · Sandbox del verificador de código es a nivel de proceso

- **Ubicación:** `continual/verifier.py::run_python_tests`.
- **Descripción:** el ejecutor de tests usa `subprocess` con timeout, `-I -S`, cwd temporal y entorno saneado, pero no es un contenedor. El código candidato podría leer el filesystem del host.
- **Impacto:** ejecución de código no confiable si el operador habilita `FORGE_ENABLE_CODE_VERIFIER`.
- **Mitigación aplicada:** deshabilitado por defecto; solo tareas de confianza; timeout 5 s; sin red garantizada por diseño pero no aislada por kernel; documentado en README y en el docstring.
- **Estado:** aceptado con reentrada a sandbox real (bubblewrap/container) en `RESEARCH_BACKLOG.md`.
- **Verificación:** `tests/unit/test_verifier.py::test_code_verifier_disabled`.

### F-002 · MEDIUM · Importación de modelos desde rutas arbitrarias del operador

- **Ubicación:** `services.py::_resolve_model_reference`, `/api/models/import`.
- **Descripción:** la API acepta un path local existente. Un cliente local podría solicitar la copia de un directorio con `config.json` + pesos; no se limita al storage root.
- **Impacto:** lectura/copia de archivos locales si un atacante local obtiene acceso a la API. No hay exfiltración remota (bind localhost, CORS cerrado, sin rutas de descarga arbitrarias).
- **Mitigación aplicada:** bind `127.0.0.1`; token opcional; límite de tamaño antes de copiar; copia solo de directorios válidos de checkpoint; auditoría; no se sirve el contenido por HTTP. El operador es el propietario del host.
- **Estado:** aceptado para local-first. Reentrada: allowlist `FORGE_IMPORT_ROOTS` para despliegues multiusuario.

### F-003 · LOW · Token de API almacenado en `localStorage`

- **Ubicación:** `apps/web/src/lib/api.ts`.
- **Descripción:** el token se guarda en el navegador para las llamadas fetch.
- **Impacto:** XSS podría leerlo. CSP estricta y ausencia de HTML no confiable reducen la superficie.
- **Mitigación:** token opcional; CSP `script-src 'self'`; sin `innerHTML`; el token nunca se loguea ni se envía a terceros.
- **Estado:** aceptado.

### F-004 · LOW · Hash de registro de modelo cubre pesos, no metadatos

- **Ubicación:** `sha256_model_dir` (registro) vs `sha256_artifact_dir` (artefactos).
- **Descripción:** el hash de registro histórico cubre solo pesos; los artefactos exportados hashean todos los archivos excepto el manifiesto.
- **Impacto:** sustituir `config.json`/tokenizer no cambia el hash de registro, pero sí el hash del artefacto.
- **Mitigación:** artefactos y rollback usan `sha256_artifact_dir`; el manifiesto registra ambos hashes; el loader valida el artefacto.
- **Estado:** aceptado y documentado.

### F-005 · LOW · `pip-audit` no puede auditar `torch` local

- **Descripción:** la versión instalada (`2.15.0+cpu`) no está en PyPI; `pip-audit` la omite.
- **Impacto:** incertidumbre sobre CVEs de esa build concreta.
- **Mitigación:** rango permitido `>=2.6,<3`; CI debe auditar la versión exacta del lockfile; no se usa torch en rutas de red.
- **Estado:** aceptado con deuda registrada.

---

## 4. Pruebas adversariales ejecutadas

| Prueba | Archivo | Resultado |
| :--- | :--- | :--- |
| Path traversal y symlink escape | `tests/security/test_paths.py` | PASS |
| `.bin` sin safetensors | `tests/security/test_loader_security.py` | PASS |
| `trust_remote_code=True` ausente | `tests/security/test_loader_security.py` | PASS |
| Token requerido y cabeceras | `tests/security/test_api_hardening.py` | PASS |
| CORS malicioso rechazado | `tests/security/test_api_hardening.py` | PASS |
| Corrupción de artefacto | `tests/security/test_integrity.py` | PASS |
| Ancla generada por modelo | `tests/security/test_anchor_integrity.py` | PASS |
| Redacción de logs | `tests/unit/test_audit.py` | PASS |
| Evaluador AST sin `eval` arbitrario | `tests/unit/test_verifier.py` | PASS |

---

## 5. Escaneos

### Ruff (bandit rules)

```text
ruff check src tests examples
All checks passed!
```

### APIs prohibidas

```text
python scripts/check_forbidden_apis.py
OK: no forbidden APIs in src/
```

### Dependencias

```text
pip-audit --path /tmp/opencode/forge-venv/lib/python3.12/site-packages
No known vulnerabilities found
skip: murdok-model-forge (not on PyPI)
skip: torch 2.15.0+cpu (not on PyPI)
```

### Tipos

```text
mypy src/murdok_model_forge
Success: no issues found in 85 source files
```

---

## 6. Controles implementados en la API

- `SecurityMiddleware`: cabeceras, token, límite de cuerpo, rate limit.
- `install_error_handlers`: mapea `ForgeError` a códigos/estados; validación 422 con campos; 500 genérico.
- CORS: solo `http://localhost:5173` y `http://127.0.0.1:5173`.
- CSP: `default-src 'self'`, `frame-ancestors 'self'`, sin `unsafe-eval`.
- Operaciones destructivas: `confirm=true` obligatorio; artefactos inmutables.

---

## 7. Firma

```text
Critical: 0
High:     0
Medium:   2 (aceptados, con reentrada)
Low:      3 (aceptados)
Release gate: APPROVED
```

**Condición de reentrada:** cualquier despliegue multiusuario o exposición de la API fuera de localhost debe resolver F-001 y F-002 antes de operar.
