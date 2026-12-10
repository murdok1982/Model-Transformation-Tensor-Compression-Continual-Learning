# SECURITY POLICY

## Supported scope

MURDOK MODEL FORGE is a **local-first, single-operator** application. The API
binds to `127.0.0.1` by default. It is not designed to be exposed to the
internet or to multi-tenant users without additional controls.

## Security properties

- Safetensors only; pickle-based checkpoints are rejected before deserialization.
- `trust_remote_code=False` is enforced.
- Path containment checks on artifact resolution.
- Optional bearer token with constant-time comparison.
- CORS allowlist for localhost only.
- CSP, `X-Frame-Options`, `nosniff`, `Referrer-Policy`, `Permissions-Policy`.
- Body-size limits and per-client rate limiting.
- Redacted audit log; no prompts, tokens, emails or absolute paths.
- Destructive operations require explicit confirmation.
- Immutable checkpoints and artifact hashes.

## Reporting a vulnerability

Do **not** open a public issue with exploit details. Contact the repository
owner with:

1. Affected version/commit.
2. Reproduction steps.
3. Impact assessment.
4. Suggested fix, if any.

## Known limitations

- The code verifier runs in a subprocess sandbox, not a container; it is
  disabled by default (`FORGE_ENABLE_CODE_VERIFIER=false`).
- Model import accepts local paths supplied by the operator.
- `torch` builds outside PyPI may not be covered by automated CVE feeds.

See `.factory/SECURITY_AUDIT.md` for the full audit and residual risks.
