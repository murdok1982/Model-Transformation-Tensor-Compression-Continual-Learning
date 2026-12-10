# AGENTS & ORCHESTRATION

This repository is developed as a spec-driven software factory. The state
machine lives in `.factory/` and is the source of truth.

## Registered runtimes

| Runtime | Mandate | May write |
| :--- | :--- | :--- |
| `architect` | Contracts, architecture, backlog, ADRs, Circuit Breaker | `.factory/**`, `docs/decisions/**`, `pyproject.toml` |
| `builder` | One atomic implementation task, completely | target files of that task |
| `ui-artisan` | UI craft, tokens, responsive and UX states | `apps/web/**`, `docs/UI_REVIEW.md` |
| `qa-verifier` | Execute gates and verify ACs with evidence | `tests/**` (missing tests only), task evidence |
| `redteam-auditor` | Adversarial AppSec review | `.factory/SECURITY_AUDIT.md`, SEC-FIX queue |
| `explore` | Read-only reconnaissance | nothing |

## Loop

```text
1. Read .factory/TASKS.md and .factory/SPEC.md.
2. Pick the highest-priority pending task whose dependencies are verified.
3. Implement it (builder / ui-artisan).
4. Verify with executable commands (qa-verifier).
5. If fail: increment Retries in TASKS.md, log the trace, retry.
   At 3/3: mark [!], architect diagnoses and replans.
6. On pass: mark [x], record evidence, commit atomically.
7. After all features: redteam-auditor; CRITICAL/HIGH blocks completion.
8. Final gate: all ACs verified, build clean, 0 CRITICAL/HIGH, README.
```

## Honesty rule

An AC is never `[x]` without a command, an exit code and captured output.
A capability not probed is reported as unknown, never as present. CPU evidence
is never presented as GPU validation.
