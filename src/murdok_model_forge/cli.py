"""Unified command-line interface."""

from __future__ import annotations

import json
from typing import Any

import typer
from rich.console import Console
from rich.table import Table

from .core.config import default_settings
from .core.errors import ForgeError
from .services import ForgeContext, ForgeService

app = typer.Typer(
    name="forge",
    help="MURDOK MODEL FORGE — transform, compress and continuously improve local models.",
    no_args_is_help=True,
    add_completion=False,
)
console = Console()


def _emit(payload: Any, as_json: bool) -> None:
    if as_json:
        typer.echo(json.dumps(payload, indent=2, sort_keys=True, default=str))
    else:
        console.print_json(json.dumps(payload, default=str))


def _service() -> ForgeService:
    context = ForgeContext(default_settings())
    return ForgeService(context)


def _fail(exc: Exception) -> None:
    if isinstance(exc, ForgeError):
        console.print(f"[red]{exc.code}[/red] {exc.message}")
        if exc.hint:
            console.print(f"[dim]{exc.hint}[/dim]")
    else:
        console.print(f"[red]{type(exc).__name__}[/red] {exc}")
    raise typer.Exit(code=2)


@app.command()
def system(as_json: bool = typer.Option(False, "--json")) -> None:
    """Show hardware, storage and capabilities."""
    context = ForgeContext(default_settings())
    payload = {
        "hardware": context.hardware.to_public(),
        "storage": str(context.paths.root),
        "profiles": ["CONSERVATIVE", "BALANCED", "RESEARCH", "CUSTOM"],
        "strategies": ["QUALITY_FIRST", "BALANCED", "MEMORY_FIRST", "LATENCY_FIRST", "CUSTOM_BUDGET"],
        "formats": ["safetensors", "json"],
        "not_available": ["gguf", "awq", "gptq"],
    }
    context.shutdown()
    _emit(payload, as_json)


@app.command("import")
def import_cmd(
    path: str = typer.Argument(..., help="Local model directory."),
    name: str | None = typer.Option(None, "--name"),
    no_copy: bool = typer.Option(False, "--no-copy", help="Reference the source without copying."),
    as_json: bool = typer.Option(False, "--json"),
) -> None:
    """Import and inspect a safetensors model."""
    service = _service()
    try:
        record = service.import_model(path, name=name, copy_files=not no_copy)
        _emit(record.model_dump(mode="json"), as_json)
    except Exception as exc:
        _fail(exc)
    finally:
        service.ctx.shutdown()


@app.command()
def models(as_json: bool = typer.Option(False, "--json")) -> None:
    """List registered models."""
    service = _service()
    records = [record.model_dump(mode="json") for record in service.list_models()]
    if as_json:
        _emit(records, True)
    else:
        table = Table(title="Registered models")
        table.add_column("ID", style="dim")
        table.add_column("Name")
        table.add_column("State")
        table.add_column("Params", justify="right")
        table.add_column("Bytes", justify="right")
        for record in records:
            table.add_row(
                record["model_id"],
                record["name"],
                record["state"],
                f"{record['parameters']:,}",
                f"{record['artifact_bytes']:,}",
            )
        console.print(table)
    service.ctx.shutdown()


@app.command()
def inspect(model_id: str, as_json: bool = typer.Option(False, "--json")) -> None:
    """Inspect architecture, linear layers and configuration."""
    service = _service()
    try:
        _emit(service.inspect(model_id), as_json)
    except Exception as exc:
        _fail(exc)
    finally:
        service.ctx.shutdown()


@app.command()
def evaluate(
    model_id: str,
    reference: str | None = typer.Option(None, "--reference"),
    as_json: bool = typer.Option(False, "--json"),
) -> None:
    """Run the evaluation suite."""
    service = _service()
    try:
        report = service.evaluate_model(model_id, reference_id=reference)
        _emit(report.model_dump(mode="json"), as_json)
    except Exception as exc:
        _fail(exc)
    finally:
        service.ctx.shutdown()


@app.command()
def ablate(
    model_id: str,
    profile: str = typer.Option("BALANCED", "--profile"),
    as_json: bool = typer.Option(False, "--json"),
) -> None:
    """Run controlled ablation and the quality gate."""
    service = _service()
    try:
        _emit(service.run_ablation(model_id, profile=profile), as_json)
    except Exception as exc:
        _fail(exc)
    finally:
        service.ctx.shutdown()


@app.command()
def compress(
    model_id: str,
    strategy: str = typer.Option("BALANCED", "--strategy"),
    max_rank: int | None = typer.Option(None, "--max-rank"),
    as_json: bool = typer.Option(False, "--json"),
) -> None:
    """Plan and apply MPO compression."""
    service = _service()
    try:
        _emit(
            service.run_compression(model_id, strategy=strategy, max_rank=max_rank),
            as_json,
        )
    except Exception as exc:
        _fail(exc)
    finally:
        service.ctx.shutdown()


@app.command()
def wake(
    model_id: str,
    group_size: int = typer.Option(4, "--group-size"),
    as_json: bool = typer.Option(False, "--json"),
) -> None:
    """Run the wake phase against the arithmetic curriculum."""
    service = _service()
    try:
        _emit(service.wake(model_id, group_size=group_size), as_json)
    except Exception as exc:
        _fail(exc)
    finally:
        service.ctx.shutdown()


@app.command()
def sleep(
    model_id: str,
    rank: int = typer.Option(4, "--rank"),
    steps: int = typer.Option(12, "--steps"),
    as_json: bool = typer.Option(False, "--json"),
) -> None:
    """Train an ephemeral adapter and attempt consolidation."""
    service = _service()
    try:
        _emit(service.sleep(model_id, rank=rank, max_steps=steps), as_json)
    except Exception as exc:
        _fail(exc)
    finally:
        service.ctx.shutdown()


@app.command()
def memory(as_json: bool = typer.Option(False, "--json")) -> None:
    """Show episodic and anchor memory."""
    service = _service()
    payload = {"episodic": service.memory_stats(), "anchors": service.anchor_list()}
    _emit(payload, as_json)
    service.ctx.shutdown()


@app.command()
def export(
    model_id: str,
    representation: str = typer.Option("dense", "--representation"),
    int8: bool = typer.Option(False, "--int8"),
    as_json: bool = typer.Option(False, "--json"),
) -> None:
    """Write an immutable artifact manifest."""
    service = _service()
    try:
        _emit(
            service.export(
                model_id,
                representation=representation,
                quantization="int8" if int8 else "none",
            ),
            as_json,
        )
    except Exception as exc:
        _fail(exc)
    finally:
        service.ctx.shutdown()


@app.command()
def infer(
    model_id: str,
    prompt: str = typer.Option(..., "--prompt"),
    max_new_tokens: int = typer.Option(32, "--max-new-tokens"),
    as_json: bool = typer.Option(False, "--json"),
) -> None:
    """Run local inference and report measured latency."""
    service = _service()
    try:
        result = service.inference(model_id, prompt, max_new_tokens=max_new_tokens)
        _emit(result.to_dict(), as_json)
    except Exception as exc:
        _fail(exc)
    finally:
        service.ctx.shutdown()


@app.command()
def serve(
    host: str = typer.Option("127.0.0.1", "--host"),
    port: int = typer.Option(8000, "--port"),
) -> None:
    """Start the local API and UI."""
    import uvicorn

    uvicorn.run(
        "murdok_model_forge.api.app:app",
        host=host,
        port=port,
        reload=False,
        log_level="info",
    )


@app.command()
def verify(artifact_id: str, as_json: bool = typer.Option(False, "--json")) -> None:
    """Verify an exported artifact hash."""
    service = _service()
    try:
        _emit(service.verify_artifact(artifact_id), as_json)
    except Exception as exc:
        _fail(exc)
    finally:
        service.ctx.shutdown()


if __name__ == "__main__":  # pragma: no cover
    app()
