"""voicesieve command line.

voicesieve prepare  --config configs/default.yaml   # download + build dirty dataset
voicesieve run      --config configs/default.yaml   # prepare + all stages + evaluation
voicesieve evaluate --config configs/default.yaml   # filter eval (+ downstream fine-tune)
voicesieve report   --config configs/default.yaml   # plots + REPORT.md / report.html
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Annotated

import typer

app = typer.Typer(add_completion=False, no_args_is_help=True, help=__doc__)

ConfigOpt = Annotated[Path, typer.Option("--config", "-c", help="YAML config")]
SetOpt = Annotated[
    list[str] | None, typer.Option("--set", help="override, e.g. execution.num_workers=4")
]


def _setup(config: Path, overrides: list[str] | None):
    from dotenv import load_dotenv

    from voicesieve.config import load_config

    load_dotenv()  # secrets (e.g. HF_TOKEN) only ever come from the environment / .env
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )
    for noisy in ("httpx", "urllib3", "filelock", "huggingface_hub", "faiss"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    return load_config(config, overrides)


@app.command()
def prepare(config: ConfigOpt = Path("configs/default.yaml"), set_: SetOpt = None):
    """Download LibriSpeech and build the corrupted dataset with ground-truth labels."""
    from voicesieve.data.prepare import prepare as _prepare

    _prepare(_setup(config, set_))


@app.command()
def run(
    config: ConfigOpt = Path("configs/default.yaml"),
    stages: Annotated[str | None, typer.Option(help="comma-separated subset of stages")] = None,
    skip_eval: Annotated[bool, typer.Option("--skip-eval")] = False,
    set_: SetOpt = None,
):
    """Run the curation pipeline (resumable), then evaluate and write the report."""
    from voicesieve.pipeline import run_pipeline

    cfg = _setup(config, set_)
    run_pipeline(cfg, stages.split(",") if stages else None)
    if not skip_eval and stages is None:
        from voicesieve.eval.report import build_report
        from voicesieve.eval.run import evaluate as _evaluate

        _evaluate(cfg)
        build_report(cfg)


@app.command("scribe-estimate")
def scribe_estimate(config: ConfigOpt = Path("configs/default.yaml"), set_: SetOpt = None):
    """Show clips, audio minutes and cost of the ElevenLabs Scribe check. No API calls."""
    import json

    from voicesieve.pipeline import Paths
    from voicesieve.stages.scribe import plan

    cfg = _setup(config, set_)
    _, est = plan(cfg, Paths(cfg))
    typer.echo(json.dumps(est, indent=2))


@app.command()
def evaluate(config: ConfigOpt = Path("configs/default.yaml"), set_: SetOpt = None):
    """Score the filter against ground truth and run the downstream experiment."""
    from voicesieve.eval.run import evaluate as _evaluate

    _evaluate(_setup(config, set_))


@app.command()
def report(config: ConfigOpt = Path("configs/default.yaml"), set_: SetOpt = None):
    """Render plots and the Markdown/HTML report from a finished run."""
    from voicesieve.eval.report import build_report

    out = build_report(_setup(config, set_))
    typer.echo(f"report written to {out}")


if __name__ == "__main__":
    app()
