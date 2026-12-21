"""Render plots + a single Markdown and HTML report from a finished run."""

from __future__ import annotations

import html
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from voicesieve.config import Config
from voicesieve.pipeline import STAGES, Paths
from voicesieve.shards import read_parquet

log = logging.getLogger(__name__)

# Validated categorical slots 1-3 (light surface), text inks, recessive grid.
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
GRAY, TEXT, TEXT2, GRID = "#9c9c9c", "#191919", "#666666", "#e6e6e6"
TYPE_ORDER = [
    "noise", "clipping", "truncation", "wrong_transcript", "garbled_transcript",
    "long_silence", "dup_exact", "dup_reencode", "dup_pitch", "dup_speed",
]  # fmt: skip


def _style():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "figure.dpi": 130, "savefig.bbox": "tight", "font.size": 9,
        "axes.edgecolor": GRID, "axes.labelcolor": TEXT2, "axes.titlecolor": TEXT,
        "axes.titlesize": 10, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "xtick.color": TEXT2, "ytick.color": TEXT2, "text.color": TEXT,
        "axes.grid": True, "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 0.6,
        "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    })  # fmt: skip
    return plt


# ----------------------------------------------------------------------------- figures


def fig_per_type(res: dict, out: Path):
    plt = _style()
    systems = [("heuristic", "Heuristic thresholds", ORANGE),
               ("learned_logreg", "Learned (logreg)", BLUE),
               ("learned_mlp", "Learned (MLP)", AQUA)]  # fmt: skip
    types = [t for t in TYPE_ORDER if t in res["per_type_recall"]["heuristic"]]
    y = np.arange(len(types))
    h = 0.26
    fig, ax = plt.subplots(figsize=(7, 4.6))
    for k, (key, label, color) in enumerate(systems):
        vals = [res["per_type_recall"][key].get(t, 0) for t in types]
        ax.barh(y + (k - 1) * (h + 0.02), vals, height=h, color=color, label=label)
    ax.set_yticks(y, [t.replace("_", " ") for t in types])
    ax.invert_yaxis()
    ax.set_xlim(0, 1.0)
    ax.set_xlabel("detection rate (dup: linked to source; long silence: trimmed & kept)")
    ax.grid(axis="y", visible=False)
    ax.set_title("Per-corruption detection rate")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.28), ncol=3)
    fig.savefig(out)
    plt.close(fig)


def fig_pr(dec: pd.DataFrame, res: dict, threshold: float, out: Path):
    from sklearn.metrics import precision_recall_curve

    plt = _style()
    sub = dec[~dec["corruption"].str.startswith("dup_")]
    y = (
        sub["corruption"]
        .isin(["noise", "clipping", "truncation", "wrong_transcript", "garbled_transcript"])
        .astype(int)
    )
    fig, ax = plt.subplots(figsize=(5, 4))
    for col, label, color in [("p_drop_logreg", "Learned (logreg)", BLUE),
                              ("p_drop_mlp", "Learned (MLP)", AQUA)]:  # fmt: skip
        p, r, _ = precision_recall_curve(y, sub[col])
        ax.plot(r, p, color=color, lw=2, label=label)
        m = res["quality_filter"][col.replace("p_drop_", "")]
        ax.scatter(
            [m["recall"]], [m["precision"]], s=40, color=color, edgecolor="white", lw=2, zorder=3
        )
    hm = res["quality_filter"]["heuristic"]
    ax.scatter([hm["recall"]], [hm["precision"]], s=70, marker="D", color=ORANGE,
               edgecolor="white", lw=2, zorder=4, label="Heuristic thresholds")  # fmt: skip
    ax.set_xlim(0, 1.01)
    ax.set_ylim(0, 1.01)
    ax.set_xlabel("recall (quality corruptions)")
    ax.set_ylabel("precision")
    ax.set_title(f"Quality filter, out-of-fold (dots: threshold {threshold})")
    ax.legend(loc="lower left")
    fig.savefig(out)
    plt.close(fig)


def fig_distributions(dec: pd.DataFrame, out: Path):
    plt = _style()
    kept = dec[dec["action"] != "drop"]
    specs = [("snr_db", "SNR estimate (dB)", (-10, 60)), ("dnsmos_ovr", "DNSMOS OVR", (1, 4)),
             ("wer", "Whisper WER vs. label", (0, 1.2))]  # fmt: skip
    fig, axes = plt.subplots(1, 3, figsize=(10, 3))
    for ax, (col, label, rng) in zip(axes, specs, strict=True):
        if col not in dec or dec[col].isna().all():
            ax.set_visible(False)
            continue
        bins = np.linspace(*rng, 41)
        for d, name, color in [(dec, "raw (dirty)", ORANGE), (kept, "curated", BLUE)]:
            ax.hist(d[col].clip(*rng).dropna(), bins=bins, histtype="step", lw=2, color=color,
                    label=name, density=True)  # fmt: skip
        ax.set_xlabel(label)
        ax.set_yticks([])
        ax.grid(axis="y", visible=False)
    axes[0].set_title("Distributions before vs. after curation")
    axes[0].legend(loc="upper left")
    fig.savefig(out)
    plt.close(fig)


def fig_throughput(metrics: list[dict], out: Path):
    plt = _style()
    m = [x for x in metrics if x.get("clips_per_s")]
    fig, ax = plt.subplots(figsize=(6, 0.45 * len(m) + 0.8))
    names = [x["stage"] for x in m]
    vals = [x["clips_per_s"] for x in m]
    y = np.arange(len(m))
    ax.barh(y, vals, color=BLUE, height=0.6)
    for yi, x in zip(y, m, strict=True):
        ax.text(x["clips_per_s"], yi, f"  {x['clips_per_s']:.0f}/s · {x.get('x_realtime', 0):.0f}× RT"
                f" · {x['executor']}×{x['workers']}", va="center", color=TEXT2, fontsize=8)  # fmt: skip
    ax.set_yticks(y, names)
    ax.invert_yaxis()
    ax.set_xscale("log")
    ax.set_xlim(right=max(vals) * 30)
    ax.set_xlabel("clips / second (wall clock, log scale)")
    ax.grid(axis="y", visible=False)
    ax.set_title("Stage throughput")
    fig.savefig(out)
    plt.close(fig)


def fig_downstream(
    ds: dict, out: Path, title: str = "Whisper-tiny fine-tune, equal steps (dots = seeds)"
):
    plt = _style()
    runs = pd.DataFrame(ds["runs"])
    order = [a for a in ["raw", "random_subset", "curated", "oracle"] if a in set(runs["arm"])]
    fig, ax = plt.subplots(figsize=(5.5, 3.4))
    for i, arm in enumerate(order):
        w = runs.loc[runs["arm"] == arm, "wer"] * 100
        ax.bar(i, w.mean(), width=0.55, color=BLUE if arm == "curated" else GRAY)
        ax.scatter([i] * len(w), w, color=TEXT, s=12, zorder=3)
        span = runs["wer"].max() * 100 - runs["wer"].min() * 100
        ax.text(i, w.max() + 0.03 * max(span, 1.0), f"{w.mean():.2f}", ha="center", va="bottom",
                color=TEXT, fontsize=8)  # fmt: skip
    if "zero_shot_wer" in ds:
        ax.axhline(ds["zero_shot_wer"] * 100, color=TEXT2, lw=1, ls="--")
        ax.text(len(order) - 0.5, ds["zero_shot_wer"] * 100, "zero-shot", color=TEXT2,
                fontsize=8, va="bottom", ha="right")  # fmt: skip
    ax.set_xticks(range(len(order)), [a.replace("_", " ") for a in order])
    lo = min(runs["wer"].min(), ds.get("zero_shot_wer", 1.0)) * 100
    ax.set_ylim(lo * 0.9, None)
    ax.set_ylabel("held-out WER (%)  [y-axis truncated]")
    ax.grid(axis="x", visible=False)
    ax.set_title(title)
    fig.savefig(out)
    plt.close(fig)


def fig_reasons(rm: pd.DataFrame, out: Path):
    plt = _style()
    from matplotlib.colors import LinearSegmentedColormap

    cmap = LinearSegmentedColormap.from_list("seq", ["#f4f8fd", "#9cc3f0", BLUE, "#0b3d7a"])
    rm = rm.set_index("corruption")
    rows = [r for r in ["none", *TYPE_ORDER] if r in rm.index]
    rm = rm.loc[rows]
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    ax.imshow(rm.to_numpy(), cmap=cmap, vmin=0, vmax=1, aspect="auto")
    for (i, j), v in np.ndenumerate(rm.to_numpy()):
        ax.text(j, i, f"{v:.0%}", ha="center", va="center", fontsize=7,
                color="white" if v > 0.55 else TEXT)  # fmt: skip
    ax.set_xticks(
        range(rm.shape[1]), [c.replace("_", " ") for c in rm.columns], rotation=30, ha="right"
    )
    ax.set_yticks(range(len(rows)), [r.replace("_", " ") for r in rows])
    ax.grid(False)
    ax.set_title("Which signal fires on which corruption")
    fig.savefig(out)
    plt.close(fig)


# ------------------------------------------------------------------------------ tables


def _fmt(v):
    if isinstance(v, float | np.floating):
        if np.isnan(v):
            return "-"
        if float(v).is_integer() and abs(v) >= 2:
            return f"{int(v)}"  # counts that became floats through DataFrame.T
        return f"{v:.4f}" if abs(v) < 1 else f"{v:.2f}"
    return str(v)


def table(df: pd.DataFrame) -> pd.DataFrame:
    return df.map(_fmt)


def blocks(cfg: Config, paths: Paths) -> list[tuple]:
    res = json.loads((paths.eval / "results.json").read_text())
    card = json.loads((paths.stage("export") / "data_card.json").read_text())
    prep = json.loads((paths.dataset / "_DONE").read_text())
    metrics = [
        json.loads((paths.metrics / f"{s.name}.json").read_text())
        for s in STAGES
        if (paths.metrics / f"{s.name}.json").exists()
    ]
    dec = read_parquet(paths.eval / "decisions.parquet")
    figs = paths.report / "figures"
    figs.mkdir(parents=True, exist_ok=True)
    fig_per_type(res, figs / "per_type_recall.png")
    fig_pr(dec, res, cfg.classify.threshold, figs / "pr_curve.png")
    fig_distributions(dec, figs / "distributions.png")
    fig_throughput(metrics, figs / "throughput.png")
    fig_reasons(read_parquet(paths.eval / "reason_matrix.parquet"), figs / "reason_matrix.png")

    B: list[tuple] = [("h1", "voicesieve curation report")]
    B.append(("p", f"Dirty pool: {res['n_rows']} rows ({res['corrupted_fraction']:.1%} carry a "
                   f"known corruption), plus {prep['heldout_clips']} clean held-out clips from "
                   f"{prep['heldout_speakers']} unseen speakers. Curated output: "
                   f"{card['output']['clips']} clips / {card['output']['hours']:.2f} h of "
                   f"{card['input']['hours']:.2f} h."))  # fmt: skip

    sysdf = pd.DataFrame(res["systems"]).T[
        ["precision", "recall", "f1", "clean_false_drop_rate", "dropped", "kept_hours"]
    ]
    B += [("h2", "End-to-end keep/drop vs. ground truth"),
          ("p", "Group-aware: for each duplicate pair exactly one member must go. All systems "
                "share dedup + the too-little-speech check; they differ in the quality rule."),
          ("table", table(sysdf.reset_index(names="system")))]  # fmt: skip

    pt = pd.DataFrame(res["per_type_recall"])[["heuristic", "learned_logreg", "learned_mlp"]]
    pt.insert(0, "n", pd.Series(res["type_counts"]))
    pt = pt.loc[[t for t in TYPE_ORDER if t in pt.index]]
    B += [("h2", "Per-corruption detection"), ("img", "figures/per_type_recall.png", "per type"),
          ("table", table(pt.reset_index(names="corruption")))]  # fmt: skip

    qf = pd.DataFrame(res["quality_filter"]).T
    B += [("h2", "Learned filter vs. heuristic thresholds (quality corruptions only)"),
          ("p", "Out-of-fold scores, 5 speaker-grouped folds: every prediction comes from a model "
                "that never saw that speaker. Heuristic thresholds were fixed a priori."),
          ("img", "figures/pr_curve.png", "PR curve"),
          ("table", table(qf.reset_index(names="filter")))]  # fmt: skip
    if res.get("leave_one_type_out"):
        lo = pd.DataFrame(res["leave_one_type_out"]).T
        B += [("h3", "Generalisation to unseen corruption types (leave-one-type-out)"),
              ("table", table(lo.reset_index(names="held-out type")))]  # fmt: skip
    B += [("h2", "Which signal catches what"), ("img", "figures/reason_matrix.png", "reasons")]

    d = res["dedup"]
    B += [("h2", "Deduplication"),
          ("p", f"Pair precision {d['pair_precision']:.3f} over {d['pairs']} predicted links; "
                f"recall {d['dup_recall']:.3f} over {d['true_dup_rows']} injected duplicates.")]  # fmt: skip

    if "scribe" in res:
        sc = res["scribe"]
        rows = {
            k: {"P (weighted)": v["weighted"]["precision"], "R (weighted)": v["weighted"]["recall"],
                "F1 (weighted)": v["weighted"]["f1"], "P (sample)": v["sample"]["precision"],
                "R (sample)": v["sample"]["recall"], "ROC-AUC": v.get("roc_auc", np.nan),
                "PR-AUC": v.get("pr_auc", np.nan)}
            for k, v in sc["rules"].items()
        }  # fmt: skip
        ft = pd.DataFrame(sc["flag_rate_by_type"]).T
        cw = sc["corpus_wer_on_clean"]
        B += [("h2", "Second transcript check: ElevenLabs Scribe vs. Whisper"),
              ("p", f"Stratified sample of {sc['n']} clips ({sc['positives']} with wrong/garbled "
                    f"transcripts). A clip is flagged when WER vs. its label exceeds "
                    f"{sc['threshold']}. 'weighted' re-weights strata to the full pool's prevalence. "
                    f"Mean per-clip WER on uncorrupted clips: Whisper {cw['whisper']:.3f}, "
                    f"Scribe {cw['scribe']:.3f}; WER correlation {sc['wer_correlation']:.2f}."),
              ("table", table(pd.DataFrame(rows).T.reset_index(names="rule"))),
              ("h3", "Flag rate by corruption type"),
              ("table", table(ft.reset_index(names="corruption")))]  # fmt: skip

    zs = res["zero_shot_wer"]
    B += [("h2", "Downstream"),
          ("p", f"Whisper-base corpus WER against the dataset's own labels (label/audio "
                f"consistency): raw {zs['raw']:.3f} -> curated {zs['curated']:.3f} "
                f"(ground-truth clean subset: {zs['oracle_clean']:.3f}).")]  # fmt: skip
    if "downstream" in res:
        ds = res["downstream"]
        fig_downstream(ds, figs / "downstream.png")
        sm = pd.DataFrame(ds["summary"]).T
        B += [("p", f"Whisper-tiny fine-tuned for {cfg.eval.finetune.steps} steps x "
                    f"{cfg.eval.finetune.batch_size} clips on each arm, evaluated on "
                    f"{ds['heldout_clips']} held-out clips. Zero-shot: {ds['zero_shot_wer']:.4f}."),
              ("img", "figures/downstream.png", "downstream"),
              ("table", table(sm.reset_index(names="arm")))]  # fmt: skip

    if "probe" in res:
        pr = res["probe"]
        fig_downstream(
            pr, figs / "probe.png", "CTC probe on frozen Whisper-base encoder (dots = seeds)"
        )
        sm = pd.DataFrame(pr["summary"]).T
        B += [("h3", "CTC probe trained from scratch on each arm"),
              ("p", f"Frozen Whisper-base encoder states -> 2-layer head -> character CTC, "
                    f"{cfg.eval.probe.steps} steps x {cfg.eval.probe.batch_size} clips per arm, "
                    f"{len(cfg.eval.probe.seeds)} seeds, greedy decoding, {pr['heldout_clips']} "
                    f"held-out clips. Unlike a full fine-tune, the head can only learn from the labels."),
              ("img", "figures/probe.png", "probe"),
              ("table", table(sm.reset_index(names="arm")))]  # fmt: skip

    B += [
        ("h2", "Data card"),
        ("img", "figures/distributions.png", "distributions"),
        ("md", (paths.stage("export") / "DATA_CARD.md").read_text().split("\n", 2)[2]),
    ]
    th = pd.DataFrame(metrics)
    cols = [c for c in ["stage", "executor", "workers", "clips", "wall_s", "clips_per_s",
                        "x_realtime", "parallel_efficiency"] if c in th]  # fmt: skip
    B += [
        ("h2", "Throughput"),
        ("img", "figures/throughput.png", "throughput"),
        ("table", table(th[cols])),
    ]
    return B


def to_markdown(B) -> str:
    out = []
    for b in B:
        kind = b[0]
        if kind in ("h1", "h2", "h3"):
            out.append("#" * int(kind[1]) + " " + b[1])
        elif kind in ("p", "md"):
            out.append(b[1])
        elif kind == "img":
            out.append(f"![{b[2]}]({b[1]})")
        elif kind == "table":
            df = b[1]
            out.append("| " + " | ".join(df.columns) + " |")
            out.append("|" + "|".join("---" for _ in df.columns) + "|")
            out += ["| " + " | ".join(map(str, r)) + " |" for r in df.itertuples(index=False)]
        out.append("")
    return "\n".join(out)


def to_html(B) -> str:
    body = []
    for b in B:
        kind = b[0]
        if kind in ("h1", "h2", "h3"):
            body.append(f"<{kind}>{html.escape(b[1])}</{kind}>")
        elif kind == "p":
            body.append(f"<p>{html.escape(b[1])}</p>")
        elif kind == "md":
            body.append(f"<pre>{html.escape(b[1])}</pre>")
        elif kind == "img":
            body.append(f'<img src="{b[1]}" alt="{html.escape(b[2])}">')
        elif kind == "table":
            body.append(b[1].to_html(index=False, border=0, classes="t"))
    css = (
        "body{font:14px/1.5 system-ui,sans-serif;max-width:900px;margin:2rem auto;color:#191919;"
        "padding:0 1rem}img{max-width:100%}table.t{border-collapse:collapse;margin:.5rem 0 1.5rem;"
        "font-variant-numeric:tabular-nums}table.t td,table.t th{padding:3px 10px;border-bottom:"
        "1px solid #e6e6e6;text-align:right}table.t td:first-child,table.t th:first-child{"
        "text-align:left}pre{background:#f6f6f6;padding:1rem;overflow:auto}h2{margin-top:2rem}"
    )
    return (
        f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>voicesieve report</title>"
        f"<style>{css}</style></head><body>{''.join(body)}</body></html>"
    )


def build_report(cfg: Config) -> Path:
    paths = Paths(cfg)
    B = blocks(cfg, paths)
    paths.report.mkdir(parents=True, exist_ok=True)
    (paths.report / "REPORT.md").write_text(to_markdown(B))
    (paths.report / "report.html").write_text(to_html(B))
    log.info("[report] %s", paths.report / "report.html")
    return paths.report / "REPORT.md"
