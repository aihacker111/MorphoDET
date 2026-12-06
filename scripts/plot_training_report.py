"""Publication-grade 300-DPI training & living-brain dynamics report generator.

Reads ``metrics.csv`` from a training run directory and exports into ``<save_dir>/plots/``:
  1. ``training_curves.{png,pdf}`` : Train/Val Loss + Predictive Coding Loss + Top-1 (t=1 vs t=T) & Top-5
  2. ``living_dynamics.{png,pdf}`` : Thinking Gain (Delta Top-1 from tick 1 -> T) + Kuramoto R_sync + LR
  3. ``paper_summary_table.tex``   : Clean LaTeX booktabs summary table
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any, Dict, List, Optional


def _load_metrics_csv(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            try:
                rows.append(
                    {
                        "epoch": int(float(row["epoch"])),
                        "phase": row.get("phase", ""),
                        "ticks": int(float(row.get("ticks", 0))),
                        "lr": float(row.get("lr", 0.0)),
                        "train_loss": float(row.get("train_loss", 0.0)),
                        "pc_loss": float(row.get("pc_loss", row.get("regen_loss", 0.0))),
                        "val_loss": float(row.get("val_loss", 0.0)),
                        "val_top1": float(row.get("val_top1", 0.0)),
                        "val_top1_t1": float(row.get("val_top1_t1", 0.0)),
                        "think_gain": float(row.get("think_gain", 0.0)),
                        "val_top5": float(row.get("val_top5", 0.0)),
                        "best_top1": float(row.get("best_top1", 0.0)),
                        "order_param": float(row.get("order_param", 0.0)),
                        "params": int(float(row.get("params", 0))),
                        "gflops": float(row.get("gflops", 0.0)),
                        "epoch_time_s": float(row.get("epoch_time_s", 0.0)),
                        "dna": row.get("dna", ""),
                    }
                )
            except (KeyError, ValueError):
                continue
    by_ep = {r["epoch"]: r for r in rows}
    return [by_ep[k] for k in sorted(by_ep.keys())]


def generate_paper_plots(
    save_dir: str | Path,
    total_epochs: Optional[int] = None,
    cooldown_epochs: int = 15,
) -> List[Path]:
    """Generate 300-DPI PNG/PDF plots and LaTeX summary table in ``<save_dir>/plots``."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "axes.edgecolor": "#334155",
            "grid.color": "#CBD5E1",
            "grid.linestyle": "--",
            "grid.linewidth": 0.6,
            "grid.alpha": 0.7,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )

    root = Path(save_dir)
    plots_dir = root / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    metrics = _load_metrics_csv(root / "metrics.csv")
    generated: List[Path] = []
    if not metrics:
        return generated

    epochs = [m["epoch"] for m in metrics]
    max_ep = max(total_epochs or 0, max(epochs))
    cool_start = max(1, max_ep - max(0, int(cooldown_epochs)) + 1) if cooldown_epochs > 0 else None

    # 1. Training Curves (Loss + Accuracy t=1 vs t=T)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.6), dpi=300)
    if cool_start is not None and cool_start <= max(epochs):
        for ax in (ax1, ax2):
            ax.axvspan(max(cool_start, min(epochs)), max(epochs), color="#FEF3C7", alpha=0.45, zorder=0)

    ax1.plot(epochs, [m["train_loss"] for m in metrics], color="#1E40AF", lw=2.0, label="Total Living Loss")
    ax1.plot(epochs, [m["val_loss"] for m in metrics], color="#DC2626", lw=2.0, label="Val CE Loss")
    if any(m["pc_loss"] > 0 for m in metrics):
        ax1.plot(epochs, [m["pc_loss"] for m in metrics], color="#0D9488", lw=1.5, ls="--", label="Predictive Coding FE")
    ax1.set_title("Active Living Cortex Convergence")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss / Free Energy")
    ax1.grid(True)
    ax1.legend(loc="upper right", fontsize=8.5)

    ax2.plot(epochs, [m["val_top1"] * 100.0 for m in metrics], color="#059669", lw=2.2, label="Val Top-1 (Final Tick T)")
    if any(m["val_top1_t1"] > 0 for m in metrics):
        ax2.plot(epochs, [m["val_top1_t1"] * 100.0 for m in metrics], color="#0284C7", lw=1.6, ls="--", label="Val Top-1 (Tick 1 Gist)")
    ax2.plot(epochs, [m["val_top5"] * 100.0 for m in metrics], color="#7C3AED", lw=1.8, ls="-.", label="Val Top-5 (%)")
    ax2.set_title("Anytime Perception & Thought Accuracy")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy (%)")
    ax2.grid(True)
    ax2.legend(loc="lower right", fontsize=8.5)

    fig.tight_layout()
    for ext in ("png", "pdf"):
        out = plots_dir / f"training_curves.{ext}"
        fig.savefig(out, dpi=300, bbox_inches="tight")
        generated.append(out)
    plt.close(fig)

    # 2. Living Dynamics (Thinking Gain + Kuramoto Synchronization)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.4), dpi=300)
    gains = [m["think_gain"] * 100.0 for m in metrics]
    ax1.plot(epochs, gains, color="#2563EB", lw=2.1, label="Thinking Gain: Top1(T) - Top1(1)")
    ax1.axhline(0.0, color="#64748B", lw=1.0, ls=":")
    ax1.fill_between(epochs, 0.0, gains, color="#3B82F6", alpha=0.18)
    ax1.set_title("Iterative Active-Gaze Thinking Gain")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Delta Top-1 (%)")
    ax1.grid(True)
    ax1.legend(loc="lower right", fontsize=8.5)

    ax2.plot(epochs, [m["order_param"] for m in metrics], color="#9333EA", lw=2.0, label="Kuramoto Order Param R_sync")
    ax2.set_title("Kuramoto Phase Synchronization Dynamics")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Order Parameter R in [0, 1]")
    ax2.set_ylim(0.0, 1.05)
    ax2.grid(True)
    ax2.legend(loc="upper right", fontsize=8.5)

    fig.tight_layout()
    for ext in ("png", "pdf"):
        out = plots_dir / f"living_dynamics.{ext}"
        fig.savefig(out, dpi=300, bbox_inches="tight")
        generated.append(out)
    plt.close(fig)

    # 3. LaTeX summary table
    best_row = max(metrics, key=lambda r: r["val_top1"])
    tex = "\n".join(
        [
            r"\begin{table}[t]",
            r"\centering",
            r"\caption{Active Living Cortex ImageNet-1K Summary.}",
            r"\begin{tabular}{lccccc}",
            r"\toprule",
            r"Model & Params (M) & GFLOPs & Top-1@t=1 (\%) & Top-1@t=T (\%) & Top-5 (\%) \\",
            r"\midrule",
            f"Active Living Cortex & {best_row['params']/1e6:.2f} & {best_row['gflops']:.2f} & "
            f"{best_row['val_top1_t1']*100:.2f} & \\textbf{{{best_row['val_top1']*100:.2f}}} & {best_row['val_top5']*100:.2f} \\\\",
            r"\bottomrule",
            r"\end{tabular}",
            r"\end{table}",
            "",
        ]
    )
    tex_path = plots_dir / "paper_summary_table.tex"
    tex_path.write_text(tex, encoding="utf-8")
    generated.append(tex_path)
    return generated


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Active Living Cortex training plots.")
    parser.add_argument("--save-dir", type=str, required=True)
    parser.add_argument("--total-epochs", type=int, default=300)
    parser.add_argument("--cooldown-epochs", type=int, default=15)
    args = parser.parse_args()
    paths = generate_paper_plots(args.save_dir, total_epochs=args.total_epochs, cooldown_epochs=args.cooldown_epochs)
    print(f"Generated {len(paths)} report files in {Path(args.save_dir) / 'plots'}")


if __name__ == "__main__":
    main()
