"""Publication-grade ICCV/CVPR training & metabolic evolution report generator.

Reads ``metrics.csv`` and ``plasticity_history.json`` from a training run directory
and exports 300-DPI PNG + Vector PDF figures plus a LaTeX ``booktabs`` summary table
into ``<save_dir>/plots/``:
  1. ``training_curves.{png,pdf}``   : Train/Val Loss + Top-1/Top-5 Accuracy + LR & Phases
  2. ``evolution_dynamics.{png,pdf}``: Metabolic Params/Envelope + GFLOPs + Multi-Axis Rank DNA
  3. ``morphology_heatmap.{png,pdf}``: Birth -> Mid-Plastic -> Crystallized -> Final DNA comparison
  4. ``paper_summary_table.tex``     : LaTeX summary table ready to paste into the paper
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Dict, List, Optional


def _load_metrics_csv(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                rows.append(
                    {
                        "epoch": int(float(row["epoch"])),
                        "lr": float(row.get("lr", 0.0)),
                        "train_loss": float(row.get("train_loss", 0.0)),
                        "regen_loss": float(row.get("regen_loss", 0.0)),
                        "val_loss": float(row.get("val_loss", 0.0)),
                        "val_top1": float(row.get("val_top1", 0.0)),
                        "val_top5": float(row.get("val_top5", 0.0)),
                        "best_top1": float(row.get("best_top1", 0.0)),
                        "params": int(float(row.get("params", 0))),
                        "gflops": float(row.get("gflops", 0.0)),
                        "epoch_time_s": float(row.get("epoch_time_s", 0.0)),
                        "dna": row.get("dna", ""),
                    }
                )
            except (KeyError, ValueError):
                continue
    # Deduplicate by epoch (keep latest entry if resumed)
    by_ep: Dict[int, Dict[str, Any]] = {}
    for r in rows:
        by_ep[r["epoch"]] = r
    return [by_ep[k] for k in sorted(by_ep.keys())]


def _load_plasticity_json(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except Exception:
        return []


def _setup_iccv_style(plt: Any) -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "axes.edgecolor": "#334155",
            "axes.linewidth": 0.9,
            "grid.color": "#CBD5E1",
            "grid.linestyle": "--",
            "grid.linewidth": 0.6,
            "grid.alpha": 0.7,
            "legend.frameon": True,
            "legend.framealpha": 0.92,
            "legend.edgecolor": "#CBD5E1",
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )


def generate_paper_plots(
    save_dir: str | Path,
    total_epochs: Optional[int] = None,
    cooldown_epochs: int = 15,
    max_total_params: Optional[int] = None,
) -> List[Path]:
    """Generate all publication-grade PNG/PDF charts & LaTeX summary table in ``<save_dir>/plots``."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    _setup_iccv_style(plt)

    root = Path(save_dir)
    plots_dir = root / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    metrics = _load_metrics_csv(root / "metrics.csv")
    events = _load_plasticity_json(root / "plasticity_history.json")
    generated: List[Path] = []

    if not metrics:
        return generated

    epochs = [m["epoch"] for m in metrics]
    max_ep = max(total_epochs or 0, max(epochs))
    cryst_ep: Optional[int] = None
    for ev in events:
        if str(ev.get("phase", "")).lower() == "crystallized":
            cryst_ep = int(ev.get("epoch", 0))
            break
    if cryst_ep is None and max_ep >= 10:
        cryst_ep = int(round(max_ep * 0.60))
    cool_start = max(1, max_ep - max(0, int(cooldown_epochs)) + 1) if cooldown_epochs > 0 else None

    # ------------------------------------------------------------------
    # 1. TRAINING & VALIDATION CURVES (Loss + Top-1/Top-5 + Phases)
    # ------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.6), dpi=300)

    def _shade_phases(ax: Any) -> None:
        x_lo, x_hi = min(epochs), max(epochs)
        if cryst_ep is not None and cryst_ep > x_lo:
            ax.axvspan(x_lo, min(cryst_ep, x_hi), color="#EFF6FF", alpha=0.55, zorder=0)
            if x_lo < cryst_ep <= x_hi:
                ax.axvline(cryst_ep, color="#2563EB", ls=":", lw=1.2, alpha=0.85)
        if cool_start is not None and cool_start <= x_hi:
            ax.axvspan(max(cool_start, x_lo), x_hi, color="#FEF3C7", alpha=0.45, zorder=0)
            if x_lo < cool_start <= x_hi:
                ax.axvline(cool_start, color="#D97706", ls=":", lw=1.2, alpha=0.85)

    _shade_phases(ax1)
    train_l = [m["train_loss"] for m in metrics]
    val_l = [m["val_loss"] for m in metrics]
    reg_l = [m["regen_loss"] for m in metrics]
    ax1.plot(epochs, train_l, color="#1E40AF", lw=2.0, label="Train Loss (CE+KD+Regen)")
    ax1.plot(epochs, val_l, color="#DC2626", lw=2.0, label="Val CE Loss")
    if any(r > 0 for r in reg_l):
        ax1.plot(epochs, reg_l, color="#0D9488", lw=1.4, ls="--", label="Planarian Regen Loss")
    ax1.set_title("Optimization & Regeneration Convergence")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.grid(True)
    ax1.legend(loc="upper right", fontsize=8.5)

    _shade_phases(ax2)
    top1 = [m["val_top1"] * 100.0 for m in metrics]
    top5 = [m["val_top5"] * 100.0 for m in metrics]
    lrs = [m["lr"] for m in metrics]
    ax2.plot(epochs, top1, color="#059669", lw=2.2, label="Val Top-1 (%)")
    ax2.plot(epochs, top5, color="#7C3AED", lw=1.9, ls="-.", label="Val Top-5 (%)")

    best_idx = int(np.argmax(top1))
    best_ep = epochs[best_idx]
    best_t1 = top1[best_idx]
    best_t5 = top5[best_idx]
    ax2.scatter([best_ep], [best_t1], color="#059669", s=46, zorder=5, edgecolor="white", linewidth=1.2)
    ax2.annotate(
        f"Best: {best_t1:.2f}% (Ep {best_ep})",
        xy=(best_ep, best_t1),
        xytext=(-14, -22) if best_ep > (min(epochs) + max(epochs)) * 0.6 else (10, -18),
        textcoords="offset points",
        fontsize=8.5,
        fontweight="bold",
        color="#065F46",
        bbox=dict(boxstyle="round,pad=0.25", fc="#ECFDF5", ec="#10B981", lw=0.8),
        arrowprops=dict(arrowstyle="->", color="#059669", lw=0.9),
    )

    ax2_lr = ax2.twinx()
    ax2_lr.plot(epochs, lrs, color="#94A3B8", lw=1.1, ls=":", alpha=0.85, label="LR")
    ax2_lr.set_ylabel("Learning Rate", color="#64748B", fontsize=8.5)
    ax2_lr.tick_params(axis="y", labelcolor="#64748B", labelsize=8)
    ax2_lr.spines["right"].set_color("#94A3B8")

    ax2.set_title("Validation Accuracy & Phase Schedule")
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

    # ------------------------------------------------------------------
    # 2. METABOLIC EVOLUTION DYNAMICS (Params + GFLOPs + Multi-Axis DNA)
    # ------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.6), dpi=300)

    params_m = [m["params"] / 1e6 for m in metrics]
    gflops = [m["gflops"] for m in metrics]
    ax1.plot(epochs, params_m, color="#1D4ED8", lw=2.2, label="Live Total Params (M)")
    if events:
        ev_eps = [int(ev.get("epoch", 0)) for ev in events]
        ev_env = [int(ev.get("envelope_budget", 0)) / 1e6 for ev in events]
        if any(e > 0 for e in ev_env):
            ax1.plot(ev_eps, ev_env, color="#F59E0B", lw=1.6, ls="--", label="Metabolic Envelope Cap (M)")
    cap_p = max_total_params or (int(events[-1].get("envelope_budget", 0)) if events else 0)
    if cap_p > 0:
        ax1.axhline(cap_p / 1e6, color="#DC2626", lw=1.3, ls=":", label=f"Hard Ceiling ({cap_p/1e6:.2f}M)")
    ax1.set_title("Dual-Budget Metabolic Conservation")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Total Parameters (M)", color="#1D4ED8")
    ax1.grid(True)

    if any(g > 0 for g in gflops):
        ax1_gf = ax1.twinx()
        ax1_gf.plot(epochs, gflops, color="#0D9488", lw=1.8, ls="-.", label="Deployed GFLOPs (@224)")
        ax1_gf.set_ylabel("GFLOPs (@224x224)", color="#0D9488")
        ax1_gf.tick_params(axis="y", labelcolor="#0D9488")
        lines1, labels1 = ax1.get_legend_handles_labels()
        lines2, labels2 = ax1_gf.get_legend_handles_labels()
        ax1.legend(lines1 + lines2, labels1 + labels2, loc="lower right", fontsize=8.0)
    else:
        ax1.legend(loc="lower right", fontsize=8.5)

    # Right panel: Per-stage mean spectral rank + Non-Local Chemotaxis ranks across evolution events
    if events:
        ev_x = [int(ev.get("epoch", 0)) for ev in events]
        stage_colors = ["#64748B", "#0284C7", "#7C3AED", "#DC2626"]
        stage_names = [r"$\Omega_4$ (s0) mean $r$", r"$\Omega_8$ (s1) mean $r$", r"$\Omega_{16}$ (s2) mean $r$", r"$\Omega_{32}$ (s3) mean $r$"]
        for s in range(4):
            means = []
            for ev in events:
                sr = ev.get("stage_step_ranks", [])
                vals = sr[s] if s < len(sr) and sr[s] else [0]
                means.append(float(sum(vals)) / max(len(vals), 1))
            ax2.plot(ev_x, means, marker="o", ms=3.5, lw=1.9, color=stage_colors[s], label=stage_names[s])
        # Non-local ranks on s2, s3 if recorded
        has_nl = any(ev.get("nonlocal_ranks") for ev in events)
        if has_nl:
            nl2 = [ev["nonlocal_ranks"][2] if len(ev.get("nonlocal_ranks", [])) > 2 else 0 for ev in events]
            nl3 = [ev["nonlocal_ranks"][3] if len(ev.get("nonlocal_ranks", [])) > 3 else 0 for ev in events]
            if any(x > 0 for x in nl2):
                ax2.plot(ev_x, nl2, ls="--", lw=1.6, color="#A855F7", label=r"$\Omega_{16}$ NonLocal $d_k$")
            if any(x > 0 for x in nl3):
                ax2.plot(ev_x, nl3, ls="--", lw=1.6, color="#F97316", label=r"$\Omega_{32}$ NonLocal $d_k$")
        ax2.set_title("Autonomous Multi-Scale Spectral & Non-Local Evolution")
        ax2.set_xlabel("Evolution Event Epoch")
        ax2.set_ylabel("Spectral Rank ($r_t$, $d_k$)")
        ax2.grid(True)
        ax2.legend(loc="upper left", ncol=2, fontsize=7.8)
    else:
        ax2.text(0.5, 0.5, "No plasticity events recorded yet", ha="center", va="center", color="#64748B")
        ax2.set_title("Autonomous Multi-Scale Evolution")

    fig.tight_layout()
    for ext in ("png", "pdf"):
        out = plots_dir / f"evolution_dynamics.{ext}"
        fig.savefig(out, dpi=300, bbox_inches="tight")
        generated.append(out)
    plt.close(fig)

    # ------------------------------------------------------------------
    # 3. MORPHOLOGY EVOLUTION HEATMAP (Snapshots across training)
    # ------------------------------------------------------------------
    if events:
        snap_indices = sorted(set([0, len(events) // 3, (2 * len(events)) // 3, len(events) - 1]))
        snaps = [events[i] for i in snap_indices]
        mat_rows = []
        row_labels = []
        for ev in snaps:
            sr = ev.get("stage_step_ranks", [[0]] * 4)
            st = ev.get("stage_steps", [0] * 4)
            nl = ev.get("nonlocal_ranks", [0, 0, 0, 0]) or [0, 0, 0, 0]
            mean_r = [sum(sr[s]) / max(len(sr[s]), 1) if s < len(sr) else 0.0 for s in range(4)]
            mat_rows.append(
                [
                    float(st[0]), float(st[1]), float(st[2]), float(st[3]),
                    mean_r[0], mean_r[1], mean_r[2], mean_r[3],
                    float(nl[2]) if len(nl) > 2 else 0.0,
                    float(nl[3]) if len(nl) > 3 else 0.0,
                ]
            )
            tag = "Cryst." if str(ev.get("phase", "")).lower() == "crystallized" else "Plastic"
            row_labels.append(f"Ep {ev.get('epoch', 0):03d} ({tag})")
        col_labels = [
            "T0", "T1", "T2", "T3",
            "r0", "r1", "r2", "r3",
            "NL2", "NL3",
        ]
        mat = np.array(mat_rows, dtype=np.float32)
        col_norm = mat / np.maximum(mat.max(axis=0, keepdims=True), 1e-6)

        fig, ax = plt.subplots(figsize=(9.5, max(2.6, 0.72 * len(snaps) + 1.1)), dpi=300)
        im = ax.imshow(col_norm, cmap="YlGnBu", aspect="auto", vmin=0.0, vmax=1.0)
        ax.set_xticks(range(len(col_labels)))
        ax.set_xticklabels(col_labels, fontweight="bold")
        ax.set_yticks(range(len(row_labels)))
        ax.set_yticklabels(row_labels, fontweight="bold")
        for r_i in range(mat.shape[0]):
            for c_i in range(mat.shape[1]):
                val = mat[r_i, c_i]
                txt = f"{val:.1f}" if (4 <= c_i <= 7 and abs(val - round(val)) > 0.05) else f"{int(round(val))}"
                color = "white" if col_norm[r_i, c_i] > 0.62 else "#0F172A"
                ax.text(c_i, r_i, txt, ha="center", va="center", color=color, fontsize=9, fontweight="bold")
        ax.set_title("Morphological Genome Evolution Across Training Stages")
        fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02, label="Column-Normalized Capacity")
        fig.tight_layout()
        for ext in ("png", "pdf"):
            out = plots_dir / f"morphology_heatmap.{ext}"
            fig.savefig(out, dpi=300, bbox_inches="tight")
            generated.append(out)
        plt.close(fig)

    # ------------------------------------------------------------------
    # 4. LATEX PAPER SUMMARY TABLE
    # ------------------------------------------------------------------
    last = metrics[-1]
    total_hours = sum(m["epoch_time_s"] for m in metrics) / 3600.0
    n_mut = sum(1 for ev in events if any(a != "homeostasis_stable" for a in ev.get("actions", [])))
    tex_lines = [
        "% Auto-generated RG-MorphoPDE Training Summary Table for ICCV 2027",
        r"\begin{table}[t]",
        r"\centering",
        r"\small",
        r"\begin{tabular}{lcccccc}",
        r"\toprule",
        r"Model & Params (M) & GFLOPs & Best Top-1 (\%) & Best Top-5 (\%) & Final Top-1 (\%) & Evol. Mutations \\",
        r"\midrule",
        (
            f"RG-MorphoPDE & {last['params']/1e6:.3f} & {last['gflops']:.3f} & "
            f"\\textbf{{{best_t1:.2f}}} & {best_t5:.2f} & {last['val_top1']*100:.2f} & {n_mut} \\\\"
        ),
        r"\bottomrule",
        r"\end{tabular}",
        (
            f"\\caption{{Training summary over {len(metrics)} epochs ({total_hours:.1f}h). "
            f"Best Top-1 achieved at Epoch {best_ep}. Final DNA: \\texttt{{{last['dna']}}}.}}"
        ),
        r"\label{tab:morphopde_train_summary}",
        r"\end{table}",
        "",
    ]
    tex_path = plots_dir / "paper_summary_table.tex"
    tex_path.write_text("\n".join(tex_lines), encoding="utf-8")
    generated.append(tex_path)
    return generated


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate ICCV/CVPR training & evolution plots.")
    parser.add_argument("--save-dir", type=str, required=True, help="Training output directory with metrics.csv")
    parser.add_argument("--total-epochs", type=int, default=0, help="Total planned epochs (optional)")
    parser.add_argument("--cooldown-epochs", type=int, default=15, help="Cool-down phase length")
    parser.add_argument("--max-total-params", type=int, default=0, help="Hard parameter ceiling (optional)")
    args = parser.parse_args()

    out = generate_paper_plots(
        save_dir=args.save_dir,
        total_epochs=(args.total_epochs if args.total_epochs > 0 else None),
        cooldown_epochs=args.cooldown_epochs,
        max_total_params=(args.max_total_params if args.max_total_params > 0 else None),
    )
    print(f"Generated {len(out)} paper report artifacts in {Path(args.save_dir) / 'plots'}:")
    for p in out:
        print(f"  - {p}")


if __name__ == "__main__":
    main()
