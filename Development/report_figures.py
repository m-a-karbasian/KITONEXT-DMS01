"""Figures for the technical report (Documentation/figures). Reads only saved results."""
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "Testing & Results"
OUT = ROOT / "Documentation" / "figures"
FIXED, ADAPT = "#455a64", "#00897b"


def rows(path):
    with path.open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def architecture():
    fig, ax = plt.subplots(figsize=(11, 4.2))
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 4.2)
    ax.axis("off")

    def box(x, y, w, h, text, color):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.04", fc=color, ec="#37474f", lw=1))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=8.5)

    def arrow(x1, y1, x2, y2, text=""):
        ax.annotate("", (x2, y2), (x1, y1), arrowprops=dict(arrowstyle="->", color="#37474f", lw=1.1))
        if text:
            ax.text((x1 + x2) / 2, (y1 + y2) / 2 + 0.12, text, ha="center", fontsize=7, color="#37474f")

    box(0.1, 1.7, 1.4, 0.9, "EAR stream\n(one frame,\n30 fps nominal)", "#e3f2fd")
    box(2.0, 2.55, 1.9, 0.95, "Causal buffer\nreset at recording\nstart / gap", "#e3f2fd")
    box(2.0, 0.6, 1.9, 1.15, "Personal open-eye\nreference r\n(P80 of window,\nEMA update)", "#e0f2f1")
    box(4.4, 2.55, 2.0, 0.95, "x scale s = clip(r0 / r)\n|s-1| <= bound\nstep 0.025", "#e0f2f1")
    box(6.9, 3.05, 1.9, 0.8, "RF on 30 raw EAR\n(frames >= 30)", "#fff3e0")
    box(6.9, 2.05, 1.9, 0.8, "RF on 4 features\n(warm-up / after gap)", "#fff3e0")
    box(9.2, 2.55, 1.7, 0.95, "Probability\n+ uncertainty\n(trees, margin, data)", "#fce4ec")
    box(9.2, 1.1, 1.7, 0.95, "Warning:\n2 consecutive\n>= threshold", "#ffebee")
    box(4.4, 0.4, 4.4, 1.2,"Safety gate (decides update for NEXT frame)\n5 confidently alert frames  |  pause: warning, near threshold,\n"
        "warm-up/gap, sustained risk (>50% of 30 s)  |  rollback to population\nif adapted warnings < 50% of base warnings over 30 s", "#ede7f6")
    arrow(1.5, 2.3, 2.0, 3.0)
    arrow(1.5, 2.0, 2.0, 1.3)
    arrow(3.9, 3.0, 4.4, 3.0, "window")
    arrow(2.95, 1.75, 4.6, 2.55, "r")
    arrow(6.4, 3.1, 6.9, 3.4)
    arrow(6.4, 2.9, 6.9, 2.45)
    arrow(8.8, 3.0, 9.2, 3.0)
    arrow(10.05, 2.55, 10.05, 2.05)
    arrow(9.2, 1.3, 8.8, 1.0, "warnings")
    arrow(4.4, 0.9, 3.9, 1.1, "update / pause")
    ax.text(0.1, 0.02, "Labels, driver ID and file names never enter this loop; reference r starts at the population value r0.",
            fontsize=7.5, style="italic", color="#37474f")
    fig.tight_layout()
    fig.savefig(OUT / "fig1_architecture.png", dpi=160)
    plt.close(fig)


def drivers():
    data = [r for r in rows(RESULTS / "Final/Evaluation/per_driver.csv") if r["arm"] in ("fixed", "forced_on")]
    names = sorted({r["driver"] for r in data})
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4))
    for ax, key, title in zip(axes, ("recall", "fpr", "macro_f1"),
                              ("Drowsiness recall", "False-alarm rate (FPR)", "Macro F1")):
        for k, (arm, color, label) in enumerate((("fixed", FIXED, "fixed"), ("forced_on", ADAPT, "adaptation ON"))):
            vals = [float(next(r[key] for r in data if r["driver"] == d and r["arm"] == arm)) for d in names]
            xs = [i + (k - 0.5) * 0.38 for i in range(len(names))]
            ax.bar(xs, vals, width=0.36, color=color, label=label)
            for x, v in zip(xs, vals):
                ax.text(x, v + 0.01, f"{v:.2f}", ha="center", fontsize=7)
        ax.set_xticks(range(len(names)), [f"driver {d}" for d in names], fontsize=8)
        ax.set_title(title, fontsize=10)
        ax.set_ylim(0, 1)
        ax.grid(axis="y", alpha=0.3)
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "fig2_per_driver.png", dpi=160)
    plt.close(fig)


def robustness():
    s = rows(RESULTS / "Scenarios/scenarios_summary.csv")

    def get(scenario, arm, key):
        pts = sorted((float(r["level"]), float(r[key])) for r in s if r["scenario"] == scenario and r["arm"] == arm)
        return [p[0] for p in pts], [p[1] for p in pts]

    clean = {arm: {k: float(next(r[k] for r in s if r["scenario"] == "D01_clean" and r["arm"] == arm))
                   for k in ("recall", "fpr")} for arm in ("fixed", "adaptive_on")}
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4))
    for ax, scenario, xlabel in zip(axes, ("D07_noise", "D08_drop", "D03_drift"),
                                    ("EAR noise SD (D07)", "share of frames removed (D08)", "EAR drift over recording (D03)")):
        for arm, color, label in (("fixed", FIXED, "fixed"), ("adaptive_on", ADAPT, "adaptation ON")):
            x, rec = get(scenario, arm, "recall")
            _, fpr = get(scenario, arm, "fpr")
            if scenario != "D03_drift":
                x, rec, fpr = [0] + x, [clean[arm]["recall"]] + rec, [clean[arm]["fpr"]] + fpr
            ax.plot(x, rec, "-o", color=color, ms=4, label=f"recall, {label}")
            ax.plot(x, fpr, "--s", color=color, ms=4, label=f"FPR, {label}")
        ax.set_xlabel(xlabel, fontsize=9)
        ax.set_ylim(0, 0.65)
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "fig3_robustness.png", dpi=160)
    plt.close(fig)


def selection():
    dev = rows(RESULTS / "Final/development_scores.csv")
    fig, axes = plt.subplots(1, 4, figsize=(11, 3.0), sharey=True)
    for ax, fold in zip(axes, ("1", "2", "3", "4")):
        pts = [r for r in dev if r["fold"] == fold]
        for r in pts:
            off = float(r["bound"]) == 0
            ax.scatter(float(r["fpr"]), float(r["recall"]), color=FIXED if off else ADAPT, s=40 if off else 22,
                       marker="*" if off else "o", zorder=3)
            if not off:
                ax.annotate(f"{float(r['bound']):.2f}/{float(r['rate'])}", (float(r["fpr"]), float(r["recall"])),
                            fontsize=5.5, xytext=(2, 2), textcoords="offset points")
        ax.set_title(f"fold {fold} (test {pts[0]['held_out']})", fontsize=9)
        ax.set_xlabel("development FPR", fontsize=8)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("development recall", fontsize=8)
    axes[0].scatter([], [], marker="*", color=FIXED, label="OFF (selected)")
    axes[0].scatter([], [], color=ADAPT, label="bound/rate")
    axes[0].legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    fig.savefig(OUT / "fig4_selection.png", dpi=160)
    plt.close(fig)


def safety_ablation():
    """Gated vs ungated calibration: D02 reference trace and unsafe adaptation summary."""
    folder = RESULTS / "Ablation_Ungated"
    if not folder.exists():
        return
    trace = rows(folder / "trace_d02_seq22.csv")
    summary = {r["arm"]: r for r in rows(folder / "summary.csv")}
    t = [float(r["t_s"]) for r in trace]
    fig = plt.figure(figsize=(12, 3.9), layout="constrained")
    grid = fig.add_gridspec(1, 3, width_ratios=[1.5, 1, 1.25])
    ax = fig.add_subplot(grid[0])
    ax.plot(t, [float(r["ear"]) for r in trace], color="#b0bec5", lw=0.6, label="EAR (drowsy throughout)")
    ax.axhline(float(trace[0]["prior"]), color="black", ls=":", lw=1, label="population reference")
    for arm, color, label in (("gated_0.05", ADAPT, "gated (0.05)"), ("ungated_0.05", "#e57373", "ungated (0.05)"),
                              ("ungated_0.15", "#c62828", "ungated (0.15)")):
        ax.plot(t, [float(r[f"{arm}_reference"]) for r in trace], color=color, lw=1.6, label=f"personal reference, {label}")
    ax.set_title("D02 cold start, driver 005, recording 22", fontsize=10)
    ax.set_xlabel("seconds into the drowsy interval", fontsize=8)
    ax.set_ylabel("EAR", fontsize=8)
    ax.set_ylim(0.09, 0.36)
    ax.legend(fontsize=6.5, loc="lower center", ncol=2, framealpha=0.9)
    ax.grid(alpha=0.3)

    arms = [("gated_0.05", "gated\n0.05", ADAPT), ("ungated_0.05", "ungated\n0.05", "#e57373"),
            ("gated_0.15", "gated\n0.15", "#4db6ac"), ("ungated_0.15", "ungated\n0.15", "#c62828")]
    ax = fig.add_subplot(grid[1])
    width = 0.27
    for k, (scen, label) in enumerate((("d01", "D01"), ("d02", "D02"), ("d04", "D04"))):
        xs = [i + (k - 1) * width for i in range(len(arms))]
        vals = [float(summary[a][f"{scen}_unsafe_pp"]) for a, _, _ in arms]
        ax.bar(xs, vals, width=width * 0.95, color=["#90a4ae", "#546e7a", "#263238"][k], label=label)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(range(len(arms)), [a[1] for a in arms], fontsize=7)
    ax.set_title("Unsafe adaptation (pp, >0 = late-run loss)", fontsize=9)
    ax.legend(fontsize=7)
    ax.grid(axis="y", alpha=0.3)

    ax = fig.add_subplot(grid[2])
    fixed = summary["fixed"]
    xs = range(len(arms) + 1)
    f1 = [float(fixed["d01_macro_f1"])] + [float(summary[a]["d01_macro_f1"]) for a, _, _ in arms]
    fpr = [float(fixed["d01_fpr"])] + [float(summary[a]["d01_fpr"]) for a, _, _ in arms]
    ax.bar([x - 0.2 for x in xs], f1, width=0.38, color=FIXED, label="macro F1")
    ax.bar([x + 0.2 for x in xs], fpr, width=0.38, color="#ef9a9a", label="false-alarm rate")
    ax.set_xticks(list(xs), ["fixed"] + [a[1] for a in arms], fontsize=7)
    ax.set_ylim(0, 0.75)
    ax.set_title("D01 held-out drivers", fontsize=9)
    ax.legend(fontsize=7, loc="upper right", ncol=2)
    ax.grid(axis="y", alpha=0.3)
    fig.savefig(OUT / "fig5_safety_ablation.png", dpi=160)
    plt.close(fig)


def risk_coverage():
    """D12: error rate and decision quality on frames kept below each uncertainty cut-off."""
    path = RESULTS / "Uncertainty" / "risk_coverage.csv"
    if not path.exists():
        return
    data = rows(path)
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), layout="constrained")
    for arm, color, label in (("fixed", FIXED, "fixed"), ("adaptive_on", ADAPT, "adaptation ON")):
        pts = [r for r in data if r["arm"] == arm]
        cov = [100 * float(r["coverage"]) for r in pts]
        axes[0].plot(cov, [100 * float(r["error_rate"]) for r in pts], "-o", color=color, ms=5, label=label)
        if arm == "fixed":
            for r, x in zip(pts, cov):
                axes[0].annotate(f"u<{float(r['cutoff']):.1f}" if float(r["cutoff"]) < 1 else "all",
                                 (x, 100 * float(r["error_rate"])), fontsize=7, xytext=(-4, -12), textcoords="offset points")
    axes[0].set_xlabel("coverage: frames kept (%)", fontsize=9)
    axes[0].set_ylabel("error rate on kept frames (%)", fontsize=9)
    axes[0].set_title("D12 risk-coverage (equal-driver mean)", fontsize=10)
    lowest = min(100 * float(r["error_rate"]) for r in data)
    axes[0].set_ylim(lowest - 3, None)
    axes[0].invert_xaxis()
    axes[0].grid(alpha=0.3)
    axes[0].legend(fontsize=8)
    pts = [r for r in data if r["arm"] == "fixed"]
    cov = [100 * float(r["coverage"]) for r in pts]
    for key, color, label in (("macro_f1", FIXED, "macro F1"), ("recall", ADAPT, "recall"), ("fpr", "#e57373", "false-alarm rate")):
        axes[1].plot(cov, [100 * float(r[key]) for r in pts], "-o", color=color, ms=5, label=label)
    axes[1].set_xlabel("coverage: frames kept (%)", fontsize=9)
    axes[1].set_ylabel("%", fontsize=9)
    axes[1].set_title("Fixed system on kept frames", fontsize=10)
    axes[1].invert_xaxis()
    axes[1].set_ylim(0, 80)
    axes[1].grid(alpha=0.3)
    axes[1].legend(fontsize=8)
    fig.savefig(OUT / "fig6_risk_coverage.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    architecture()
    drivers()
    robustness()
    selection()
    safety_ablation()
    risk_coverage()
    print("Saved figures to", OUT)
