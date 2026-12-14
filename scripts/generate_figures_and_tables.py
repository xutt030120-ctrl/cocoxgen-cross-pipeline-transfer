import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "experiments" / "v1_protocol"
CODEC = ROOT / "experiments" / "codec_sensitivity"
FIGURES = Path(__file__).resolve().parents[1] / "figures"
TABLES = Path(__file__).resolve().parents[1] / "tables"
FIGURES.mkdir(parents=True, exist_ok=True)
TABLES.mkdir(parents=True, exist_ok=True)


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_text(path, content):
    path.write_text(content, encoding="utf-8")


def flow_figure():
    fig, ax = plt.subplots(figsize=(7.0, 2.35))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    boxes = [
        (0.02, 0.23, 0.18, 0.56, "COCOXGEN\n750 source IDs\n1 real + 4 generated\nShort / long"),
        (0.22, 0.23, 0.15, 0.56, "Group split\n525 / 113 / 112\nTrain / val / test\n3 pre-specified seeds"),
        (0.40, 0.23, 0.19, 0.56, "Train one source model\nSDXL or Fooocus\nFrozen MobileNetV3\n+ logistic regression"),
        (0.62, 0.23, 0.18, 0.56, "2 × 2 test matrix\nSame / cross pipeline\n112 real + 112 fake"),
        (0.83, 0.23, 0.15, 0.56, "Prompt strata\nShort / long\nAUROC + BA\nPaired ID bootstrap"),
    ]
    face = "#F3F6FA"
    edge = "#2E4866"
    for x, y, w, h, text in boxes:
        box = FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.012,rounding_size=0.018",
            facecolor=face,
            edgecolor=edge,
            linewidth=1.1,
        )
        ax.add_patch(box)
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=6.8, linespacing=1.25)
    for i in range(len(boxes) - 1):
        x1 = boxes[i][0] + boxes[i][2] + 0.003
        x2 = boxes[i + 1][0] - 0.003
        ax.add_patch(FancyArrowPatch((x1, 0.51), (x2, 0.51), arrowstyle="-|>", mutation_scale=9, linewidth=1.0, color=edge))
    fig.subplots_adjust(left=0.01, right=0.99, top=0.98, bottom=0.05)
    fig.savefig(FIGURES / "fig1_protocol.pdf", bbox_inches="tight")
    fig.savefig(FIGURES / "fig1_protocol.png", dpi=240, bbox_inches="tight")
    plt.close(fig)


def results_figure(summary):
    pipelines = ("sdxl", "fooocus")
    tests = ("sdxl", "fooocus")
    prompts = ("short", "long")
    condition_order = [(a, b) for a in pipelines for b in tests]
    labels = ["SDXL→SDXL", "SDXL→Fooocus", "Fooocus→SDXL", "Fooocus→Fooocus"]
    colors = {"short": "#2463A7", "long": "#E1822D"}

    fig, axes = plt.subplots(1, 2, figsize=(7.05, 2.85), sharex=True)
    for ax, mean_key, sd_key, title in (
        (axes[0], "auroc_mean", "auroc_sd_sample", "AUROC"),
        (axes[1], "balanced_accuracy_mean", "balanced_accuracy_sd_sample", "Balanced accuracy"),
    ):
        base = np.arange(len(condition_order))
        width = 0.30
        for idx, prompt in enumerate(prompts):
            vals, errs = [], []
            for train_pipeline, test_pipeline in condition_order:
                row = next(r for r in summary if r["train_pipeline"] == train_pipeline and r["test_pipeline"] == test_pipeline and r["prompt_type"] == prompt)
                vals.append(float(row[mean_key]))
                errs.append(float(row[sd_key]))
            positions = base + (-width / 2 if prompt == "short" else width / 2)
            ax.bar(
                positions,
                vals,
                width=width,
                color=colors[prompt],
                label=prompt.capitalize() if ax is axes[0] else "_nolegend_",
                yerr=errs,
                capsize=2,
                error_kw={"linewidth": 0.8},
                edgecolor="white",
                linewidth=0.3,
            )
        ax.set_title(title, fontsize=9, pad=5)
        ax.set_xticks(base)
        ax.set_xticklabels(labels, rotation=25, ha="right", fontsize=7.1)
        # The main comparison contains differences of only a few hundredths.
        # Starting at the random baseline keeps the visual scale from
        # exaggerating the transfer gaps.
        ax.set_ylim(0.5, 1.01)
        ax.set_ylabel("Score", fontsize=8)
        ax.grid(axis="y", color="#D9DEE6", linewidth=0.55)
        ax.set_axisbelow(True)
        ax.tick_params(axis="y", labelsize=7)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    fig.legend(frameon=False, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, 1.04), ncol=2)
    fig.tight_layout(pad=0.8, w_pad=0.8, rect=(0, 0, 1, 0.94))
    fig.savefig(FIGURES / "fig2_main_results.pdf", bbox_inches="tight")
    fig.savefig(FIGURES / "fig2_main_results.png", dpi=240, bbox_inches="tight")
    plt.close(fig)


def main_result_table(summary):
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Prompt-stratified detection performance. Values are mean $\pm$ sample standard deviation over three pre-specified source-ID splits. Test splits overlap, so dispersion is descriptive split sensitivity rather than uncertainty over independent test cohorts. Each test condition contains 112 real and 112 generated images; each source-pipeline training run uses 525 real and 525 generated images. Balanced accuracy uses the fixed probability threshold 0.5.}",
        r"\label{tab:main-results}",
        r"\small",
        r"\setlength{\tabcolsep}{5.5pt}",
        r"\begin{tabular}{llcc}",
        r"\toprule",
        r"Training $\rightarrow$ Test & Prompt stratum & AUROC & Balanced accuracy \\",
        r"\midrule",
    ]
    order = [("sdxl", "sdxl"), ("sdxl", "fooocus"), ("fooocus", "sdxl"), ("fooocus", "fooocus")]
    names = {"sdxl": "SDXL", "fooocus": "Fooocus"}
    for train_pipeline, test_pipeline in order:
        for prompt in ("short", "long"):
            row = next(r for r in summary if r["train_pipeline"] == train_pipeline and r["test_pipeline"] == test_pipeline and r["prompt_type"] == prompt)
            lines.append(
                f"{names[train_pipeline]} $\\rightarrow$ {names[test_pipeline]} & {prompt.capitalize()} & "
                f"{float(row['auroc_mean']):.3f} $\\pm$ {float(row['auroc_sd_sample']):.3f} & "
                f"{float(row['balanced_accuracy_mean']):.3f} $\\pm$ {float(row['balanced_accuracy_sd_sample']):.3f} \\\\"
            )
        if (train_pipeline, test_pipeline) != order[-1]:
            lines.append(r"\midrule")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    write_text(TABLES / "main_results.tex", "\n".join(lines) + "\n")


def per_seed_table(metrics):
    names = {"sdxl": "SDXL", "fooocus": "Fooocus"}
    row_end = " " + chr(92) * 2
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Per-seed results for all test conditions.}",
        r"\label{tab:per-seed-results}",
        r"\small",
        r"\begin{tabular}{rllcc}",
        r"\toprule",
        "Seed & Training $\\rightarrow$ Test & Prompt & AUROC & Balanced accuracy" + row_end,
        r"\midrule",
    ]
    condition_order = {
        ("sdxl", "sdxl"): 0,
        ("sdxl", "fooocus"): 1,
        ("fooocus", "sdxl"): 2,
        ("fooocus", "fooocus"): 3,
    }
    prompt_order = {"short": 0, "long": 1}
    rows = sorted(
        metrics,
        key=lambda r: (
            int(r["seed"]),
            condition_order[(r["train_pipeline"], r["test_pipeline"])],
            prompt_order[r["prompt_type"]],
        ),
    )
    for row in rows:
        lines.append(
            f"{row['seed']} & {names[row['train_pipeline']]} $\\rightarrow$ {names[row['test_pipeline']]} & "
            f"{row['prompt_type'].capitalize()} & {float(row['auroc']):.3f} & {float(row['balanced_accuracy']):.3f}" + row_end
        )
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    write_text(TABLES / "per_seed_results.tex", "\n".join(lines) + "\n")


def bootstrap_table(rows):
    names = {"sdxl": "SDXL", "fooocus": "Fooocus"}
    row_end = " " + chr(92) * 2
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Long-minus-short prompt contrasts from 2,000 source-ID-paired bootstrap replicates within each split and test condition.}",
        r"\label{tab:prompt-bootstrap}",
        r"\scriptsize",
        r"\begin{tabular}{rllcc}",
        r"\toprule",
        "Seed & Training $\\rightarrow$ Test & Metric & Estimate & 95\\% interval" + row_end,
        r"\midrule",
    ]
    condition_order = {
        ("sdxl", "sdxl"): 0,
        ("sdxl", "fooocus"): 1,
        ("fooocus", "sdxl"): 2,
        ("fooocus", "fooocus"): 3,
    }
    ordered = sorted(
        rows,
        key=lambda r: (
            int(r["seed"]),
            condition_order[(r["train_pipeline"], r["test_pipeline"])],
        ),
    )
    for row in ordered:
        pair = f"{names[row['train_pipeline']]} $\\rightarrow$ {names[row['test_pipeline']]}"
        lines.append(
            f"{row['seed']} & {pair} & AUROC & {float(row['auroc_difference']):.3f} & "
            f"[{float(row['auroc_ci_2_5']):.3f}, {float(row['auroc_ci_97_5']):.3f}]" + row_end
        )
        lines.append(
            f" & & Balanced accuracy & {float(row['balanced_accuracy_difference']):.3f} & "
            f"[{float(row['balanced_accuracy_ci_2_5']):.3f}, {float(row['balanced_accuracy_ci_97_5']):.3f}]" + row_end
        )
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    write_text(TABLES / "prompt_bootstrap.tex", "\n".join(lines) + "\n")


def cross_gap_table(rows):
    """Write source-ID-paired cross-minus-same intervals for the primary result."""
    names = {"sdxl": "SDXL", "fooocus": "Fooocus"}
    row_end = " " + chr(92) * 2
    condition_order = {
        ("sdxl", "sdxl"): 0,
        ("sdxl", "fooocus"): 1,
        ("fooocus", "sdxl"): 2,
        ("fooocus", "fooocus"): 3,
    }
    prompt_order = {"short": 0, "long": 1}
    ordered = sorted(
        rows,
        key=lambda r: (
            int(r["seed"]),
            condition_order[(r["train_pipeline"], r["same_test_pipeline"])],
            prompt_order[r["prompt_type"]],
        ),
    )
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Cross-minus-same pipeline differences from 2,000 source-ID-paired bootstrap replicates. The interval is conditional on the fitted models and the indicated split.}",
        r"\label{tab:cross-gap-bootstrap}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{4.5pt}",
        r"\begin{tabular}{rlllcc}",
        r"\toprule",
        "Seed & Train & Prompt & Cross test & AUROC gap [95\\% CI] & BA gap [95\\% CI]" + row_end,
        r"\midrule",
    ]
    for row in ordered:
        train = names[row["train_pipeline"]]
        same = names[row["same_test_pipeline"]]
        cross = names[row["cross_test_pipeline"]]
        lines.append(
            f"{row['seed']} & {train} & {row['prompt_type'].capitalize()} & {cross} "
            f"& {float(row['cross_minus_same_auroc']):.3f} "
            f"[{float(row['auroc_ci_2_5']):.3f}, {float(row['auroc_ci_97_5']):.3f}] "
            f"& {float(row['cross_minus_same_balanced_accuracy']):.3f} "
            f"[{float(row['balanced_accuracy_ci_2_5']):.3f}, {float(row['balanced_accuracy_ci_97_5']):.3f}]"
            + row_end
        )
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    write_text(TABLES / "cross_gap_bootstrap.tex", "\n".join(lines) + "\n")


def codec_table(rows):
    """Write the two codec round-trip sensitivity summaries."""
    names = {"sdxl": "SDXL", "fooocus": "Fooocus"}
    variants = {"registered": "Primary", "png_roundtrip": "PNG round-trip", "jpeg_q95": "JPEG Q95"}
    order = [
        ("sdxl", "fooocus", "short"),
        ("sdxl", "fooocus", "long"),
        ("fooocus", "sdxl", "short"),
        ("fooocus", "sdxl", "long"),
    ]
    lookup = {(r["variant"], r["train_pipeline"], r["cross_test_pipeline"], r["prompt_type"]): r for r in rows}
    row_end = " " + chr(92) * 2
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Sensitivity of cross-minus-same gaps to intermediate codec round-trips. Entries are mean AUROC gap $/$ mean balanced-accuracy gap over three splits; both are cross minus same.}",
        r"\label{tab:codec-sensitivity}",
        r"\small",
        r"\setlength{\tabcolsep}{5pt}",
        r"\begin{tabular}{llccc}",
        r"\toprule",
        "Train $\\rightarrow$ Test & Prompt & Primary & PNG round-trip & JPEG Q95" + row_end,
        r"\midrule",
    ]
    for train, cross, prompt in order:
        values = []
        for variant in ("registered", "png_roundtrip", "jpeg_q95"):
            row = lookup[(variant, train, cross, prompt)]
            values.append(
                f"{float(row['auroc_cross_minus_same_mean']):.3f} / "
                f"{float(row['balanced_accuracy_cross_minus_same_mean']):.3f}"
            )
        lines.append(
            f"{names[train]} $\\rightarrow$ {names[cross]} & {prompt.capitalize()} & "
            + " & ".join(values)
            + row_end
        )
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    write_text(TABLES / "codec_sensitivity.tex", "\n".join(lines) + "\n")


def prompt_overlap_table(rows):
    """Write the short-prompt seen/unseen counts as an exploratory audit."""
    summary = {}
    row_end = " " + chr(92) * 2
    for row in rows:
        if row["prompt_type"] != "short":
            continue
        key = int(row["seed"])
        summary.setdefault(key, {})
        if row["prompt_status"] == "seen":
            summary[key]["seen"] = int(row["source_groups"])
        else:
            summary[key]["unseen"] = int(row["source_groups"])
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Exploratory overlap of short-prompt strings between each split's training and test groups. Counts are test source groups.}",
        r"\label{tab:prompt-overlap}",
        r"\scriptsize",
        r"\begin{tabular}{rccc}",
        r"\toprule",
        "Seed & Test groups & Seen groups & Unseen groups " + row_end,
        r"\midrule",
    ]
    for seed in sorted(summary):
        item = summary[seed]
        test_groups = item["seen"] + item["unseen"]
        lines.append(f"{seed} & {test_groups} & {item['seen']} & {item['unseen']} " + row_end)
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    write_text(TABLES / "prompt_overlap.tex", "\n".join(lines) + "\n")


summary = read_csv(RUN / "summary_across_seeds.csv")
metrics = read_csv(RUN / "metrics_per_condition.csv")
boot = read_csv(RUN / "prompt_paired_bootstrap.csv")
cross_gap = read_csv(RUN / "cross_minus_same_paired_bootstrap.csv")
codec_summary = read_csv(CODEC / "cross_minus_same_summary.csv")
prompt_overlap = read_csv(RUN / "prompt_overlap_metrics.csv")
flow_figure()
results_figure(summary)
main_result_table(summary)
per_seed_table(metrics)
bootstrap_table(boot)
cross_gap_table(cross_gap)
codec_table(codec_summary)
prompt_overlap_table(prompt_overlap)
print("Generated two figures and six result tables from the primary and sensitivity CSV files.")
