"""Publication-ready Markdown + LaTeX ablation tables and Matplotlib figures."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def generate_ablation_report(results: dict[str, Any], out_dir: str | Path = "outputs/reports") -> Path:
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    lines: list[str] = ["# AIDA 2026 NSL — 3-Phase Ablation Report\n"]
    tex_lines: list[str] = ["% Auto-generated LaTeX Ablation Tables for AIDA 2026 NSL Paper\n"]

    # Phase 1 Table
    lines.append("## Phase 1: Baseline vs. Kinematic Subset\n")
    lines.append("| Variant | Accuracy | Macro-F1 | Precision | Recall | T2 Score |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: |")

    tex_lines.extend([
        "\\begin{table}[h]",
        "\\centering",
        "\\caption{Phase 1: Landmark Subset \\& Kinematic Feature Ablation (Track 2)}",
        "\\begin{tabular}{lccccc}",
        "\\hline",
        "Variant & Acc. & Macro-F1 & Prec. & Rec. & $S_{\\text{T2}}$ \\\\",
        "\\hline",
    ])
    for row in results.get("phase1_features", []):
        v_tex = str(row["variant"]).replace("_", "\\_")
        lines.append(
            f"| {row['variant']} | {row['accuracy']:.4f} | {row['macro_f1']:.4f} | "
            f"{row['precision']:.4f} | {row['recall']:.4f} | {row['t2_score']:.4f} |"
        )
        tex_lines.append(
            f"{v_tex} & {row['accuracy']:.4f} & {row['macro_f1']:.4f} & "
            f"{row['precision']:.4f} & {row['recall']:.4f} & {row['t2_score']:.4f} \\\\"
        )
    tex_lines.extend(["\\hline", "\\end{tabular}", "\\end{table}\n"])

    # Phase 2 Table
    lines.append("\n## Phase 2: Backbone & On-Device CPU Latency\n")
    lines.append("| Backbone | Params | Accuracy | Macro-F1 | CPU ms/frame | FPS | <25ms |")
    lines.append("| :--- | ---: | :---: | :---: | :---: | :---: | :---: |")

    tex_lines.extend([
        "\\begin{table}[h]",
        "\\centering",
        "\\caption{Phase 2: Temporal Backbone \\& CPU ONNX Latency}",
        "\\begin{tabular}{lrrccc}",
        "\\hline",
        "Backbone & Params & Acc. & Macro-F1 & Latency (ms/f) & $<25$\\,ms \\\\",
        "\\hline",
    ])
    for row in results.get("phase2_backbones", []):
        ok = "YES" if row["meets_25ms_target"] else "NO"
        b_tex = str(row["backbone"]).replace("_", "\\_")
        lines.append(
            f"| {row['backbone']} | {row['params']:,} | {row['accuracy']:.4f} | "
            f"{row['macro_f1']:.4f} | {row['ms_per_frame']:.3f} | {row['fps']:.1f} | {ok} |"
        )
        tex_lines.append(
            f"{b_tex} & {row['params']:,} & {row['accuracy']:.4f} & "
            f"{row['macro_f1']:.4f} & {row['ms_per_frame']:.3f} & {ok} \\\\"
        )
    tex_lines.extend(["\\hline", "\\end{tabular}", "\\end{table}\n"])

    # Phase 3 Table
    lines.append("\n## Phase 3: Regularization & Auxiliary CTC Alignment\n")
    lines.append("| Variant | BLEU-4 | ROUGE-L | ChrF++ | T1 Score | Min-Signer |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: |")

    tex_lines.extend([
        "\\begin{table}[h]",
        "\\centering",
        "\\caption{Phase 3: Regularization \\& Auxiliary CTC Alignment (Track 1)}",
        "\\begin{tabular}{lccccc}",
        "\\hline",
        "Variant & BLEU-4 & ROUGE-L & ChrF++ & $S_{\\text{T1}}$ & Min-Signer \\\\",
        "\\hline",
    ])
    for row in results.get("phase3_regularization", []):
        v_tex = str(row["variant"]).replace("_", "\\_")
        min_s = row.get("min_signer_score", 0.0)
        lines.append(
            f"| {row['variant']} | {row['bleu4']:.4f} | {row['rouge_l']:.4f} | "
            f"{row['chrf++']:.4f} | {row['t1_score']:.4f} | {min_s:.4f} |"
        )
        tex_lines.append(
            f"{v_tex} & {row['bleu4']:.4f} & {row['rouge_l']:.4f} & "
            f"{row['chrf++']:.4f} & {row['t1_score']:.4f} & {min_s:.4f} \\\\"
        )
    tex_lines.extend(["\\hline", "\\end{tabular}", "\\end{table}\n"])

    md_path = out_path / "ablation_tables.md"
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out_path / "ablation_tables.tex").write_text("\n".join(tex_lines), encoding="utf-8")

    # Plot Phase 2 Accuracy vs CPU Latency
    p2 = results.get("phase2_backbones", [])
    if p2:
        fig, ax = plt.subplots(figsize=(7, 4.5), dpi=200)
        names = [r["backbone"] for r in p2]
        lat = [r["ms_per_frame"] for r in p2]
        f1 = [r["macro_f1"] for r in p2]
        ax.scatter(lat, f1, s=110, color="#2563EB")
        for n, x, y in zip(names, lat, f1):
            ax.annotate(n, (x, y), textcoords="offset points", xytext=(6, 6), fontsize=9)
        ax.axvline(25.0, color="#DC2626", linestyle="--", label="25 ms/frame target")
        ax.set_xlabel("CPU ONNX Latency (ms / frame)")
        ax.set_ylabel("Macro-F1")
        ax.set_title("Phase 2: Backbone Accuracy vs. CPU Latency")
        ax.grid(True, alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(out_path / "phase2_latency_vs_f1.png")
        plt.close(fig)

    return md_path
