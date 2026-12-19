"""Plot side-by-side Execution Accuracy and Valid SQL Rate across ablation models."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot ablation results chart.")
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--output-png", required=True)
    parser.add_argument("--title", default="Spider Dev (n=1,034) — Base vs. Raw vs. Curated SFT")
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    entries = [
        ("Base\n(0-shot)", run_dir / "eval_base.json"),
        ("Raw SFT\n(1,000)", run_dir / "eval_raw_1000.json"),
        ("Raw SFT\n(2,600)", run_dir / "eval_raw_all.json"),
        ("Curated v1\n(1k top-Q×C)", run_dir / "eval_curated.json"),
        ("Curated v2\n(1k stratified)", run_dir / "eval_curated_v2.json"),
    ]

    labels, exec_accs, valid_rates = [], [], []
    for label, path in entries:
        if not path.exists():
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        labels.append(label)
        exec_accs.append(data["execution_accuracy"] * 100.0)
        valid_rates.append(data["valid_sql_rate"] * 100.0)

    if not labels:
        raise FileNotFoundError(f"No eval_*.json files found in {run_dir}")

    x = np.arange(len(labels))
    w = 0.36
    fig, ax = plt.subplots(figsize=(10.0, 4.6))
    b1 = ax.bar(x - w / 2, exec_accs, w, label="Execution Accuracy (%)", color="#059669", edgecolor="#0f172a", linewidth=0.6)
    b2 = ax.bar(x + w / 2, valid_rates, w, label="Valid SQL Rate (%)", color="#2563eb", edgecolor="#0f172a", linewidth=0.6)

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                h + 1.2,
                f"{h:.1f}%",
                ha="center",
                va="bottom",
                fontsize=8.8,
                fontweight="bold",
            )

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, min(110, max(exec_accs + valid_rates) + 14))
    ax.set_ylabel("Percentage (%)")
    ax.set_title(args.title)
    ax.legend(frameon=False, loc="upper left")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    fig.tight_layout()
    fig.savefig(args.output_png, dpi=160)
    plt.close(fig)
    print(f"[Plot] Saved {args.output_png}", flush=True)


if __name__ == "__main__":
    main()
