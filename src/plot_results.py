from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_ROOT / "results"
SUMMARY_CSV = RESULTS_DIR / "benchmark_summary.csv"

STYLE = {
    "XGBoost_Exact": {"color": "#D95F02", "marker": "o", "label": "XGBoost (Exact Greedy)"},
    "LightGBM_Hist": {"color": "#1B9E77", "marker": "s", "label": "LightGBM (Histogram)"},
    "CatBoost_Oblivious": {"color": "#7570B3", "marker": "^", "label": "CatBoost (Oblivious Tree)"},
}


def plot_scaling_time(df: pd.DataFrame):
    sub = df[df["scenario"] == "numeric_scaling"]
    if sub.empty:
        return

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))

    for model, st in STYLE.items():
        m = sub[sub["model"] == model].sort_values("n_train")
        axes[0].plot(
            m["n_train"],
            m["total_ms_mean"],
            marker=st["marker"],
            color=st["color"],
            linewidth=2,
            label=st["label"],
        )
        axes[1].loglog(
            m["n_train"],
            m["total_ms_mean"],
            marker=st["marker"],
            color=st["color"],
            linewidth=2,
            label=st["label"],
        )

    axes[0].set_title("Execution Time vs. Sample Size (Linear Scale)")
    axes[0].set_xlabel("Training Rows (N)")
    axes[0].set_ylabel("Total Time (ms)")
    axes[0].grid(True, linestyle="--", alpha=0.5)
    axes[0].legend()

    axes[1].set_title("Execution Time vs. Sample Size (Log-Log Scale)")
    axes[1].set_xlabel("Training Rows (N)")
    axes[1].set_ylabel("Total Time (ms)")
    axes[1].grid(True, which="both", linestyle="--", alpha=0.4)
    axes[1].legend()

    plt.tight_layout()
    out = RESULTS_DIR / "01_scaling_time.png"
    plt.savefig(out, dpi=200)
    plt.close()
    print(f"Generated -> {out}")


def plot_scaling_memory(df: pd.DataFrame):
    sub = df[df["scenario"] == "numeric_scaling"]
    if sub.empty:
        return

    plt.figure(figsize=(7.5, 4.8))
    for model, st in STYLE.items():
        m = sub[sub["model"] == model].sort_values("n_train")
        plt.plot(
            m["n_train"],
            m["peak_mem_mb"],
            marker=st["marker"],
            color=st["color"],
            linewidth=2,
            label=st["label"],
        )

    plt.title("Peak RSS Memory Increase vs. Sample Size (Numeric Scaling)")
    plt.xlabel("Training Rows (N)")
    plt.ylabel("Peak Memory Delta (MB)")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend()
    plt.tight_layout()

    out = RESULTS_DIR / "02_scaling_memory.png"
    plt.savefig(out, dpi=200)
    plt.close()
    print(f"Generated -> {out}")


def plot_categorical_comparison(df: pd.DataFrame):
    sub = df[df["scenario"] == "categorical_skewed"]
    if sub.empty:
        return

    sizes = sorted(sub["n_train"].unique())
    models = list(STYLE.keys())
    x = np.arange(len(sizes))
    width = 0.25

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))

    for idx, model in enumerate(models):
        st = STYLE[model]
        m = sub[sub["model"] == model].set_index("n_train").reindex(sizes)
        offset = (idx - 1) * width
        axes[0].bar(
            x + offset,
            m["total_ms_mean"],
            width,
            color=st["color"],
            label=st["label"],
        )
        axes[1].bar(
            x + offset,
            m["peak_mem_mb"],
            width,
            color=st["color"],
            label=st["label"],
        )

    axes[0].set_title("Categorical-Skewed Data: Total Time (Prep + Fit)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([f"{s:,}" for s in sizes])
    axes[0].set_xlabel("Training Rows (N)")
    axes[0].set_ylabel("Total Time (ms)")
    axes[0].grid(axis="y", linestyle="--", alpha=0.5)
    axes[0].legend()

    axes[1].set_title("Categorical-Skewed Data: Peak Memory Increase")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([f"{s:,}" for s in sizes])
    axes[1].set_xlabel("Training Rows (N)")
    axes[1].set_ylabel("Peak Memory Delta (MB)")
    axes[1].grid(axis="y", linestyle="--", alpha=0.5)
    axes[1].legend()

    plt.tight_layout()
    out = RESULTS_DIR / "03_categorical_comparison.png"
    plt.savefig(out, dpi=200)
    plt.close()
    print(f"Generated -> {out}")


def plot_quality_tradeoff(df: pd.DataFrame):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    scenarios = ["numeric_scaling", "categorical_skewed"]
    titles = [
        "Quality vs. Speed (Numeric, Largest N)",
        "Quality vs. Speed (Categorical-Skewed, Largest N)",
    ]

    for ax, sc, title in zip(axes, scenarios, titles):
        sub = df[df["scenario"] == sc]
        if sub.empty:
            continue
        max_n = sub["n_train"].max()
        sub_max = sub[sub["n_train"] == max_n]

        for model, st in STYLE.items():
            row = sub_max[sub_max["model"] == model]
            if row.empty:
                continue
            t_val = row["total_ms_mean"].values[0]
            auc_val = row["roc_auc"].values[0]
            ax.scatter(
                t_val,
                auc_val,
                s=140,
                color=st["color"],
                marker=st["marker"],
                label=st["label"],
                zorder=3,
            )
            ax.annotate(
                f"{auc_val:.4f}\n({t_val:.0f}ms)",
                (t_val, auc_val),
                textcoords="offset points",
                xytext=(8, 4),
                fontsize=8.5,
            )

        ax.set_title(f"{title} (N={max_n:,})")
        ax.set_xlabel("Total Time (ms)  [Lower is Faster]")
        ax.set_ylabel("ROC-AUC  [Higher is Better]")
        ax.grid(True, linestyle="--", alpha=0.5)
        ax.legend()

    plt.tight_layout()
    out = RESULTS_DIR / "04_quality_tradeoff.png"
    plt.savefig(out, dpi=200)
    plt.close()
    print(f"Generated -> {out}")


def main():
    if not SUMMARY_CSV.exists():
        raise FileNotFoundError(
            f"{SUMMARY_CSV} not found. Run `python3 src/benchmark.py` first."
        )
    df = pd.read_csv(SUMMARY_CSV)
    plot_scaling_time(df)
    plot_scaling_memory(df)
    plot_categorical_comparison(df)
    plot_quality_tradeoff(df)


if __name__ == "__main__":
    main()
