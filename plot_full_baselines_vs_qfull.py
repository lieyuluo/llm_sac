import os
from typing import List, Optional

import pandas as pd
import matplotlib.pyplot as plt

plt.rcParams["font.family"] = "Times New Roman"
plt.rcParams["axes.unicode_minus"] = False

# =========================
# User config
# =========================
ORIGINAL_CSV = r"D:\Project\llm_sac\experiment_records\summary_index_q_dominant_realistic_v2_modified.csv"
BASELINE_CSV = r"D:\Project\llm_sac\experiment_records\crossed_full_mode_baseline_supplement.csv"
OUTPUT_DIR = r"D:\Project\llm_sac\experiment_records\full_mode_compare_plots1"

# Metrics to plot. You can edit this list freely.
ALL_METRICS = [
    "avg_reward",
    "avg_delay",
    "avg_energy",
    "avg_offloading_ratio",
    "avg_power",
    "avg_rate",
    "avg_ee",
    "avg_ap_queue",
    "avg_timeout_count",
    "avg_uav_lowbat_count",
    "avg_user_lowbat_count",
    "avg_unassigned_count",
]

EXCLUDED_METRICS = {
    "avg_delay",
    "avg_energy",
    "avg_offloading_ratio",
    "avg_power",
    "avg_rate",
    "avg_ee",
    "avg_ap_queue",
}

METRICS = [metric for metric in ALL_METRICS if metric not in EXCLUDED_METRICS]

# Which x-axes to plot
TARGET_VARS = ["n_users", "user_conn_limit"]

# Only compare against qfull / full / bypass_attention=False
QFULL_MODEL_NAME = "qfull"
REWARD_MODE = "full"
BYPASS_ATTENTION = False

# Set True to also display figures interactively
SHOW_FIGURES = False

# =========================
# Plot helpers
# =========================
Y_LABELS = {
    "avg_reward": "Average Reward",
    "avg_delay": "Average Delay",
    "avg_energy": "Average Energy",
    "avg_local_ratio": "Average Local Ratio",
    "avg_offloading_ratio": "Average Offloading Ratio",
    "avg_power": "Average Transmit Power",
    "avg_rate": "Average Rate",
    "avg_ee": "Average Energy Efficiency",
    "avg_ap_queue": "Average AP Queue",
    "avg_timeout_count": "Average Timeout Count",
    "avg_uav_lowbat_count": "Average UAV Low-Battery Count",
    "avg_user_lowbat_count": "Average User Low-Battery Count",
    "avg_unassigned_count": "Average Unassigned Count",
}

# 为每个模型指定不同的标记形状 (Marker)
MARKERS = {
    "LTSAC": "o",  # 圆形
    "V-SAC": "s",  # 正方形
    "T-SAC": "^",  # 上三角形
    "SAC-Scalar": "D",  # 菱形
    "Heuristic Offloading": "v",  # 下三角形
    "Local-Only": "X",  # 叉号
}


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def load_qfull_data(original_csv: str) -> pd.DataFrame:
    df = pd.read_csv(original_csv)

    required_cols = {
        "model_name",
        "reward_mode",
        "bypass_attention",
        "target_var_name",
        "test_value",
    }
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns in original CSV: {sorted(missing)}")

    qfull_df = df[
        (df["model_name"] == QFULL_MODEL_NAME)
        & (df["reward_mode"] == REWARD_MODE)
        & (df["bypass_attention"] == BYPASS_ATTENTION)
        ].copy()

    if qfull_df.empty:
        raise ValueError(
            "No qfull rows found with conditions: "
            f"model_name={QFULL_MODEL_NAME}, reward_mode={REWARD_MODE}, "
            f"bypass_attention={BYPASS_ATTENTION}"
        )

    qfull_df["baseline"] = "LTSAC"
    return qfull_df


def load_baseline_data(baseline_csv: str) -> pd.DataFrame:
    df = pd.read_csv(baseline_csv)
    required_cols = {"baseline", "target_var_name", "test_value"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns in baseline CSV: {sorted(missing)}")
    return df.copy()


def combine_for_plot(qfull_df: pd.DataFrame, baseline_df: pd.DataFrame, metric: str, target_var: str) -> pd.DataFrame:
    q = qfull_df[qfull_df["target_var_name"] == target_var].copy()
    b = baseline_df[baseline_df["target_var_name"] == target_var].copy()

    needed = ["baseline", "target_var_name", "test_value", metric]
    for col in needed:
        if col not in q.columns and col not in b.columns:
            raise ValueError(f"Metric/column '{col}' not found in both sources.")

    q = q[["baseline", "target_var_name", "test_value", metric]].copy()
    b = b[["baseline", "target_var_name", "test_value", metric]].copy()

    merged = pd.concat([q, b], ignore_index=True)
    merged = merged.sort_values(["baseline", "test_value"]).reset_index(drop=True)
    return merged


def plot_one_metric(data: pd.DataFrame, metric: str, target_var: str, save_dir: str) -> str:
    plt.figure(figsize=(8, 5))

    order = [
        "LTSAC",
        "V-SAC",
        "T-SAC",
        "SAC-Scalar",
        "Heuristic Offloading",
        "Local-Only",
    ]

    for name in order:
        sub = data[data["baseline"] == name].sort_values("test_value")
        if sub.empty:
            continue
        # 这里使用 MARKERS 字典来赋予不同的 marker
        marker_style = MARKERS.get(name, "o")
        plt.plot(sub["test_value"], sub[metric], marker=marker_style, linewidth=2, label=name)

    plt.xlabel(target_var)
    plt.ylabel(Y_LABELS.get(metric, metric))
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()

    save_name = f"{metric}__vs__{target_var}__qfull_compare.png"
    save_path = os.path.join(save_dir, save_name)
    plt.savefig(save_path, dpi=300, bbox_inches="tight")

    if SHOW_FIGURES:
        plt.show()
    else:
        plt.close()

    return save_path


def make_summary_grid(qfull_df: pd.DataFrame, baseline_df: pd.DataFrame, target_var: str, metrics: List[str],
                      save_dir: str) -> Optional[str]:
    metrics = [m for m in metrics if m in qfull_df.columns and m in baseline_df.columns]
    if not metrics:
        return None

    n = len(metrics)
    ncols = 3
    nrows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(5.5 * ncols, 4.2 * nrows))
    axes = axes.flatten()

    order = [
        "LTSAC",
        "V-SAC",
        "T-SAC",
        "SAC-Scalar",
        "Heuristic Offloading",
        "Local-Only",
    ]

    for ax, metric in zip(axes, metrics):
        data = combine_for_plot(qfull_df, baseline_df, metric, target_var)
        for name in order:
            sub = data[data["baseline"] == name].sort_values("test_value")
            if sub.empty:
                continue

            # 这里同样使用 MARKERS 字典来赋予不同的 marker
            marker_style = MARKERS.get(name, "o")
            ax.plot(sub["test_value"], sub[metric], marker=marker_style, linewidth=1.8, label=name)

        ax.set_xlabel(target_var)
        ax.set_ylabel(Y_LABELS.get(metric, metric))
        ax.grid(True, alpha=0.3)

    for j in range(len(metrics), len(axes)):
        fig.delaxes(axes[j])

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False)
    plt.tight_layout(rect=[0, 0, 1, 0.96])

    save_path = os.path.join(save_dir, f"summary_grid__{target_var}__qfull_compare.png")
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    if SHOW_FIGURES:
        plt.show()
    else:
        plt.close(fig)
    return save_path


def main() -> None:
    ensure_dir(OUTPUT_DIR)

    qfull_df = load_qfull_data(ORIGINAL_CSV)
    baseline_df = load_baseline_data(BASELINE_CSV)

    saved_files = []
    for target_var in TARGET_VARS:
        for metric in METRICS:
            if metric not in qfull_df.columns or metric not in baseline_df.columns:
                print(f"[Skip] {metric} not found in both files.")
                continue
            data = combine_for_plot(qfull_df, baseline_df, metric, target_var)
            if data.empty:
                print(f"[Skip] No data for target_var={target_var}, metric={metric}")
                continue
            saved_files.append(plot_one_metric(data, metric, target_var, OUTPUT_DIR))

        grid_path = make_summary_grid(qfull_df, baseline_df, target_var, METRICS, OUTPUT_DIR)
        if grid_path:
            saved_files.append(grid_path)

    print("Saved files:")
    for path in saved_files:
        print(path)


if __name__ == "__main__":
    main()