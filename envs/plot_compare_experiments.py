import argparse
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib.pyplot as plt
import pandas as pd


DEFAULT_CSV_PATH = r"D:\Project\llm_sac\experiment_records\summary_index_q_dominant_realistic.csv"
DEFAULT_BATCH_METRICS = ["avg_reward", "avg_power"]
DEFAULT_BATCH_TARGET_VARS = ["n_users", "user_conn_limit"]
DEFAULT_BATCH_OUTPUT_DIR = "./batch_plots"

REWARD_MODES = ["full"]
TARGET_VARS = ["n_users", "user_conn_limit"]
BASE_MODELS = ["q", "d", "p"]
METRIC_CANDIDATES = [
    "avg_reward",
    "avg_delay",
    "avg_energy",
    "avg_local_ratio",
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

REWARD_SUFFIX = {
    "standard": "sta",
    "reliable": "rel",
    "survival": "sur",
    "full": "full",
}

DISPLAY_NAMES = {
    "q": "Qwen3",
    "d": "DeepSeek-R1",
    "p": "Phi-3",
    "n_users": "Number of Users",
    "user_conn_limit": "Connection Limit",
    "avg_reward": "Average Reward",
    "avg_delay": "Average Delay",
    "avg_energy": "Average Energy",
    "avg_local_ratio": "Average Local Ratio",
    "avg_offloading_ratio": "Average Offloading Ratio",
    "avg_power": "Average Power",
    "avg_rate": "Average Rate",
    "avg_ee": "Average EE",
    "avg_ap_queue": "Average AP Queue",
    "avg_timeout_count": "Average Timeout Count",
    "avg_uav_lowbat_count": "Average UAV Low-Battery Count",
    "avg_user_lowbat_count": "Average User Low-Battery Count",
    "avg_unassigned_count": "Average Unassigned Count",
}


def pretty_name(key: str) -> str:
    return DISPLAY_NAMES.get(key, key)


def normalize_bool(series: pd.Series) -> pd.Series:
    if pd.api.types.is_bool_dtype(series):
        return series

    normalized = series.astype(str).str.strip().str.lower().map(
        {"true": True, "false": False, "1": True, "0": False}
    )
    return normalized.fillna(False)


def load_data(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)

    required_cols = {
        "model_name",
        "reward_mode",
        "bypass_attention",
        "target_var_name",
        "test_value",
    }
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    df["bypass_attention"] = normalize_bool(df["bypass_attention"])
    df["test_value"] = pd.to_numeric(df["test_value"], errors="coerce")
    df = df.dropna(subset=["test_value"]).copy()
    return df


def build_model_name(model_prefix: str, reward_mode: str) -> str:
    return f"{model_prefix}{REWARD_SUFFIX[reward_mode]}"


def build_fixed_filters(args: argparse.Namespace) -> Dict[str, object]:
    fixed_filters: Dict[str, object] = {
        "n_users": args.fixed_n_users,
        "n_aps": args.fixed_n_aps,
        "pref_dim": args.fixed_pref_dim,
        "episode_length": args.fixed_episode_length,
    }
    if args.fixed_deterministic is not None:
        fixed_filters["deterministic"] = args.fixed_deterministic == "true"
    if args.fixed_decentralized_execution is not None:
        fixed_filters["decentralized_execution"] = (
            args.fixed_decentralized_execution == "true"
        )
    return fixed_filters


def pick_series(
    df: pd.DataFrame,
    reward_mode: str,
    target_var_name: str,
    metric: str,
    include_bypass: bool = True,
    fixed_filters: Optional[Dict[str, object]] = None,
) -> List[dict]:
    if metric not in df.columns:
        raise ValueError(f"Metric column not found: {metric}")
    if reward_mode not in REWARD_MODES:
        raise ValueError(f"reward_mode must be one of {REWARD_MODES}")
    if target_var_name not in TARGET_VARS:
        raise ValueError(f"target_var_name must be one of {TARGET_VARS}")

    sub = df[
        (df["reward_mode"] == reward_mode)
        & (df["target_var_name"] == target_var_name)
    ].copy()

    if fixed_filters:
        for col, val in fixed_filters.items():
            if col in sub.columns and val is not None:
                sub = sub[sub[col] == val]

    lines = []
    bypass_values = [False, True] if include_bypass else [False]

    for model_prefix in BASE_MODELS:
        model_name = build_model_name(model_prefix, reward_mode)
        for bypass in bypass_values:
            cur = sub[
                (sub["model_name"] == model_name)
                & (sub["bypass_attention"] == bypass)
            ].copy()
            if cur.empty:
                continue

            cur = cur.sort_values("test_value")
            label = pretty_name(model_prefix)
            if bypass:
                label = f"{label}-NTE"

            lines.append(
                {
                    "label": label,
                    "x": cur["test_value"].tolist(),
                    "y": cur[metric].tolist(),
                    "rows": len(cur),
                }
            )

    return lines


def configure_plot_style() -> None:
    plt.rcParams["font.family"] = "Times New Roman"
    plt.rcParams["font.serif"] = ["Times New Roman"]
    plt.rcParams["mathtext.fontset"] = "stix"
    plt.rcParams["axes.unicode_minus"] = False


def save_figure(fig: plt.Figure, save_path: Optional[str]) -> None:
    if not save_path:
        return

    save_path_obj = Path(save_path)
    save_path_obj.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path_obj, dpi=300, bbox_inches="tight")
    print(f"Saved plot: {save_path_obj}")


def plot_lines(
    lines: List[dict],
    target_var_name: str,
    metric: str,
    save_path: Optional[str] = "./plot.png",
    show: bool = True,
    legend_fontsize: float = 16,
    legend_outside: bool = False,
    interactive_legend: bool = False,
) -> None:
    if not lines:
        raise ValueError("No data available for the selected filters.")

    configure_plot_style()

    fig, ax = plt.subplots(figsize=(10.8, 6.2))
    markers = ["o", "s", "^", "D", "v", "*"]
    linestyles = ["-", "--", "-.", ":", "-", "--"]

    for i, line in enumerate(lines):
        ax.plot(
            line["x"],
            line["y"],
            marker=markers[i % len(markers)],
            linestyle=linestyles[i % len(linestyles)],
            linewidth=2.2,
            markersize=6,
            label=line["label"],
        )

    ax.set_xlabel(pretty_name(target_var_name), fontsize=14)
    ax.set_ylabel(pretty_name(metric), fontsize=14)
    ax.tick_params(axis="both", labelsize=12)
    ax.grid(True, alpha=0.3)

    if legend_outside:
        legend = ax.legend(
            loc="center left",
            bbox_to_anchor=(1.02, 0.5),
            fontsize=legend_fontsize,
            frameon=True,
            borderaxespad=0.0,
        )
        fig.tight_layout(rect=[0.0, 0.0, 0.83, 1.0])
    else:
        legend = ax.legend(loc="best", fontsize=legend_fontsize, frameon=True)
        fig.tight_layout()

    if show:
        if interactive_legend:
            legend.set_draggable(True, use_blit=True, update="bbox")
            print("Legend is draggable. Drag it to a better position, then close the window to save.")
        plt.show()
        save_figure(fig, save_path)
    else:
        save_figure(fig, save_path)
        plt.close(fig)


def print_dataset_summary(df: pd.DataFrame) -> None:
    print("\n===== Dataset Summary =====")
    print(f"Total rows: {len(df)}")
    for col in ["model_name", "reward_mode", "target_var_name", "bypass_attention"]:
        if col in df.columns:
            vals = sorted(df[col].dropna().astype(str).unique().tolist())
            print(f"{col}: {vals}")
    metrics = [c for c in METRIC_CANDIDATES if c in df.columns]
    print(f"Available metrics: {metrics}")
    print("===========================\n")


def build_batch_save_path(
    output_dir: str, reward_mode: str, metric: str, target_var_name: str
) -> Path:
    return Path(output_dir) / reward_mode / f"{metric}__vs__{target_var_name}.png"


def generate_batch_plots(
    df: pd.DataFrame,
    output_dir: str,
    include_bypass: bool,
    legend_fontsize: float,
    fixed_filters: Optional[Dict[str, object]] = None,
) -> List[Path]:
    saved_paths: List[Path] = []

    for reward_mode in REWARD_MODES:
        for metric in DEFAULT_BATCH_METRICS:
            for target_var_name in DEFAULT_BATCH_TARGET_VARS:
                lines = pick_series(
                    df=df,
                    reward_mode=reward_mode,
                    target_var_name=target_var_name,
                    metric=metric,
                    include_bypass=include_bypass,
                    fixed_filters=fixed_filters,
                )

                if not lines:
                    print(
                        f"Skipped empty plot: reward_mode={reward_mode}, "
                        f"metric={metric}, x={target_var_name}"
                    )
                    continue

                save_path = build_batch_save_path(
                    output_dir=output_dir,
                    reward_mode=reward_mode,
                    metric=metric,
                    target_var_name=target_var_name,
                )
                plot_lines(
                    lines=lines,
                    target_var_name=target_var_name,
                    metric=metric,
                    save_path=str(save_path),
                    show=False,
                    legend_fontsize=legend_fontsize,
                    legend_outside=False,
                )
                saved_paths.append(save_path)

    return saved_paths


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot experiment comparison lines from the archived summary CSV."
    )
    parser.add_argument(
        "--csv",
        type=str,
        default=DEFAULT_CSV_PATH,
        help="Path to the input summary CSV.",
    )
    parser.add_argument(
        "--reward_mode",
        type=str,
        default="full",
        choices=REWARD_MODES,
        help="Reward mode for single-plot mode.",
    )
    parser.add_argument(
        "--x",
        type=str,
        default="n_users",
        choices=TARGET_VARS,
        help="X-axis variable for single-plot mode.",
    )
    parser.add_argument(
        "--y",
        type=str,
        default="avg_reward",
        help="Y-axis metric for single-plot mode.",
    )
    parser.add_argument(
        "--no_bypass",
        action="store_true",
        help="Exclude the NTE variants from plotting.",
    )
    parser.add_argument(
        "--save",
        type=str,
        default="./plot.png",
        help="Output path for single-plot mode.",
    )
    parser.add_argument(
        "--no_show",
        action="store_true",
        help="Save the figure without opening a window.",
    )
    parser.add_argument(
        "--legend_fontsize",
        type=float,
        default=16,
        help="Legend font size.",
    )
    parser.add_argument(
        "--legend_outside",
        action="store_true",
        help="Place the legend outside the plot area.",
    )
    parser.add_argument(
        "--interactive_legend",
        action="store_true",
        help="Enable draggable legend in single-plot mode and save after the window closes.",
    )
    parser.add_argument(
        "--batch_all",
        action="store_true",
        help="Generate all 16 plots: 4 reward modes x 2 metrics x 2 x-axes.",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=DEFAULT_BATCH_OUTPUT_DIR,
        help="Output directory for batch plot generation.",
    )
    parser.add_argument("--fixed_n_users", type=int, default=None)
    parser.add_argument("--fixed_n_aps", type=int, default=None)
    parser.add_argument("--fixed_pref_dim", type=int, default=None)
    parser.add_argument("--fixed_episode_length", type=int, default=None)
    parser.add_argument(
        "--fixed_deterministic",
        type=str,
        default=None,
        choices=["true", "false"],
    )
    parser.add_argument(
        "--fixed_decentralized_execution",
        type=str,
        default=None,
        choices=["true", "false"],
    )
    parser.add_argument(
        "--summary",
        action="store_true",
        help="Print dataset summary and exit.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    df = load_data(args.csv)

    if args.summary:
        print_dataset_summary(df)
        return

    fixed_filters = build_fixed_filters(args)

    if args.batch_all:
        saved_paths = generate_batch_plots(
            df=df,
            output_dir=args.output_dir,
            include_bypass=False,
            legend_fontsize=args.legend_fontsize,
            fixed_filters=fixed_filters,
        )
        print(f"Generated {len(saved_paths)} plots in: {Path(args.output_dir).resolve()}")
        return

    lines = pick_series(
        df=df,
        reward_mode=args.reward_mode,
        target_var_name=args.x,
        metric=args.y,
        include_bypass=False,
        fixed_filters=fixed_filters,
    )

    print(f"Found {len(lines)} lines for the current selection:")
    for line in lines:
        print(f"- {line['label']} ({line['rows']} points)")

    plot_lines(
        lines=lines,
        target_var_name=args.x,
        metric=args.y,
        save_path=args.save,
        show=not args.no_show,
        legend_fontsize=args.legend_fontsize,
        legend_outside=args.legend_outside,
        interactive_legend=args.interactive_legend,
    )


if __name__ == "__main__":
    main()
