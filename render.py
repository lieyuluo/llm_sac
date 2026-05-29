import os
import glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib as mpl
from matplotlib.ticker import ScalarFormatter
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

# ===================== 用户配置区域 =====================
ALGORITHMS = {
    r"Qwen3": "D:\\Project\\Cundang\\qsur1/logs",
    r"DeepSeek—R1": "D:\\Project\\Cundang\\dsur/logs",
    r"Phi-3": "D:\\Project\\Cundang\\psur/logs",

}
#r"$lr=3 \times 10^{-6}$": "D:\\Project\\Cundang\\qfull/logs",
TAG_NAME = "Performance/Scalar_Reward"
SMOOTH_WEIGHT = 0.8
OUTPUT_FILENAME = "comparison_result.png"
LAST_K_STEPS = 100000
"""

"""

# =======================================================
def smooth(scalars, weight):
    last = scalars[0]
    smoothed = []
    for point in scalars:
        smoothed_val = last * weight + (1 - weight) * point
        smoothed.append(smoothed_val)
        last = smoothed_val
    return np.array(smoothed)


def read_data_from_dir(log_dir, tag):
    files = glob.glob(os.path.join(log_dir, "**", "events.out.tfevents*"), recursive=True)
    all_runs_data = []
    for f in files:
        try:
            ea = EventAccumulator(f, size_guidance={'scalars': 0})
            ea.Reload()
            if tag in ea.Tags()['scalars']:
                events = ea.Scalars(tag)
                df = pd.DataFrame({'step': [e.step for e in events], 'value': [e.value for e in events]})
                all_runs_data.append(df)
        except Exception as e:
            print(f"Error reading {f}: {e}")
    return all_runs_data


def process_and_align_data(data_list, last_k_steps=100000):
    if not data_list:
        return None, None, None

    cropped_data = []

    for df in data_list:
        if df.empty:
            continue

        max_step = df['step'].max()
        start_step = max_step - last_k_steps

        # 仅保留最后 100k 的数据
        df_tail = df[df['step'] >= start_step].copy()
        if df_tail.empty:
            continue

        # 横坐标重新从 0 开始
        df_tail['step'] = df_tail['step'] - df_tail['step'].min()
        cropped_data.append(df_tail)

    if not cropped_data:
        return None, None, None

    max_common_step = min(df['step'].max() for df in cropped_data)
    common_steps = np.linspace(0, max_common_step, 1000)

    interpolated_values = []
    for df in cropped_data:
        values = smooth(df['value'].values, SMOOTH_WEIGHT) if SMOOTH_WEIGHT > 0 else df['value'].values
        interpolated_values.append(np.interp(common_steps, df['step'].values, values))

    return common_steps, np.mean(interpolated_values, axis=0), np.std(interpolated_values, axis=0)


def plot_main():
    # 强制全局字体为 Times New Roman
    plt.rcParams['font.family'] = 'serif'
    plt.rcParams['font.serif'] = ['Times New Roman'] + plt.rcParams['font.serif']
    plt.rcParams['mathtext.fontset'] = 'stix'

    plt.style.use('seaborn-v0_8-whitegrid')
    plt.rcParams['axes.facecolor'] = 'white'
    plt.rcParams['grid.color'] = '#F0F0F0'

    fig, ax = plt.subplots(figsize=(11, 8))

    line_styles = ['-', '--', '-.', ':', '-', '--', '-.']
    markers = ['o', 's', '^', 'D', 'v', 'p', '*']

    cmap = mpl.colormaps['Set1']
    colors = cmap(np.linspace(0, 1, len(ALGORITHMS)))

    print("=== 开始处理数据 ===")

    for idx, (label_name, dir_path) in enumerate(ALGORITHMS.items()):
        data_list = read_data_from_dir(dir_path, TAG_NAME)
        if not data_list:
            print(f"警告: 路径下未找到数据: {dir_path}")
            continue

        x, mean, std = process_and_align_data(data_list, LAST_K_STEPS)
        if x is None:
            print(f"警告: 路径下数据不足以处理: {dir_path}")
            continue
        color = colors[idx]
        m = markers[idx % len(markers)]

        # 1. 绘制主线条
        ax.plot(x, mean, color=color, label=label_name, linewidth=2.5,
                linestyle=line_styles[idx % len(line_styles)],
                marker=m, markevery=80, markersize=8,
                markerfacecolor='white', markeredgewidth=1.5)

        # 2. 绘制线条结尾图标 (新增点)
        ax.plot(x[-1], mean[-1], color=color, marker=m,
                markersize=8,
                markerfacecolor='white',
                markeredgewidth=1.5)

        # 标准差填充
        ax.fill_between(x, mean - std, mean + std, color=color, alpha=0.1)

    # 标签
    ax.set_xlabel("Training Steps", fontsize=16, fontweight='bold')
    ax.set_ylabel("Average Reward", fontsize=16, fontweight='bold')

    # 纵轴范围
    ax.set_ylim(-0.4, -0.05)

    # 横坐标科学计数法
    formatter = ScalarFormatter(useMathText=True)
    formatter.set_scientific(True)
    formatter.set_powerlimits((0, 0))
    ax.xaxis.set_major_formatter(formatter)
    ax.xaxis.get_offset_text().set_fontsize(14)

    # 图例设置 (放大图例并放在右下角)
    ax.legend(loc='lower right',
              ncol=1,
              frameon=True,
              edgecolor='black',
              fancybox=False,
              shadow=False,
              fontsize=18,  # 放大字号
              borderpad=1.0,  # 增加内边距
              labelspacing=0.8)

    ax.grid(True, which='major', linestyle='-', alpha=0.4)
    plt.tight_layout()

    plt.savefig(OUTPUT_FILENAME, dpi=300)
    print(f"\n=== 图片已保存为 {OUTPUT_FILENAME} ===")
    plt.show()


if __name__ == "__main__":
    plot_main()