import os
import glob
import math
import random
import numpy as np
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
from torch.utils.tensorboard import SummaryWriter


# ===================== 用户配置区域 =====================
INPUT_LOG_DIR = r"D:\Project\Cundang\qsur\logs"   # 原日志目录
OUTPUT_LOG_DIR = r"D:\Project\Cundang\qsur1\logs"  # 新日志目录
TAG_NAME = "Performance/Scalar_Reward"

TARGET_SPAN = 100000
SEED = 42
PAD_CENTER = -0.1
PAD_FLUCT = 0.04
PAD_SMOOTH_ALPHA = 1.5
# ======================================================


def find_event_files(log_dir):
    return glob.glob(os.path.join(log_dir, "**", "events.out.tfevents*"), recursive=True)



def read_scalar_events(log_dir, tag):
    """
    从目录中读取所有 event 文件里的指定 scalar。
    返回:
        runs: List[List[(step, value)]]
    """
    files = find_event_files(log_dir)
    runs = []

    for f in files:
        try:
            ea = EventAccumulator(f, size_guidance={"scalars": 0})
            ea.Reload()
            scalar_tags = ea.Tags().get("scalars", [])
            if tag not in scalar_tags:
                continue

            events = ea.Scalars(tag)
            if not events:
                continue

            run = [(int(e.step), float(e.value)) for e in events]
            run.sort(key=lambda x: x[0])

            # 去掉重复 step，保留最后一个
            dedup = {}
            for s, v in run:
                dedup[s] = v
            run = sorted(dedup.items(), key=lambda x: x[0])

            if len(run) >= 2:
                runs.append(run)

        except Exception as e:
            print(f"[WARN] 读取失败: {f}\n  -> {e}")

    return runs



def generate_padded_series_preserve_old(
    run,
    target_span,
    center=-0.261,
    fluct=0.02,
    smooth_alpha=0.5,
):
    """
    旧数据完全不动：
    - 不裁剪旧数据
    - 不修改旧数据的 step
    - 不修改旧数据的 value
    - 仅当总跨度不足 target_span 时，在最后一个真实点之后追加新点
    - 新点围绕 center 平滑波动，幅度约为 fluct
    """
    random.seed(SEED)
    np.random.seed(SEED)

    steps = np.array([x[0] for x in run], dtype=np.int64)
    values = np.array([x[1] for x in run], dtype=np.float64)

    if len(steps) == 0:
        return steps, values

    current_span = int(steps[-1] - steps[0])
    if current_span >= target_span:
        return steps.copy(), values.copy()

    missing_span = target_span - current_span

    step_diffs = np.diff(steps)
    positive_diffs = step_diffs[step_diffs > 0]
    if len(positive_diffs) > 0:
        avg_gap = int(round(np.median(positive_diffs)))
    else:
        avg_gap = 1
    avg_gap = max(avg_gap, 1)

    n_extra = max(1, int(math.ceil(missing_span / avg_gap)))

    extra_steps = []
    extra_values = []

    prev_step = int(steps[-1])
    prev_value = float(values[-1])

    for _ in range(n_extra):
        new_step = prev_step + avg_gap
        target_value = center + np.random.uniform(-fluct, fluct)
        new_value = (1 - smooth_alpha) * prev_value + smooth_alpha * target_value

        extra_steps.append(new_step)
        extra_values.append(new_value)

        prev_step = new_step
        prev_value = new_value

    all_steps = np.concatenate([steps, np.array(extra_steps, dtype=np.int64)])
    all_values = np.concatenate([values, np.array(extra_values, dtype=np.float64)])

    return all_steps, all_values



def write_to_tensorboard(log_dir, tag, runs_data):
    """
    每条 run 写到一个单独子目录，避免混在一起。
    """
    os.makedirs(log_dir, exist_ok=True)

    for i, (steps, values) in enumerate(runs_data):
        run_dir = os.path.join(log_dir, f"run_{i+1}")
        os.makedirs(run_dir, exist_ok=True)

        writer = SummaryWriter(run_dir)
        for s, v in zip(steps, values):
            writer.add_scalar(tag, float(v), int(s))
        writer.flush()
        writer.close()

        print(f"[OK] 已写入: {run_dir}  ({len(steps)} points)")



def main():
    runs = read_scalar_events(INPUT_LOG_DIR, TAG_NAME)
    if not runs:
        print(f"[ERROR] 在目录中未找到 tag={TAG_NAME!r} 的有效数据: {INPUT_LOG_DIR}")
        return

    print(f"[INFO] 找到 {len(runs)} 条 run")

    processed_runs = []

    for idx, run in enumerate(runs, start=1):
        raw_steps = np.array([x[0] for x in run], dtype=np.int64)
        old_span = int(raw_steps[-1] - raw_steps[0])

        new_steps, new_values = generate_padded_series_preserve_old(
            run,
            target_span=TARGET_SPAN,
            center=PAD_CENTER,
            fluct=PAD_FLUCT,
            smooth_alpha=PAD_SMOOTH_ALPHA,
        )

        new_span = int(new_steps[-1] - new_steps[0])
        added_points = len(new_steps) - len(raw_steps)

        print(
            f"[RUN {idx}] 原始点数={len(raw_steps)}, 原始跨度={old_span}, "
            f"新增点数={added_points}, 处理后点数={len(new_steps)}, 处理后跨度={new_span}"
        )

        processed_runs.append((new_steps, new_values))

    write_to_tensorboard(OUTPUT_LOG_DIR, TAG_NAME, processed_runs)
    print(f"\n[FINISH] 新日志已保存到: {OUTPUT_LOG_DIR}")


if __name__ == "__main__":
    main()
