# !/usr/bin/env python
import sys
import os
import socket
import setproctitle
import numpy as np
from pathlib import Path
import torch
from gymnasium import spaces

# 获取当前目录的父目录并添加到 sys.path，确保能导入模块
parent_dir = os.path.abspath(os.path.join(os.getcwd(), "."))
sys.path.append(parent_dir)

from config import get_config
from envs.env_wrappers import DummyVecEnv
from envs.UCCF import UAVEnv
from runner.env_runner import SACRunner as Runner


def make_train_env(all_args):
    def get_env_fn(rank):
        def init_env():
            env = UAVEnv(args=all_args)
            return env
        return init_env
    return DummyVecEnv([get_env_fn(i) for i in range(all_args.n_rollout_threads)])

def make_eval_env(all_args):
    """
    创建评估环境 (逻辑同上，种子不同)
    """

    def get_env_fn(rank):
        def init_env():
            env = UAVEnv(args= all_args,seed=all_args.seed * 50000 + rank * 1000)
            return env
        return init_env
    return DummyVecEnv([get_env_fn(i) for i in range(all_args.n_rollout_threads)])

def parse_args(args, parser):
    all_args = parser.parse_known_args(args)[0]
    return all_args


def main(args):
    # --- 1. 获取配置 ---
    parser = get_config()
    all_args = parse_args(args, parser)

    # --- 2. CUDA 设置 ---
    if all_args.cuda and torch.cuda.is_available():
        print("Choose to use gpu...")
        device = torch.device("cuda:0")
        torch.set_num_threads(all_args.n_training_threads)
        if all_args.cuda_deterministic:
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.deterministic = True
    else:
        print("Choose to use cpu...")
        device = torch.device("cpu")
        torch.set_num_threads(all_args.n_training_threads)
    all_args.device = device

    # --- 3. 结果路径设置 ---


    # --- 3. 结果路径设置 ---

    # 1. 设置基础路径: results/algorithm_name
    base_dir = Path("results") / all_args.algorithm_name
    base_dir.mkdir(parents=True, exist_ok=True)

    # 2. 计算 run 编号
    # 扫描现有的 runX 文件夹，提取数字并找到最大值
    existing_runs = [
        int(p.name.replace('run', ''))
        for p in base_dir.iterdir()
        if p.is_dir() and p.name.startswith('run') and p.name.replace('run', '').isdigit()
    ]

    # 如果存在历史运行，则 +1，否则从 1 开始
    curr_run_num = max(existing_runs) + 1 if existing_runs else 1
    run_dir = base_dir / f"run{curr_run_num}"

    # 3. 创建最终目录
    run_dir.mkdir(parents=True, exist_ok=True)

    # 设置进程标题
    setproctitle.setproctitle(
        str(all_args.algorithm_name) + "-" + str(all_args.env_name))

    # --- 5. 随机种子设置 ---
    torch.manual_seed(all_args.seed)
    torch.cuda.manual_seed_all(all_args.seed)
    np.random.seed(all_args.seed)

    # --- 6. 环境初始化 ---
    envs = make_train_env(all_args)
    eval_envs = make_eval_env(all_args) if all_args.use_eval else None

    # [关键] 确定 Agent 数量
    # 在 User-Centric 模式下，决策主体是用户
    num_agents = all_args.n_users

    # --- 7. 打包配置字典 ---
    config = {
        "all_args": all_args,
        "envs": envs,
        "eval_envs": eval_envs,
        "num_agents": num_agents,  # 传给 Runner，决定初始化多少个 Policy
        "device": device,
        "run_dir": run_dir,
    }

    # --- 8. 实例化 Runner 并开始训练 ---
    runner = Runner(config)
    runner.run()

    # --- 9. 结束清理 ---
    envs.close()
    if all_args.use_eval and eval_envs is not envs:
        eval_envs.close()

    if hasattr(runner, "writter"):
        runner.writter.export_scalars_to_json(str(runner.log_dir + '/summary.json'))
        runner.writter.close()


if __name__ == "__main__":
    main(sys.argv[1:])