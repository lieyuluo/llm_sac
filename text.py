import argparse
import json
import re
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from algorithms.sac_algorithms import PreferencePolicyNetwork
from algorithms.transformer import TransformerEncoder
from envs.UCCF import REWARD_CONFIGS, UAVEnv


# ==================== Manual Config ====================
# 手动配置区：平时改实验时优先看这里。下面这些值既会作为函数默认值，也会作为命令行默认值。
DEFAULT_MODEL_PATH = r"D:\Project\Cundang\drel\models\agent0_model_actor.pt"  # Actor 权重路径；脚本会按同名前缀自动寻找对应的 encoder 权重。
DEFAULT_TARGET_VAR_NAME = "user_conn_limit"  # 要做 sweep 的环境变量名，例如用户连接上限、带宽或功率等。
DEFAULT_TEST_VALUES = [1, 2, 3, 4]  # sweep 时依次测试的取值列表；脚本会对每个值跑完整评估。
DEFAULT_NUM_EPISODES = 8  # 每个测试值重复评估多少个 episode，用于求平均结果。
DEFAULT_N_USERS = 3  # 评估环境中的用户数；需与模型适用场景保持一致。
DEFAULT_EPISODE_LENGTH = 150  # 单个 episode 的最大步数，决定每轮评估时长。
DEFAULT_SEED = 27  # 环境随机种子，用于复现实验结果。
DEFAULT_N_HEADS = 4  # Transformer 编码器的注意力头数；必须和加载权重的结构兼容。
DEFAULT_REWARD_MODE = "reliable"  # 奖励模式覆盖项；可选 standard / reliable / survival / full，且必须与模型偏好维度匹配。
DEFAULT_PREFERENCE = None  # 多目标奖励权重；None 表示各维度等权，传列表则按给定权重归一化。
DEFAULT_DETERMINISTIC = True  # 是否使用确定性动作；True 更适合评估，False 则按策略分布采样。
DEFAULT_DECENTRALIZED_EXECUTION = False  # 是否启用去中心化执行时的注意力 mask。
DEFAULT_BYPASS_ATTENTION = False  # 是否跳过 Transformer attention，仅保留 embedding + pooling 做推理。
DEFAULT_OUTPUT_CSV = None  # 额外导出的 summary CSV 路径；None 表示不单独导出文件。

# 归档配置：用于把每次 sweep 的 summary / episode / config 自动保存下来，方便后续对比。
DEFAULT_ARCHIVE_RESULTS = True  # 是否开启自动归档。
DEFAULT_ARCHIVE_ROOT = "experiment_records"  # 归档根目录；每次运行都会在这里生成 run 子目录和索引表。
DEFAULT_EXPERIMENT_GROUP = "comparison"  # 实验分组名，用于区分 comparison、ablation、sensitivity 等类别。
DEFAULT_METHOD_NAME = "LTSAC"  # 方法名，会写入归档索引，便于后续多方法横向对比。
DEFAULT_VARIANT_NAME = "drel"  # 变体名，用于标记当前模型版本、奖励设置或训练方案。
DEFAULT_NOTES = ""  # 备注信息；会写入归档配置文件，方便记录这次实验的特殊说明。
# ======================================================


UNSUPPORTED_SWEEP_VARS = {"n_aps", "reward_mode"}
SUMMARY_METRIC_MAP = {
    "Avg_Reward": "reward",
    "Avg_Delay": "delay",
    "Avg_Energy": "energy",
    "Avg_Local_Ratio": "local_ratio",
    "Avg_Offloading_Ratio": "offload_ratio",
    "Avg_Power": "power",
    "Avg_Rate": "rate",
    "Avg_EE": "ee",
    "Avg_AP_Queue": "queue",
    "Avg_Timeout_Count": "timeout",
    "Avg_UAV_LowBat_Count": "uav_low_bat",
    "Avg_User_LowBat_Count": "user_low_bat",
    "Avg_Unassigned_Count": "unassigned",
}


def find_latest_actor_checkpoint():
    candidates = list(Path("results").glob("**/models/*_actor.pt"))
    if not candidates:
        return None
    return max(candidates, key=lambda path: path.stat().st_mtime)


def resolve_checkpoint_paths(model_path=None):
    if model_path is None:
        actor_path = find_latest_actor_checkpoint()
        if actor_path is None:
            raise FileNotFoundError(
                "No actor checkpoint was found under results/**/models/. "
                "Please pass --model_path."
            )
    else:
        actor_path = Path(model_path).expanduser()

    if not actor_path.is_absolute():
        actor_path = (Path.cwd() / actor_path).resolve()

    actor_name = actor_path.name
    if actor_name.endswith("_actor.pt"):
        base_path = Path(str(actor_path)[:-len("_actor.pt")])
    elif actor_name.endswith("_actor"):
        base_path = actor_path.with_name(actor_name[:-len("_actor")])
        actor_path = Path(f"{actor_path}.pt")
    elif actor_path.suffix == ".pt":
        base_path = actor_path.with_suffix("")
        actor_path = Path(f"{base_path}_actor.pt")
    else:
        base_path = actor_path
        actor_path = Path(f"{base_path}_actor.pt")

    encoder_path = Path(f"{base_path}_encoder.pt")

    if not actor_path.exists():
        raise FileNotFoundError(f"Actor checkpoint not found: {actor_path}")
    if not encoder_path.exists():
        raise FileNotFoundError(f"Encoder checkpoint not found: {encoder_path}")

    return actor_path, encoder_path


def normalize_state_dict_keys(state_dict):
    if state_dict and all(key.startswith("module.") for key in state_dict.keys()):
        return {key[len("module."):]: value for key, value in state_dict.items()}
    return state_dict


def infer_num_layers(encoder_state):
    layer_ids = set()
    for key in encoder_state.keys():
        if key.startswith("transformer_encoder.layers."):
            parts = key.split(".")
            if len(parts) > 2 and parts[2].isdigit():
                layer_ids.add(int(parts[2]))
    return max(layer_ids) + 1 if layer_ids else 2


def infer_reward_mode(pref_dim):
    matches = [name for name, cfg in REWARD_CONFIGS.items() if len(cfg["indices"]) == pref_dim]
    if len(matches) != 1:
        raise ValueError(f"Could not infer reward_mode from pref_dim={pref_dim}.")
    return matches[0]


def resolve_reward_mode(reward_mode_override, pref_dim):
    inferred_reward_mode = infer_reward_mode(pref_dim)
    if reward_mode_override is None:
        return inferred_reward_mode

    if reward_mode_override not in REWARD_CONFIGS:
        raise ValueError(
            f"Unknown reward_mode={reward_mode_override!r}. "
            f"Available modes: {list(REWARD_CONFIGS.keys())}"
        )

    expected_dim = len(REWARD_CONFIGS[reward_mode_override]["indices"])
    if expected_dim != pref_dim:
        raise ValueError(
            "The selected reward_mode does not match the loaded model. "
            f"reward_mode={reward_mode_override} needs pref_dim={expected_dim}, "
            f"but the checkpoint uses pref_dim={pref_dim}. "
            "Please switch to a checkpoint trained under that reward_mode."
        )

    return reward_mode_override


def load_inference_modules(actor_path, encoder_path, device, n_heads):
    actor_state = normalize_state_dict_keys(torch.load(actor_path, map_location=device))
    encoder_state = normalize_state_dict_keys(torch.load(encoder_path, map_location=device))

    embed_dim, obs_dim = encoder_state["embedding.weight"].shape
    act_dim = actor_state["mean_linear.weight"].shape[0]
    pref_dim = actor_state["linear1.weight"].shape[1] - embed_dim
    if pref_dim <= 0:
        raise ValueError("Invalid checkpoint: failed to infer preference dimension.")
    if (act_dim - 1) % 2 != 0:
        raise ValueError(f"Invalid action dimension {act_dim}; expected 1 + 2 * n_aps.")

    n_aps = (act_dim - 1) // 2
    n_layers = infer_num_layers(encoder_state)
    reward_mode = infer_reward_mode(pref_dim)

    encoder = TransformerEncoder(
        input_dim=obs_dim,
        embed_dim=embed_dim,
        num_heads=n_heads,
        num_layers=n_layers,
    ).to(device)
    actor = PreferencePolicyNetwork(
        hidden_size=embed_dim,
        num_actions=act_dim,
        num_prefs=pref_dim,
    ).to(device)

    encoder.load_state_dict(encoder_state)
    actor.load_state_dict(actor_state)
    encoder.eval()
    actor.eval()

    return encoder, actor, {
        "obs_dim": obs_dim,
        "embed_dim": embed_dim,
        "act_dim": act_dim,
        "pref_dim": pref_dim,
        "n_aps": n_aps,
        "n_layers": n_layers,
        "reward_mode": reward_mode,
    }


def build_env_args(n_users, n_aps, reward_mode, episode_length):
    return SimpleNamespace(
        n_users=int(n_users),
        n_aps=int(n_aps),
        reward_mode=reward_mode,
        episode_length=int(episode_length),
    )


def build_preference(pref_dim, preference=None):
    if preference is None:
        pref = np.ones(pref_dim, dtype=np.float32)
    else:
        pref = np.asarray(preference, dtype=np.float32)
        if pref.shape != (pref_dim,):
            raise ValueError(f"Preference length mismatch: expected {pref_dim}, got {len(pref)}.")

    pref_sum = float(np.sum(pref))
    if pref_sum <= 0:
        raise ValueError("Preference weights must sum to a positive value.")
    return pref / pref_sum


def create_env(target_var_name, value, n_users, n_aps, reward_mode, episode_length, seed):
    if target_var_name in UNSUPPORTED_SWEEP_VARS:
        raise ValueError(
            f"Sweeping {target_var_name} is not supported because it changes the model/env interface."
        )

    env_args = build_env_args(n_users, n_aps, reward_mode, episode_length)
    if hasattr(env_args, target_var_name):
        setattr(env_args, target_var_name, value)

    env = UAVEnv(args=env_args, seed=seed)

    if hasattr(env, target_var_name):
        setattr(env, target_var_name, value)
    elif not hasattr(env_args, target_var_name):
        env.close()
        raise AttributeError(f"Environment attribute not found: {target_var_name}")

    env.reset()
    return env


def select_action(
    obs,
    encoder,
    actor,
    preference,
    device,
    deterministic=True,
    decentralized=False,
    bypass_attention=False,
):
    obs_tensor = torch.as_tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
    pref_tensor = torch.as_tensor(preference, dtype=torch.float32, device=device).unsqueeze(0)

    with torch.no_grad():
        state_feat = encoder(
            obs_tensor,
            decentralized=decentralized,
            bypass_attention=bypass_attention,
        )
        action = actor.get_action(state_feat, pref_tensor, deterministic=deterministic)

    return action.squeeze(0).cpu().numpy()


def sanitize_name(value):
    cleaned = re.sub(r"[^a-zA-Z0-9._-]+", "-", str(value)).strip("-_.")
    return cleaned or "unnamed"


def append_dataframe(csv_path, df):
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        df.to_csv(csv_path, mode="a", header=not csv_path.exists(), index=False)
        return csv_path
    except PermissionError:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        fallback_path = csv_path.with_name(
            f"{csv_path.stem}_pending_{timestamp}{csv_path.suffix}"
        )
        df.to_csv(fallback_path, index=False)
        print(
            "[WARN] Could not append archive index because the file is locked or not writable: "
            f"{csv_path}"
        )
        print(f"[WARN] Saved the current rows to a fallback file instead: {fallback_path}")
        return fallback_path


def to_jsonable(value):
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, dict):
        return {k: to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_jsonable(v) for v in value]
    return value


def make_experiment_metadata(
    actor_path,
    encoder_path,
    spec,
    target_var_name,
    test_values,
    num_episodes,
    n_users,
    episode_length,
    seed,
    n_heads,
    reward_mode,
    preference,
    deterministic,
    decentralized_execution,
    bypass_attention,
    archive_root,
    experiment_group,
    method_name,
    variant_name,
    notes,
):
    created_at = datetime.now().isoformat(timespec="seconds")
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    experiment_id = "_".join(
        [
            timestamp,
            sanitize_name(experiment_group),
            sanitize_name(method_name),
            sanitize_name(variant_name),
            sanitize_name(target_var_name),
        ]
    )

    model_name = actor_path.stem
    if model_name.endswith("_actor"):
        model_name = model_name[:-len("_actor")]

    return {
        "archive_root": str(Path(archive_root).resolve()),
        "variant_name": variant_name,
        "model_name": model_name,
        "model_path": str(actor_path),
        "encoder_path": str(encoder_path),
        "target_var_name": target_var_name,
        "test_values": to_jsonable(list(test_values)),
        "num_episodes": int(num_episodes),
        "n_users": int(n_users),
        "episode_length": int(episode_length),
        "n_heads": int(n_heads),
        "reward_mode": reward_mode,
        "preference": to_jsonable(list(preference)),
        "deterministic": bool(deterministic),
        "decentralized_execution": bool(decentralized_execution),
        "bypass_attention": bool(bypass_attention),
        "n_aps": int(spec["n_aps"]),
        "pref_dim": int(spec["pref_dim"]),
        "embed_dim": int(spec["embed_dim"]),
        "obs_dim": int(spec["obs_dim"]),
        "act_dim": int(spec["act_dim"]),
        "n_layers": int(spec["n_layers"]),
    }


def build_common_columns(metadata):
    return {
        "variant_name": metadata["variant_name"],
        "model_path": metadata["model_path"],
        "reward_mode": metadata["reward_mode"],
        "n_aps": metadata["n_aps"],
        "pref_dim": metadata["pref_dim"],
        "n_users": metadata["n_users"],
        "episode_length": metadata["episode_length"],
        "deterministic": metadata["deterministic"],
        "decentralized_execution": metadata["decentralized_execution"],
        "bypass_attention": metadata["bypass_attention"],
        "target_var_name": metadata["target_var_name"],
        "preference": json.dumps(metadata["preference"]),
    }


def archive_results(summary_df, detail_df, metadata, archive_root):
    archive_root = Path(archive_root)
    if not archive_root.is_absolute():
        archive_root = (Path.cwd() / archive_root).resolve()

    run_dir = archive_root / "runs"
    run_dir.mkdir(parents=True, exist_ok=True)

    summary_path = run_dir / "summary.csv"
    detail_path = run_dir / "episodes.csv"
    config_path = run_dir / "config.json"

    summary_df.to_csv(summary_path, index=False)
    detail_df.to_csv(detail_path, index=False)
    config_path.write_text(
        json.dumps(to_jsonable(metadata), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    summary_index_path = append_dataframe(archive_root / "summary_index.csv", summary_df)
    episode_index_path = append_dataframe(archive_root / "episode_index.csv", detail_df)

    return {
        "archive_root": archive_root,
        "run_dir": run_dir,
        "summary_path": summary_path,
        "detail_path": detail_path,
        "config_path": config_path,
        "summary_index_path": summary_index_path,
        "episode_index_path": episode_index_path,
    }


def run_parameter_sweep(
    model_path=DEFAULT_MODEL_PATH,
    num_episodes=DEFAULT_NUM_EPISODES,
    target_var_name=DEFAULT_TARGET_VAR_NAME,
    test_values=None,
    n_users=DEFAULT_N_USERS,
    episode_length=DEFAULT_EPISODE_LENGTH,
    seed=DEFAULT_SEED,
    n_heads=DEFAULT_N_HEADS,
    reward_mode_override=DEFAULT_REWARD_MODE,
    preference=DEFAULT_PREFERENCE,
    deterministic=DEFAULT_DETERMINISTIC,
    decentralized_execution=DEFAULT_DECENTRALIZED_EXECUTION,
    bypass_attention=DEFAULT_BYPASS_ATTENTION,
    output_csv=DEFAULT_OUTPUT_CSV,
    archive_results_enabled=DEFAULT_ARCHIVE_RESULTS,
    archive_root=DEFAULT_ARCHIVE_ROOT,
    experiment_group=DEFAULT_EXPERIMENT_GROUP,
    method_name=DEFAULT_METHOD_NAME,
    variant_name=DEFAULT_VARIANT_NAME,
    notes=DEFAULT_NOTES,
):
    if test_values is None:
        test_values = DEFAULT_TEST_VALUES

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    actor_path, encoder_path = resolve_checkpoint_paths(model_path)
    encoder, actor, spec = load_inference_modules(actor_path, encoder_path, device, n_heads=n_heads)
    reward_mode = resolve_reward_mode(reward_mode_override, spec["pref_dim"])
    pref = build_preference(spec["pref_dim"], preference)
    metadata = make_experiment_metadata(
        actor_path=actor_path,
        encoder_path=encoder_path,
        spec=spec,
        target_var_name=target_var_name,
        test_values=test_values,
        num_episodes=num_episodes,
        n_users=n_users,
        episode_length=episode_length,
        seed=seed,
        n_heads=n_heads,
        reward_mode=reward_mode,
        preference=pref,
        deterministic=deterministic,
        decentralized_execution=decentralized_execution,
        bypass_attention=bypass_attention,
        archive_root=archive_root,
        experiment_group=experiment_group,
        method_name=method_name,
        variant_name=variant_name,
        notes=notes,
    )
    common_cols = build_common_columns(metadata)

    print(f"Actor checkpoint : {actor_path}")
    print(f"Encoder checkpoint: {encoder_path}")
    print(
        f"Inferred config  : reward_mode={reward_mode}, n_aps={spec['n_aps']}, "
        f"pref_dim={spec['pref_dim']}, embed_dim={spec['embed_dim']}"
    )
    print(f"Preference       : {pref.tolist()}")
    print(f"Bypass attention : {bypass_attention}")

    summary_rows = []
    detail_rows = []

    for value in test_values:
        print(f"\n>>> Testing {target_var_name} = {value} ...")
        env = create_env(
            target_var_name=target_var_name,
            value=value,
            n_users=n_users,
            n_aps=spec["n_aps"],
            reward_mode=reward_mode,
            episode_length=episode_length,
            seed=seed,
        )

        current_metrics = {
            "reward": [],
            "delay": [],
            "energy": [],
            "local_ratio": [],
            "offload_ratio": [],
            "power": [],
            "rate": [],
            "ee": [],
            "queue": [],
            "timeout": [],
            "uav_low_bat": [],
            "user_low_bat": [],
            "unassigned": [],
        }

        try:
            for episode in range(num_episodes):
                obs, _ = env.reset()

                episode_totals = {key: 0.0 for key in current_metrics}
                steps = 0

                while steps < env.max_steps:
                    actions = [
                        select_action(
                            obs=obs[user_idx],
                            encoder=encoder,
                            actor=actor,
                            preference=pref,
                            device=device,
                            deterministic=deterministic,
                            decentralized=decentralized_execution,
                            bypass_attention=bypass_attention,
                        )
                        for user_idx in range(env.n_users)
                    ]

                    next_obs, rewards, terminated, truncated, infos = env.step(
                        np.asarray(actions, dtype=np.float32)
                    )
                    dones = np.logical_or(terminated, truncated)

                    scalar_rewards = rewards @ pref
                    episode_totals["reward"] += float(np.mean(scalar_rewards))
                    episode_totals["delay"] += float(np.mean([info["T_total"] for info in infos]))
                    episode_totals["energy"] += float(np.mean([info["E_total"] for info in infos]))
                    episode_totals["offload_ratio"] += float(
                        np.mean([info["Offloading_Ratio"] for info in infos])
                    )
                    episode_totals["local_ratio"] += float(
                        np.mean([1.0 - info["Offloading_Ratio"] for info in infos])
                    )
                    episode_totals["power"] += float(np.mean([info["Tx_Power"] for info in infos]))
                    episode_totals["rate"] += float(np.mean([info["User_Rate"] for info in infos]))
                    episode_totals["ee"] += float(np.mean([info["Raw_EE"] for info in infos]))
                    episode_totals["queue"] += float(np.mean([info["Avg_AP_Queue"] for info in infos]))
                    episode_totals["timeout"] += float(
                        np.sum([info["Penalty_Timeout"] for info in infos])
                    )
                    episode_totals["uav_low_bat"] += float(
                        np.sum([info["Penalty_UAV_Bat"] for info in infos])
                    )
                    episode_totals["user_low_bat"] += float(
                        np.sum([info["Penalty_User_Bat"] for info in infos])
                    )
                    episode_totals["unassigned"] += float(
                        np.sum([info["Penalty_Unassigned"] for info in infos])
                    )

                    obs = next_obs
                    steps += 1
                    if np.all(dones):
                        break

                if steps == 0:
                    raise RuntimeError("Episode finished before producing any steps.")

                averaged_metrics = {key: episode_totals[key] / steps for key in current_metrics}
                for key, metric_value in averaged_metrics.items():
                    current_metrics[key].append(metric_value)

                detail_rows.append(
                    {
                        **common_cols,
                        "test_value": value,
                        "episode_index": episode + 1,
                        "steps": steps,
                        "reward": averaged_metrics["reward"],
                        "delay": averaged_metrics["delay"],
                        "energy": averaged_metrics["energy"],
                        "local_ratio": averaged_metrics["local_ratio"],
                        "offload_ratio": averaged_metrics["offload_ratio"],
                        "power": averaged_metrics["power"],
                        "rate": averaged_metrics["rate"],
                        "ee": averaged_metrics["ee"],
                        "queue": averaged_metrics["queue"],
                        "timeout": averaged_metrics["timeout"],
                        "uav_low_bat": averaged_metrics["uav_low_bat"],
                        "user_low_bat": averaged_metrics["user_low_bat"],
                        "unassigned": averaged_metrics["unassigned"],
                    }
                )

                print(
                    f"  > Ep {episode + 1} | Reward: {averaged_metrics['reward']:.4f} "
                    f"| Delay: {averaged_metrics['delay']:.4f}"
                )
        finally:
            env.close()

        summary_row = {
            **common_cols,
            "test_value": value,
        }
        for summary_name, metric_key in SUMMARY_METRIC_MAP.items():
            summary_row[summary_name.lower()] = float(np.mean(current_metrics[metric_key]))
        summary_rows.append(summary_row)

    summary_df = pd.DataFrame(summary_rows)
    detail_df = pd.DataFrame(detail_rows)

    if output_csv:
        output_path = Path(output_csv)
        if not output_path.is_absolute():
            output_path = (Path.cwd() / output_path).resolve()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        summary_df.to_csv(output_path, index=False)
        print(f"\nSaved summary CSV to: {output_path}")

    archive_info = None
    if archive_results_enabled:
        archive_info = archive_results(summary_df, detail_df, metadata, archive_root)
        print(f"Archived run     : {archive_info['run_dir']}")
        print(f"Summary index    : {archive_info['summary_index_path']}")
        print(f"Episode index    : {archive_info['episode_index_path']}")

    display_df = summary_df[
        [
            "test_value",
            "avg_reward",
            "avg_delay",
            "avg_energy",
            "avg_local_ratio",
            "avg_offloading_ratio",
            "avg_power",
            "avg_rate",
        ]
    ]

    print("\n" + "=" * 90)
    print(display_df.to_string(index=False, float_format="%.4f"))
    print("=" * 90)
    return summary_df


def parse_args():
    parser = argparse.ArgumentParser(description="Run parameter sweep with the current L-TSAC checkpoints.")
    parser.add_argument(
        "--model_path",
        type=str,
        default=DEFAULT_MODEL_PATH,
        help="Path to *_actor.pt or agent0_model.pt.",
    )
    parser.add_argument(
        "--num_episodes",
        type=int,
        default=DEFAULT_NUM_EPISODES,
        help="Episodes per tested value.",
    )
    parser.add_argument(
        "--target_var_name",
        type=str,
        default=DEFAULT_TARGET_VAR_NAME,
        help="Environment attribute to sweep.",
    )
    parser.add_argument(
        "--test_values",
        type=float,
        nargs="+",
        default=DEFAULT_TEST_VALUES,
        help="Values used in the sweep.",
    )
    parser.add_argument(
        "--n_users",
        type=int,
        default=DEFAULT_N_USERS,
        help="Number of users in the evaluation environment.",
    )
    parser.add_argument(
        "--episode_length",
        type=int,
        default=DEFAULT_EPISODE_LENGTH,
        help="Max steps per episode.",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Environment seed.")
    parser.add_argument("--n_heads", type=int, default=DEFAULT_N_HEADS, help="Transformer attention heads.")
    parser.add_argument(
        "--reward_mode",
        type=str,
        default=DEFAULT_REWARD_MODE,
        choices=[*REWARD_CONFIGS.keys()],
        help="Optional reward_mode override. It must match the loaded checkpoint dimension.",
    )
    parser.add_argument(
        "--preference",
        type=float,
        nargs="*",
        default=DEFAULT_PREFERENCE,
        help="Optional preference weights. Length must match the checkpoint reward dimension.",
    )
    parser.add_argument(
        "--stochastic",
        action="store_true",
        help="Use stochastic action sampling instead of deterministic tanh(mean).",
    )
    parser.add_argument(
        "--decentralized_execution",
        action="store_true",
        help="Use the decoder-side attention mask used by decentralized execution.",
    )
    parser.add_argument(
        "--bypass_attention",
        action="store_true",
        default=DEFAULT_BYPASS_ATTENTION,
        help="Bypass the Transformer attention block and keep only embedding + pooling.",
    )
    parser.add_argument(
        "--output_csv",
        type=str,
        default=DEFAULT_OUTPUT_CSV,
        help="Optional summary CSV export path.",
    )
    parser.add_argument(
        "--archive_root",
        type=str,
        default=DEFAULT_ARCHIVE_ROOT,
        help="Root directory used to archive experiment runs.",
    )
    parser.add_argument(
        "--no_archive",
        action="store_true",
        help="Disable automatic experiment archiving.",
    )
    parser.add_argument(
        "--experiment_group",
        type=str,
        default=DEFAULT_EXPERIMENT_GROUP,
        help="High-level group name, such as sensitivity or ablation.",
    )
    parser.add_argument(
        "--method_name",
        type=str,
        default=DEFAULT_METHOD_NAME,
        help="Method name shown in the summary index.",
    )
    parser.add_argument(
        "--variant_name",
        type=str,
        default=DEFAULT_VARIANT_NAME,
        help="Variant label shown in the summary index.",
    )
    parser.add_argument(
        "--notes",
        type=str,
        default=DEFAULT_NOTES,
        help="Optional note stored in the archived config and index.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_parameter_sweep(
        model_path=args.model_path,
        num_episodes=args.num_episodes,
        target_var_name=args.target_var_name,
        test_values=args.test_values,
        n_users=args.n_users,
        episode_length=args.episode_length,
        seed=args.seed,
        n_heads=args.n_heads,
        reward_mode_override=args.reward_mode,
        preference=args.preference,
        deterministic=not args.stochastic,
        decentralized_execution=args.decentralized_execution,
        bypass_attention=args.bypass_attention,
        output_csv=args.output_csv,
        archive_results_enabled=not args.no_archive,
        archive_root=args.archive_root,
        experiment_group=args.experiment_group,
        method_name=args.method_name,
        variant_name=args.variant_name,
        notes=args.notes,
    )
