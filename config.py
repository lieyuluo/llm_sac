import argparse

from tensorboard.compat.tensorflow_stub import string


def get_config():
    """
    L-TSAC Project Configuration
    Includes: Experiment, Environment, Algorithm (SAC), Transformer, and LLM settings.
    """
    parser = argparse.ArgumentParser(
        description="L-TSAC for UAV-MEC", formatter_class=argparse.RawDescriptionHelpFormatter
    )

    # =============================================================================================
    # 1. 基础实验设置 (General Experiment Settings)
    # =============================================================================================
    parser.add_argument("--algorithm_name", type=str, default="L-TSAC", help="算法名称")
    parser.add_argument("--experiment_name", type=str, default="uav_llm_run", help="实验标识名")
    parser.add_argument("--seed", type=int, default=12345, help="随机种子")
    parser.add_argument("--cuda", action="store_true", default=True, help="使用GPU训练")
    parser.add_argument("--cuda_deterministic", action="store_true", default=True, help="CUDA可复现性")
    parser.add_argument("--n_training_threads", type=int, default=1, help="CPU运算线程数")
    parser.add_argument("--n_rollout_threads", type=int, default=1, help="并行环境数量 (L-TSAC通常设为1)")
    parser.add_argument("--num_env_steps", type=int, default=150000, help="总训练步数 (Steps)")
    parser.add_argument("--reward_mode", type=str, default="survival", help="奖励函数模式 (选择: standard, reliable, survival, full)")

    # =============================================================================================
    # 2. 环境参数 (Environment Settings) - 适配 UCCF.py
    # =============================================================================================
    parser.add_argument("--env_name", type=str, default="SAC", help="环境名称")
    parser.add_argument("--n_aps", type=int, default=8, help="AP节点数量")
    parser.add_argument("--n_users", type=int, default=3, help="地面用户数量")
    parser.add_argument("--episode_length", type=int, default=100, help="每个Episode的最大步数")

    # =============================================================================================
    # 3. 网络参数 (Network Settings - MLP Head)
    # =============================================================================================
    parser.add_argument("--hidden_size", type=int, default=256, help="MLP隐藏层维度 (Transformer之后)")
    parser.add_argument("--layer_N", type=int, default=2, help="MLP隐藏层层数")
    parser.add_argument("--use_ReLU", action="store_true", default=True, help="是否使用ReLU激活函数")
    parser.add_argument("--use_popart", action="store_true", default=False, help="是否使用PopArt归一化")
    parser.add_argument("--use_valuenorm", action="store_true", default=False, help="是否使用ValueNorm")
    parser.add_argument("--use_feature_normalization", action="store_true", default=True, help="是否对输入特征归一化")

    # =============================================================================================
    # 4. 训练参数 (Training Parameters)
    # =============================================================================================
    parser.add_argument("--batch_size", type=int, default=512, help="Batch Size")
    parser.add_argument("--lr", type=float, default=3e-4, help="学习率")
    parser.add_argument("--gamma", type=float, default=0.99, help="折扣因子")
    parser.add_argument("--tau", type=float, default=0.005, help="软更新系数")
    parser.add_argument("--initial_alpha", type=float, default=0.3, help="SAC初始熵系数")
    parser.add_argument("--buffer_size", type=int, default=int(1e6), help="Replay Buffer 容量")
    parser.add_argument("--start_steps", type=int, default=5000, help="随机探索步数 (Warmup)")
    parser.add_argument("--train_interval", type=int, default=50, help="每隔多少步更新一次网络")
    parser.add_argument("--train_iter", type=int, default=10, help="一次网络更新几次")

    # =============================================================================================
    # 5. 评估与日志 (Evaluation & Logging)
    # =============================================================================================
    parser.add_argument("--use_eval", action="store_true", default=True, help="是否开启评估")
    parser.add_argument("--save_interval", type=int, default=100, help="保存模型间隔 (Episodes)")
    parser.add_argument("--log_interval", type=int, default=10, help="日志打印间隔 (Episodes)")

    # =============================================================================================
    # 6. Transformer 架构参数
    # =============================================================================================
    parser.add_argument("--use_transformer", action="store_true", default=True, help="是否使用Transformer编码器")
    parser.add_argument("--embed_dim", type=int, default=128, help="Transformer嵌入维度 (d_model)")
    parser.add_argument("--n_heads", type=int, default=4, help="多头注意力头数")
    parser.add_argument("--n_layers", type=int, default=2, help="Transformer Encoder层数")
    parser.add_argument("--transformer_dropout", type=float, default=0.1, help="Dropout概率")
    parser.add_argument("--decentralized_execution", action="store_true", default=False,
                        help="是否在推理阶段启用Attention Pruning (去中心化)")

    # =============================================================================================
    # 7. LLM 元控制器参数
    # =============================================================================================
    parser.add_argument("--use_llm", action="store_true", default=False, help="是否启用LLM调整偏好")
    parser.add_argument("--llm_model", type=str, default="Qwen/Qwen3-32B",
                        help="硅基流动API模型名称、deepseek-ai/DeepSeek-R1-Distill-Qwen-14B、THUDM/GLM-Z1-32B-0414")
    parser.add_argument("--api_key", type=str, default="sk-ackgllmgnvxvythyiqprlxzulfoctuqaxbhgsusquajboeyk",
                        help="硅基流动API密钥")
    parser.add_argument("--base_url", type=str, default="https://api.siliconflow.cn/v1",
                        help="硅基流动API基础URL")
    parser.add_argument("--llm_update_freq", type=int, default=500,
                        help="每隔多少个Episode触发一次LLM思考 (Outer Loop)")
    # =============================================================================================


    return parser