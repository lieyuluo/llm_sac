import sys

from openai import OpenAI
import json
import re
import numpy as np


class LocalLLMController:
    def __init__(self, api_key, base_url="https://api.siliconflow.cn/v1", model="Qwen/Qwen2.5-7B-Instruct"):
        """
        初始化硅基流动 API LLM 元控制器 (Meta-Controller)
        
        Args:
            api_key: 硅基流动 API 密钥
            base_url: API 基础 URL
            model: 模型名称
        """
        print(f"[LLM] Initializing SiliconFlow API client with model: {model}...")
        self.client = OpenAI(
            api_key=api_key,
            base_url=base_url
        )
        self.model = model

        # [领域知识库] 物理含义映射
        self.context_map = {
            "Energy_Efficiency": "maximize bits per joule (EE)",
            "Energy_Consumption": "minimize total energy usage (UAV + User)",
            "Delay": "minimize transmission + computation latency",
            "Timeout_Penalty": "avoid exceeding maximum task duration (Critical Constraint)",
            "UAV_Battery_Penalty": "prevent UAV battery depletion (Safety Constraint)",
            "User_Battery_Penalty": "prevent User device battery depletion",
            "Unassigned_Penalty": "minimize dropped/unserved tasks (Reliability)"
        }

    def get_preference(self, task_desc, env_stats, metric_names, feedback=None):
        """
        生成奖励权重 (Weights) 和 熵系数 (Alpha)。
        """
        expected_dim = len(metric_names)

        full_prompt = self._construct_composite_prompt(task_desc, env_stats, metric_names, feedback)

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {
                        "role": "system",
                        "content": "You are a strict data-generation Meta-Controller. You must output ONLY valid JSON format data without any conversational text, introductory remarks, or reasoning processes."
                    },
                    {"role": "user", "content": full_prompt}
                ],
                temperature=0,  # 降低温度以减少生成随机性，提升格式稳定性
                top_p=0.9,
                max_tokens=2048  # 扩大上下文窗口以防止 JSON 结构被截断
            )
            response_text = response.choices[0].message.content
        except Exception as e:
            print(f"[LLM] API call failed: {e}")
            sys.exit(1)

        weights, alpha = self._parse_output(response_text, expected_dim)

        return weights, alpha

    def _construct_composite_prompt(self, task, stats, metric_names, feedback):
        """
        构建包含 '权重控制' 和 '熵控制(Alpha)' 的三段式 Prompt。
        """
        parts = []

        initial_prompt = f"""
### Role
You are a Meta-Controller for a SAC-based UAV Mobile Edge Computing system.
Your goal is to optimize the agent's performance by dynamically tuning two sets of parameters:
1. Reward Weights: Determine the importance of each objective.
2. Entropy Coefficient (Alpha): Controls the agent's exploration randomness.

### System Rules
- Input Data: Normalized Reward Statistics, ranging from -1.0 (Failure) to 0.0 (Optimal).
- Alpha Strategy:
  - High Alpha (e.g., 0.3 - 0.6): Use when performance is POOR or DECLINING. Forces exploration.
  - Low Alpha (e.g., 0.01 - 0.1): Use when performance is GOOD or IMPROVING. Forces exploitation.
  - Range: [0.001, 1.0].
"""
        parts.append(initial_prompt)

        if feedback is not None:
            status = "IMPROVED" if feedback['improved'] else "DECLINED"
            last_w = feedback.get('last_weights', [])
            last_a = feedback.get('last_alpha', 0.2)
            delta = feedback.get('score', 0.0)

            if feedback['improved']:
                advice = "The strategy is working. Decrease Alpha slightly to stabilize and fine-tune weights."
            else:
                advice = "The strategy FAILED. Increase Alpha to force Exploration and adjust weights for failing metrics."

            feedback_prompt = f"""
### Feedback Loop (Previous Step Evaluation)
- Previous State: Weights={last_w}, Alpha={last_a:.4f}
- Result: Performance Change = {delta:.4f} ({status})
- Instruction: {advice}
"""
            parts.append(feedback_prompt)
        else:
            parts.append("\n### Feedback Loop\n- Status: Initialization. Suggest moderate Alpha (e.g., 0.2).")

        if isinstance(stats, dict):
            stats_desc = "\n".join([f"   - {k}: {v:.4f}" for k, v in stats.items()])
        else:
            stats_desc = str(stats)

        active_context = [f"{name} ({self.context_map.get(name, 'optimize')})" for name in metric_names]
        context_str = "; ".join(active_context)
        num_metrics = len(metric_names)

        parameter_prompt = f"""
### Current System State
1. Mission Objective: "{task}"
2. Active Metrics: {context_str}
3. Current Performance (Normalized Rewards):
{stats_desc}

### Task
Provide the optimization parameters. 

CRITICAL INSTRUCTION: You must respond ONLY with a raw JSON object. Do not wrap the JSON in markdown blocks (e.g., ```json). Do not output any thinking processes, greetings, or explanations.

Expected Output Format:
{{
  "weights": [0.4, 0.2, 0.4],
  "alpha": 0.15
}}

Your JSON Output:
"""
        parts.append(parameter_prompt)

        return "\n".join(parts)

    def _parse_output(self, response_text, expected_dim):
        """
        [超级鲁棒版] 解析函数
        策略：
        1. 尝试标准 JSON 解析（优先）。
        2. 如果失败，使用正则表达式独立提取 "weights" 和 "alpha"。
        3. 只要能找到数字，就不退回默认值。
        """
        # 默认值 (Fallback)
        default_weights = [1.0 / expected_dim] * expected_dim
        default_alpha = 0.2

        weights = None
        alpha = None

        # 1. 清理一些可能干扰的 markdown 标记
        clean_text = response_text.replace("```json", "").replace("```", "").strip()

        # --- 尝试 1: 标准 JSON 解析 ---
        # 即使这里失败了，我们也不要在 except 里打印错误，而是静默转入尝试 2
        try:
            # 试图寻找最外层的 {}
            # 注意：如果 LLM 输出多个 {}，这里可能会截取到错误范围导致 loads 失败
            # 但没关系，正则会拯救我们
            start_idx = clean_text.find('{')
            end_idx = clean_text.rfind('}')
            if start_idx != -1 and end_idx != -1:
                json_str = clean_text[start_idx: end_idx + 1]
                data = json.loads(json_str)

                # 如果成功解析，直接获取
                if "weights" in data: weights = data["weights"]
                if "alpha" in data: alpha = data["alpha"]
        except json.JSONDecodeError:
            pass  # 仅仅是 JSON 结构坏了，内容可能还在，继续往下走！

        # --- 尝试 2: 正则暴力提取 (关键修复) ---
        # 如果 JSON 失败了（比如因为重复输出），这里会通过正则只抓取第一个匹配项

        if weights is None:
            # 匹配模式： "weights" : [ ... ] (允许中间有换行和空格)
            # ([-\d\.\,\s]+) 捕获方括号里的所有数字、逗号、换行
            w_match = re.search(r'"weights"\s*:\s*\[([-\d\.\,\s]+)\]', clean_text)
            if w_match:
                try:
                    w_content = w_match.group(1)
                    # 逗号分割，去除空白，转浮点
                    weights = [float(x.strip()) for x in w_content.split(',') if x.strip()]
                except:
                    pass

        if alpha is None:
            # 匹配模式： "alpha" : 0.xxxx
            a_match = re.search(r'"alpha"\s*:\s*([-\d\.]+)', clean_text)
            if a_match:
                try:
                    alpha = float(a_match.group(1))
                except:
                    pass
 
        # --- 数据校验与修正 (与之前相同) ---

        # 1. Weights 处理
        if weights is None:
            print(f"[LLM Parser] FAILED to extract weights. Text snippet: {clean_text[:50]}...")
            weights = default_weights
        else:
            # 确保维度正确
            if len(weights) != expected_dim:
                # 尝试修复维度
                if len(weights) > expected_dim:
                    weights = weights[:expected_dim]
                else:
                    weights += [0.01] * (expected_dim - len(weights))

            # 归一化
            w_sum = sum(weights)
            if w_sum > 1e-6:
                weights = [w / w_sum for w in weights]
            else:
                weights = default_weights

        # 2. Alpha 处理
        if alpha is None:
            print(f"[LLM Parser] FAILED to extract alpha. Using default.")
            alpha = default_alpha
        else:
            alpha = np.clip(float(alpha), 0.001, 1.0)

        return weights, alpha


# --- 单元测试 ---
# --- 将此代码块追加到 llm.py 末尾 ---

if __name__ == "__main__":
    print("==========================================")
    print("      LLM Parser Robustness Test")
    print("==========================================\n")


    # 1. 实例化一个 Mock 控制器 (绕过模型加载，只测试解析逻辑)
    # 我们通过继承并重写 __init__ 来避免加载庞大的 LLM 模型
    class MockLLMController(LocalLLMController):
        def __init__(self):
            # 不加载任何模型，仅用于测试 helper 函数
            pass


    parser = MockLLMController()
    expected_dim = 6  # 假设有 6 个活跃指标

    # 2. 定义各种测试用例 (模拟 LLM 的真实输出)
    test_cases = [
        {
            "name": "Case 1: Standard Perfect JSON",
            "input": """
            Here is the optimization plan:
            ```json
            {
                "weights": [0.2, 0.2, 0.2, 0.1, 0.1, 0.2],
                "alpha": 0.15
            }
            ```
            Hope this helps!
            """
        },
        {
            "name": "Case 2: Broken/Truncated JSON (模拟截断)",
            "input": """
            {
                "weights": [0.5, 0.1, 0.1, 0.1, 0.1, 0.1],
                "alpha": 0.05
            """  # 注意：缺少闭合的 }
        },
        {
            "name": "Case 3: No JSON Format, Text Only (Regex Test)",
            "input": """
            Based on the analysis, I suggest setting "weights": [0.3, 0.3, 0.1, 0.1, 0.1, 0.1] to focus on energy.
            Also, we should increase exploration, so "alpha": 0.45 is recommended.
            """
        },
        {
            "name": "Case 4: Dimension Mismatch (Auto-Correction)",
            "input": """
            ```json
            {
                "weights": [0.8, 0.2], 
                "alpha": 0.2
            }
            ```
            """  # 只给了 2 个权重，但期望 6 个
        },
        {
            "name": "Case 5: Garbage Input (Fallback Test)",
            "input": """
            I am not sure what to do. The system is complex.
            """
        }
    ]

    # 3. 运行测试循环
    for case in test_cases:
        print(f"--- Testing {case['name']} ---")
        # print(f"Raw Input Snippet: {case['input'][:50].strip()}...")

        w, a = parser._parse_output(case['input'], expected_dim)

        print(f"-> Extracted Alpha  : {a}")
        print(f"-> Extracted Weights: {w}")
        print(f"-> Sum of Weights   : {sum(w):.4f}")

        # 简单的验证逻辑
        if a is not None and len(w) == expected_dim:
            print("[PASS] Parse Successful")
        else:
            print("[FAIL] Parse Failed")
        print("\n")

    # 4. 测试硅基流动 API 调用（需要提供有效的 API Key）
    print("==========================================")
    print("      SiliconFlow API Test")
    print("==========================================\n")
    
    api_key = "your_api_key_here"  # 替换为你的硅基流动 API Key
    if api_key != "your_api_key_here":
        try:
            llm = LocalLLMController(
                api_key=api_key,
                base_url="https://api.siliconflow.cn/v1",
                model="Qwen/Qwen2.5-7B-Instruct"
            )
            
            task = "Emergency video transmission, delay is critical."
            stats = {"delay": 150.0, "energy": 20.0}
            metric_names = ["Delay", "Energy"]
            
            w, a = llm.get_preference(task, stats, metric_names)
            print(f"API Test Results:")
            print(f"-> Weights: {w}")
            print(f"-> Alpha: {a}")
            print("[PASS] API call successful")
        except Exception as e:
            print(f"[FAIL] API call failed: {e}")
    else:
        print("[SKIP] API test skipped (no API key provided)")
        print("To test the API, replace 'your_api_key_here' with your actual SiliconFlow API key.")