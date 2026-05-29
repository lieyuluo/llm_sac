REWARD_CONFIGS = {
    "standard": {
        "indices": [2, 1], # [Delay, Energy]
        "desc": "Standard optimization: Delay and Energy."
    },
    "reliable": {
        "indices": [2, 1, 3, 6], # [Delay, Energy, Timeout, Unassigned]
        "desc": "Reliability focused: Delay, Energy, plus penalties for failure."
    },
    "survival": {
        "indices": [1, 4, 5], # [Energy, UAV_Bat, User_Bat]
        "desc": "Survival mode: Focus on Energy and Battery levels."
    },
    "full": {
        "indices": [0, 1, 2, 3, 4, 5, 6], # All
        "desc": "Comprehensive optimization with all metrics."
    }
}