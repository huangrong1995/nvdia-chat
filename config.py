"""
NVIDIA API Chat Tool - 配置文件
"""

import os

# API 配置
# 加载优先级(在 get_api_key() 中实现):
#   1. --api-key 命令行参数(由调用方传入)
#   2. NVIDIA_API_KEY 环境变量
#   3. config.py 中的 DEFAULT_API_KEY 常量(仅作开发回退)
#
# 注意:在生产环境请通过 env 注入,不要把真实 key 写进 DEFAULT_API_KEY。
DEFAULT_API_KEY = ""
API_KEY = os.environ.get("NVIDIA_API_KEY", DEFAULT_API_KEY)
API_ENDPOINT = "https://integrate.api.nvidia.com/v1/chat/completions"
MODELS_ENDPOINT = "https://integrate.api.nvidia.com/v1/models"


def get_api_key(cli_override: str | None = None) -> str:
    """解析最终使用的 API key。

    优先级:CLI 参数 > 环境变量 NVIDIA_API_KEY > DEFAULT_API_KEY。
    若三者皆空,抛 RuntimeError 提示用户如何配置。
    """
    if cli_override:
        return cli_override
    env_key = os.environ.get("NVIDIA_API_KEY", "").strip()
    if env_key:
        return env_key
    if DEFAULT_API_KEY:
        return DEFAULT_API_KEY
    raise RuntimeError(
        "未找到 API key。请通过以下任一方式提供:\n"
        "  1. --api-key <key>(每次调用传入)\n"
        "  2. export NVIDIA_API_KEY=<key>(推荐,不会被 git 捕获)\n"
        "  3. 在 config.py 中设置 DEFAULT_API_KEY(不推荐)"
    )

# curl 配置
# --max-time 略小于 Python 端 subprocess.run 的默认 120s,
# 让 curl 自己先放弃,避免 Python 杀掉子进程时丢上下文。
CURL_OPTIONS = [
    "--noproxy", "*",
    "--tlsv1.2",
    "--tls-max", "1.2",
    "--ciphers", "ECDHE-RSA-AES256-GCM-SHA384:ECDHE-RSA-AES128-GCM-SHA256",
    "--connect-timeout", "10",
    "--max-time", "110",
]

# 测试配置
TEST_PROMPT = "What is 2+2?"
TEST_MAX_TOKENS = 50
TEST_TEMPERATURE = 0.7

# 性能测试配置
BENCHMARK_PROMPTS = [
    {
        "name": "简单问答",
        "prompt": "What is the capital of France?",
        "max_tokens": 50,
    },
    {
        "name": "代码生成",
        "prompt": "Write a Python function to reverse a linked list with comments.",
        "max_tokens": 300,
    },
    {
        "name": "数学推理",
        "prompt": "Solve this step by step: If a train leaves at 2pm traveling 60mph and another leaves at 3pm traveling 80mph, when will the second train catch up?",
        "max_tokens": 200,
    },
]

# 颜色配置
COLORS = {
    "header": "\033[95m",
    "blue": "\033[94m",
    "cyan": "\033[96m",
    "green": "\033[92m",
    "yellow": "\033[93m",
    "red": "\033[91m",
    "bold": "\033[1m",
    "end": "\033[0m",
}
