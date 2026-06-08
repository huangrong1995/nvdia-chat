# NVIDIA API Chat Tool

命令行工具，用于查询 NVIDIA API 支持的模型、测试性能、进行对话交互。

## 目录结构

```
nvidia_chat/
├── nvidia_chat.py   # 主程序
├── config.py        # 配置文件（API Key、端点等）
├── api.py           # API 调用封装
├── models.py        # 模型列表管理
└── requirements.txt # 依赖（无需额外安装）
```

## 功能特性

1. **列出模型列表** - 获取所有支持的模型，按厂商分组显示
2. **性能测试** - 测试模型响应速度（TTFB、生成速度、总耗时）
3. **对话交互** - 多轮对话，支持流式输出
4. **批量测试** - 一键测试所有模型的性能

## 安装依赖

```bash
pip install -r requirements.txt
# 或无需安装，直接运行
```

## 使用方法

### 1. 列出模型列表

```bash
# 默认显示所有模型详情（按厂商分组）
python3 nvidia_chat.py list

# 只显示厂商摘要统计
python3 nvidia_chat.py list --summary

# 按厂商过滤
python3 nvidia_chat.py list --vendor qwen
python3 nvidia_chat.py list --vendor mistralai
```

### 2. 测试模型性能

```bash
# 测试指定模型（默认配置：50 tokens）
python3 nvidia_chat.py test qwen/qwen3-next-80b-a3b-instruct

# 完整测试：问答 + 代码生成
python3 nvidia_chat.py test qwen/qwen3-next-80b-a3b-instruct --full
```

### 3. 批量性能测试

```bash
# 测试所有模型
python3 nvidia_chat.py bench

# 限制测试数量
python3 nvidia_chat.py bench --limit 10
```

### 4. 对话交互

```bash
# 使用默认模型（qwen/qwen3-next-80b-a3b-thinking）
python3 nvidia_chat.py chat

# 指定模型
python3 nvidia_chat.py chat --model mistralai/mixtral-8x7b-instruct-v0.1

# 启用流式输出（实时显示生成进度）
python3 nvidia_chat.py chat --stream

# 自定义系统提示
python3 nvidia_chat.py chat --system "You are a helpful pirate assistant"

# 自定义参数
python3 nvidia_chat.py chat --max-tokens 2048 --temperature 0.8

# 组合使用
python3 nvidia_chat.py chat --model meta/llama-3.1-8b-instruct --stream --max-tokens 500
```

**对话模式快捷命令：**
- `exit` / `quit` / `q` - 退出对话
- `clear` - 清空对话历史

### 5. 指定 API Key

```bash
# 通过命令行指定（优先级高于 config.py）
python3 nvidia_chat.py list --api-key your-api-key-here
python3 nvidia_chat.py chat --api-key your-api-key-here
```

## 配置

在 `config.py` 中修改默认配置：

```python
API_KEY = "your-api-key"
API_ENDPOINT = "https://integrate.api.nvidia.com/v1/chat/completions"
MODELS_ENDPOINT = "https://integrate.api.nvidia.com/v1/models"
```

## 对话界面预览

```
──────────────────────────────────────────────────────────────────────────────

❯ USER
  你好，请用一句话介绍自己

──────────────────────────────────────────────────────────────────────────────

🤖 AI
  我是通义千问，由通义实验室研发的大型语言模型...

  ✨ 50 tokens · 1.2s · TTFT: 0.30s · 41.7 tok/s
──────────────────────────────────────────────────────────────────────────────
```

## 推荐模型

| 模型 | 速度 | 适用场景 |
|------|------|----------|
| `qwen/qwen3-next-80b-a3b-thinking` | ~50 tok/s | 通用对话、代码、推理 |
| `nvidia/ising-calibration-1-35b-a3b` | ~49 tok/s | 快速响应 |
| `mistralai/mixtral-8x22b-instruct-v0.1` | ~44 tok/s | 复杂推理 |
| `mistralai/ministral-14b-instruct-2512` | ~35 tok/s | 平衡型 |
| `meta/llama-4-maverick-17b-128e-instruct` | ~17 tok/s | 快速响应 |
| `meta/llama-3.1-8b-instruct` | ~13 tok/s | 简单任务 |

## 完整命令参考

| 命令 | 说明 |
|------|------|
| `list` | 列出所有可用模型 |
| `list --summary` | 只显示厂商统计 |
| `list --vendor <name>` | 按厂商过滤 |
| `test <model>` | 测试模型性能 |
| `test <model> --full` | 完整测试（问答+代码） |
| `bench` | 批量测试所有模型 |
| `bench --limit N` | 限制测试数量 |
| `chat` | 开始对话（默认模型） |
| `chat --model <id>` | 指定模型 |
| `chat --stream` | 流式输出 |
| `chat --system <prompt>` | 设置系统提示 |
| `chat --max-tokens N` | 最大生成 token 数 |
| `chat --temperature <0-2>` | 温度参数 |
