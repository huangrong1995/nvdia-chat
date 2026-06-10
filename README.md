# NVIDIA API Chat Tool

命令行工具，用于查询 NVIDIA API 支持的模型、测试性能、进行对话交互、横向对比模型输出。

## 目录结构

```
nvidia_chat/
├── nvidia_chat.py     # 主程序 + CLI 调度
├── api.py             # API 调用封装(超时/重试/缓存)
├── cli_io.py          # 颜色/标题/分隔等渲染工具
├── models.py          # 模型列表管理 + 排除模式
├── bench_history.py   # bench 结果持久化
├── config.py          # 配置文件
├── data/
│   └── exclude_patterns.json   # 排除的非对话模型
├── tests/             # pytest 套件 (74 用例)
├── .github/workflows/ # CI
└── requirements.txt   # 依赖(运行时无需)
```

## 功能特性

1. **列出模型** — 按厂商分组,支持过滤
2. **单模型测试** — 速度 / TTFB / 延迟
3. **批量性能测试** — 默认 4 路并发,带进度条 + ETA
4. **横向对比** — 同一 prompt 跑 N 个模型
5. **多轮对话** — 流式输出,多行输入,历史存档/恢复
6. **结果持久化** — bench 自动存档,JSON / CSV 导出
7. **离线查看** — `bench --history` 不发请求直接看上次结果

## 安装

```bash
# 运行时无依赖
python3 nvidia_chat.py --help

# 开发 / 跑测试需要 pytest
pip install pytest
python3 -m pytest tests/ -v
```

## 使用方法

### 1. 列出模型 (`list`)

```bash
python3 nvidia_chat.py list                 # 详细列表(按厂商分组)
python3 nvidia_chat.py list --summary       # 只看厂商统计
python3 nvidia_chat.py list --vendor qwen   # 按厂商过滤
```

### 2. 测试单模型 (`test`)

```bash
python3 nvidia_chat.py test qwen/qwen3-next-80b-a3b-instruct
python3 nvidia_chat.py test qwen/qwen3-next-80b-a3b-instruct --full  # 问答+代码
```

### 3. 批量性能测试 (`bench`)

```bash
python3 nvidia_chat.py bench                          # 全部模型,默认 4 路并发
python3 nvidia_chat.py bench --limit 10               # 限制数量
python3 nvidia_chat.py bench --parallel 1             # 串行(方便调试)
python3 nvidia_chat.py bench --parallel 8             # 8 路并发
python3 nvidia_chat.py bench --vendor qwen            # 按厂商过滤
python3 nvidia_chat.py bench --random 5               # 随机抽 5 个
python3 nvidia_chat.py bench --export results.json    # 导出 JSON
python3 nvidia_chat.py bench --export results.csv     # 导出 CSV
python3 nvidia_chat.py bench --history                # 看上次跑的结果(不发请求)
```

实时输出:
```
[1/32] 测试 qwen/qwen3-next-80b... ✓ 50.0 tok/s | ... | ETA 120s
[2/32] 测试 google/gemma-3n-e2b-it... ✓ 3.9 tok/s | ... | ETA 119s
[3/32] 测试 google/gemma-4-31b-it... ✗ request timed out after 110s | ETA 230s
...
```

### 4. 横向对比 (`compare`)

同一 prompt 跑多个模型,看输出差异。

```bash
python3 nvidia_chat.py compare "What is 2+2?" \
    --models qwen/qwen3-next-80b-a3b-thinking,mistralai/mixtral-8x7b-instruct-v0.1

# 不指定 --models 时,自动取前 3 个对话模型
python3 nvidia_chat.py compare "Explain quantum entanglement in one sentence"
```

### 5. 对话交互 (`chat`)

```bash
python3 nvidia_chat.py chat                                   # 默认模型
python3 nvidia_chat.py chat --model meta/llama-3.1-8b-instruct
python3 nvidia_chat.py chat --stream                          # 流式输出
python3 nvidia_chat.py chat --system "You are a pirate"       # 系统提示
python3 nvidia_chat.py chat --max-tokens 2048 --temperature 0.8

# 多行输入(粘贴代码/长 prompt):首行输入 """ 进入多行模式,
# 直到下一行独立的 """ 才发送。
python3 nvidia_chat.py chat --model qwen/qwen3-coder
> """
... def hello():
...     print("world")
... """
... 

# 对话历史存档/恢复
python3 nvidia_chat.py chat --save session.json               # 退出时保存
python3 nvidia_chat.py chat --resume session.json             # 启动时加载
python3 nvidia_chat.py chat --save s.json --resume s.json     # 保存并继续上次
```

### 5.1 工具调用 (`--tools`)

让 LLM 读写当前目录下的文件(沙箱锁定为启动时的 cwd)。

```bash
python3 nvidia_chat.py chat --tools
```

LLM 可调用的 6 个工具:

| 工具 | 用途 | 需要确认 |
|---|---|---|
| `read_file(path)` | 读完整文件(>200 行截断) | 否 |
| `list_dir(path=".")` | 列目录内容 | 否 |
| `search_files(pattern, path=".")` | glob 匹配文件 | 否 |
| `grep_files(pattern, path=".", glob=None)` | 正则搜索(每文件 20 / 全局 100 上限) | 否 |
| `write_file(path, content)` | 创建/覆盖文件 | **是**(默认 y) |
| `edit_file(path, old_text, new_text)` | find-and-replace | **是**(默认 y) |

**安全边界**:
- 沙箱 = 启动时 cwd 锁定的目录,`../` 逃逸被拒绝
- 写操作前打印 diff(edit_file)或内容预览(write_file),等待 `y/n` 确认(默认 y)
- 每轮最多 5 次工具调用,达到后自动注入总结请求

**注意**: `--tools` 模式强制非流式响应(避免与 function-calling 的 SSE delta 解析冲突)。

**对话内快捷命令:**

| 命令 | 作用 |
|---|---|
| `/q` / `/quit` / `/exit` | 退出(若指定了 `--save` 则自动存盘) |
| `/clear` | 清空对话历史 |
| `/model <id>` | 切换模型 |
| `/stream` | 切换流式 / 非流式 |
| `/thinking on/off` | 开启 / 关闭思考(仅 qwen3) |
| `/help` | 显示帮助 |
| `"""` | 进入多行输入 |

### 6. 启动 OpenAI 兼容代理 (`serve`)

启动一个本地 HTTP 代理,把 OpenAI 格式的请求转发到 NVIDIA API。任何支持 "OpenAI API" 的工具(Aider / Cline / Cursor / Continue / Open WebUI 等)都能用它。

```bash
python nvidia_chat.py serve                    # 前台,127.0.0.1:8000,无需鉴权
python nvidia_chat.py serve --port 9000        # 自定义端口
python nvidia_chat.py serve --background       # 后台 daemon(POSIX only)
python nvidia_chat.py serve --host 0.0.0.0 --api-key SECRET  # 外部访问(强制 Bearer)
python nvidia_chat.py serve stop               # 停掉 daemon
python nvidia_chat.py serve status             # 查 daemon 状态
```

**端点**:
- `GET /` — 状态页(HTML)
- `GET /health` — `{"status": "ok", "uptime": ...}`
- `GET /v1/models` — 列出模型(透传 NVIDIA)
- `POST /v1/chat/completions` — 对话完成(支持 `stream: true` SSE)

**安全边界**:
- 默认绑定 127.0.0.1,只接受本地连接
- 绑定非本地地址时**必须**传 `--api-key`,客户端用 `Authorization: Bearer <key>` 访问
- 不传 `--api-key` 但绑了 `0.0.0.0`: 所有外部连接 401(防止误配)
- 请求 body 10MB 上限

**配置 Aider / Cline 等工具**:
```bash
export OPENAI_BASE_URL=http://127.0.0.1:8000/v1
export OPENAI_API_KEY=<任意非空字符串>     # 代理不验证内容,只是 Bearer
# 然后在工具里用 NVIDIA 模型名,比如 qwen/qwen3-next-80b-a3b-instruct
```

**日志和 PID**:
- PID 文件:`~/.nvidia_chat/serve.pid`
- Log 文件:`~/.nvidia_chat/serve.log`(daemon 模式)
- 高级用户可通过环境变量覆盖:`NVIDIA_CHAT_PID_FILE` / `NVIDIA_CHAT_LOG_FILE` / `NVIDIA_CHAT_SERVE_PORT`

### 7. API Key 配置(优先级从高到低)

```bash
# 1. 命令行参数(每次调用传入)
python3 nvidia_chat.py list --api-key nvapi-xxx

# 2. 环境变量(推荐)
export NVIDIA_API_KEY=nvapi-xxx
python3 nvidia_chat.py list

# 3. config.py 中的 DEFAULT_API_KEY(开发回退,不建议)
```

`get_api_key()` 三级加载 + 友好错误:任何一级找不到 key 时,4 个子命令都会打印彩色提示并退出,不会因 RuntimeError 崩溃。

## 数据持久化

工具在 `~/.nvidia_chat/` 下维护两份本地数据:

| 文件 | 内容 | 用途 |
|---|---|---|
| `bench_history.json` | 最近 30 次 bench 结果 | `bench --history` 离线查看 |
| `models_cache.json` | 上次拉取的模型列表(5min TTL) | 减少重复请求 |
| `exclude_patterns.json`(可选) | 用户自定义排除模式 | 完全覆盖 `data/exclude_patterns.json` 默认 |

可通过 `$NVIDIA_CHAT_EXCLUDE_FILE` 指向任意路径。

## 推荐模型

| 模型 | 速度 | 适用场景 |
|------|------|----------|
| `qwen/qwen3-next-80b-a3b-thinking` | ~50 tok/s | 通用对话、代码、推理 |
| `nvidia/ising-calibration-1-35b-a3b` | ~49 tok/s | 快速响应 |
| `mistralai/mixtral-8x22b-instruct-v0.1` | ~44 tok/s | 复杂推理 |
| `mistralai/ministral-14b-instruct-2512` | ~35 tok/s | 平衡型 |
| `meta/llama-4-maverick-17b-128e-instruct` | ~17 tok/s | 快速响应 |
| `meta/llama-3.1-8b-instruct` | ~13 tok/s | 简单任务 |

> 速度数据基于测试环境,你的实际速度取决于网络和 region。建议先跑 `bench` 看真实数据。

## 完整命令参考

| 子命令 | 说明 |
|---|---|
| `list` | 列出所有可用模型 |
| `list --summary` | 只显示厂商统计 |
| `list --vendor <name>` | 按厂商过滤 |
| `test <model>` | 测试模型性能 |
| `test <model> --full` | 完整测试(问答 + 代码) |
| `bench` | 批量测试所有模型,默认 4 路并发 |
| `bench --limit N` | 限制测试数量 |
| `bench --parallel N` | 并发数(默认 4) |
| `bench --vendor NAME` | 按厂商过滤 |
| `bench --random N` | 随机抽样 N 个 |
| `bench --export PATH` | 导出结果(`.json` / `.csv` 按后缀) |
| `bench --history` | 离线查看上次结果 |
| `compare "prompt" --models m1,m2` | 横向对比 |
| `chat` | 开始对话(默认模型) |
| `chat --model <id>` | 指定模型 |
| `chat --stream` | 流式输出 |
| `chat --system <prompt>` | 设置系统提示 |
| `chat --max-tokens N` | 最大生成 token 数 |
| `chat --temperature <0-2>` | 温度参数 |
| `chat --no-thinking` | 禁用思考过程(qwen3) |
| `chat --save FILE` | 退出时保存对话历史 |
| `chat --resume FILE` | 从文件加载对话历史 |
| `chat --tools` | 启用工具调用(LLM 可读写当前目录下的文件) |
| `serve` | 启动 OpenAI 兼容 HTTP 代理 |
| `serve stop` | 停掉后台 daemon |
| `serve status` | 查 daemon 状态 |

## 开发

```bash
# 跑测试
python3 -m pytest tests/ -v

# 跑单个文件
python3 -m pytest tests/test_api.py -v

# 加新功能:每个子命令拆为 _add_X_args + cmd_X,
#           在 SUBCOMMANDS 注册表里挂载即可。
```

CI: GitHub Actions 跑 Python 3.10 / 3.11 / 3.12 矩阵(`.github/workflows/test.yml`)。

## 可靠性设计

- **超时**:每个 curl 请求 `--max-time 110`(略小于 Python 120s);流式有总截止时间。
- **重试**:网络瞬断(curl 退出码 7/28/35/52/56/92)和 HTTP 429/5xx 自动重试 2 次,指数退避 0.5s/1.0s。
- **错误处理**:`extract_content` 安全提取 assistant 文本,适配 content=None 的推理/工具调用模型。
- **数据完整性**:`bench_history` 原子写(tmp + rename),`get_models` 缓存损坏时自动重拉。
- **测试隔离**:所有测试用 monkey-patch 阻断真实网络,`HOME` 指向 tmp 目录,无副作用。

## 已知限制

- 单进程内 `get_models` 缓存共享;跨进程用磁盘缓存(5min TTL)。
- bench 的 `compare` 默认取前 3 个模型,需要完整列表时显式 `--models`。
- thinking 过滤是启发式的(检测 `嗯/啊/Hmm` 等严格标记),新模型可走原生 `reasoning_content` 字段。

## 路线图

- [x] `serve` — OpenAI 兼容代理(让其他工具用 NVIDIA 模型)
- [x] `chat --tools` — 工具调用(function calling)
- [ ] 多语言 README(EN/JA)
