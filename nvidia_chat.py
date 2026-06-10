#!/usr/bin/env python3
"""
NVIDIA API Chat Tool
===================
命令行工具，用于查询 NVIDIA API 支持的模型、测试性能、进行对话交互

用法:
    python nvidia_chat.py list                  # 列出所有可用模型
    python nvidia_chat.py test [模型名]          # 测试模型性能
    python nvidia_chat.py bench                  # 批量性能测试
    python nvidia_chat.py chat [模型名]          # 开始对话
    python nvidia_chat.py chat --model <模型名>   # 指定模型对话

示例:
    python nvidia_chat.py list --vendor qwen     # 列出 qwen 厂商的模型
    python nvidia_chat.py test qwen/qwen3-next-80b-a3b-instruct
    python nvidia_chat.py chat --model mistralai/mixtral-8x7b-instruct-v0.1
"""

import sys
import argparse
import time
import json
import signal
from typing import Any, Dict, List, Optional, Sequence

from config import (
    API_ENDPOINT, COLORS, TEST_PROMPT,
    TEST_MAX_TOKENS, TEST_TEMPERATURE, BENCHMARK_PROMPTS,
    get_api_key,
)
from api import NVIDIAAPI, extract_content
from models import (
    ModelInfo, get_vendor, should_exclude,
    filter_chat_models, group_by_vendor, format_speed
)
from cli_io import color, print_banner, print_section, print_subsection
import bench_history


def make_api(args: argparse.Namespace) -> Optional[NVIDIAAPI]:
    """构造 NVIDIAAPI 客户端。API key 解析失败时打印彩色错误并返回 None。"""
    try:
        return NVIDIAAPI(api_key=get_api_key(args.api_key))
    except RuntimeError as e:
        print(f"\n{color(str(e), 'red')}\n")
        return None


def _export_results(results: List[Dict[str, Any]], path: str) -> None:
    """把成功结果导出到 JSON 或 CSV,后缀决定格式。"""
    import csv
    rows = [
        {
            "model": r["model"],
            "speed_tps": r.get("speed", 0.0),
            "elapsed_s": r.get("elapsed", 0.0),
            "tokens": r.get("tokens", 0),
            "time_ttfb_s": r.get("time_ttfb", 0.0),
            "http_code": r.get("http_code", 200),
        }
        for r in results
    ]
    if path.lower().endswith(".csv"):
        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
    else:
        # 默认 JSON
        with open(path, "w", encoding="utf-8") as f:
            json.dump(rows, f, ensure_ascii=False, indent=2)


def cmd_list(args: argparse.Namespace) -> None:
    """列出模型列表"""
    api = make_api(args)
    if api is None:
        return

    print(f"\n{color('[1/3] 获取模型列表...', 'cyan')}")

    try:
        data = api.get_models()
    except Exception as e:
        print(f"\n{color(f'错误: {e}', 'red')}")
        return
    
    # 解析模型列表
    all_models = data.get("data", [])
    print(f"{color(f'总模型数: {len(all_models)}', 'green')}")
    
    # 构建模型信息列表
    models = []
    for m in all_models:
        model_id = m.get("id", "")
        if should_exclude(model_id):
            continue
        
        vendor = get_vendor(model_id)
        models.append(ModelInfo(
            id=model_id,
            vendor=vendor,
            is_chat=True,
            is_available=True,
        ))
    
    # 按厂商分组
    vendors = group_by_vendor(models)
    
    # 过滤厂商
    if args.vendor:
        vendors = {k: v for k, v in vendors.items() if args.vendor.lower() in k.lower()}
        if not vendors:
            print(f"\n{color(f'未找到厂商: {args.vendor}', 'red')}")
            return
    
    # 打印结果
    if args.summary:
        print_vendor_summary(vendors)
    else:
        # 默认显示详细模型列表
        print_detailed_model_list(vendors)


def print_vendor_summary(vendors: dict):
    """打印厂商摘要"""
    print(f"\n{color('=' * 70, 'header')}")
    print(f"{color('厂商', 'header'):<30} {color('模型数量', 'header'):<12} {color('可用', 'header'):<10}")
    print(color('-' * 70, 'header'))
    
    for vendor, model_list in sorted(vendors.items()):
        available = len([m for m in model_list if m.is_available])
        print(f"{vendor:<30} {len(model_list):<12} {available:<10}")
    
    print(color('-' * 70, 'header'))
    total = sum(len(v) for v in vendors.values())
    total_avail = sum(len([m for m in v if m.is_available]) for v in vendors.values())
    print(f"{color('总计', 'bold'):<30} {color(str(total), 'green'):<12} {color(str(total_avail), 'green'):<10}")
    print(color('=' * 70, 'header'))


def print_detailed_model_list(vendors: dict):
    """打印详细模型列表（按厂商分组）"""
    all_models = []
    for v in vendors.values():
        all_models.extend(v)
    
    # 按厂商排序
    sorted_vendors = sorted(vendors.items(), key=lambda x: x[0])
    
    for vendor, model_list in sorted_vendors:
        # 按模型名排序
        sorted_models = sorted(model_list, key=lambda x: x.id)
        
        print(f"\n{color('=' * 70, 'header')}")
        header = f" {vendor} "
        print(f"{color(header, 'header'):^70}")
        print(color('=' * 70, 'header'))
        
        for m in sorted_models:
            # 简化厂商前缀显示
            model_name = m.id
            # 如果模型名以厂商/开头，简化显示
            if f"{vendor}/" in model_name:
                model_name = model_name.split("/", 1)[1]
            
            available_icon = color("●", "green") if m.is_available else color("○", "red")
            print(f"  {available_icon}  {color(model_name, 'cyan')}")
            print(f"      {color('完整ID:', 'yellow')} {m.id}")
    
    # 打印汇总
    total = sum(len(v) for v in vendors.values())
    print(f"\n{color('=' * 70, 'header')}")
    print(f"{color('总计:', 'bold')} {total} 个模型")
    print(f"{color('使用方法:', 'bold')} python nvidia_chat.py test <模型ID>")
    print(f"{color('例如:', 'bold')} python nvidia_chat.py test qwen/qwen3-next-80b-a3b-thinking")
    print(color('=' * 70, 'header'))


def print_model_table(models, show_speed=True):
    """打印模型表格"""
    if not models:
        print("没有可显示的模型")
        return
    
    # 按厂商和速度排序
    sorted_models = sorted(models, key=lambda x: (x.vendor, -(x.speed or 0)))
    
    print(f"\n{color('模型列表:', 'bold')}")
    print("-" * 100)
    print(f"{'#':<4} {'模型':<50} {'厂商':<15} {'速度':<20}")
    print("-" * 100)
    
    for i, m in enumerate(sorted_models):
        speed_str = format_speed(m.speed) if show_speed and m.speed else color("未测试", "yellow")
        print(f"{i+1:<4} {m.id:<50} {m.vendor:<15} {speed_str:<20}")


def cmd_test(args: argparse.Namespace) -> None:
    """测试模型性能"""
    if not args.model:
        print(f"\n{color('错误: 请指定模型名', 'red')}")
        print(f"用法: python nvidia_chat.py test <模型名>")
        return
    
    print(f"\n{color('[1/3] 测试模型:', 'cyan')} {color(args.model, 'green')}")
    
    api = make_api(args)
    if api is None:
        return
    
    # 测试简单问答
    print(f"\n{color('[2/3] 简单问答测试...', 'cyan')}")
    result = api.test_model(
        model=args.model,
        prompt=TEST_PROMPT,
        max_tokens=TEST_MAX_TOKENS,
        temperature=TEST_TEMPERATURE,
    )
    
    if result["success"]:
        print(f"""
{color('✓ 测试成功!', 'green')}
  模型: {result['model']}
  回复: {result['content']}
  Token数: {result['tokens']}
  总耗时: {result['elapsed']:.2f}s
  TTFB: {result['time_ttfb']:.3f}s
  速度: {result['speed']:.1f} tok/s
""")
    else:
        print(f"""
{color('✗ 测试失败!', 'red')}
  模型: {result['model']}
  错误: {result['error']}
  HTTP: {result['http_code']}
  耗时: {result['elapsed']:.2f}s
""")
        return
    
    # 代码生成测试
    if args.full:
        print(f"{color('[3/3] 代码生成测试...', 'cyan')}")
        result = api.test_model(
            model=args.model,
            prompt="Write a Python function to reverse a binary tree. Include comments.",
            max_tokens=300,
            temperature=0.7,
        )
        
        if result["success"]:
            print(f"""
{color('✓ 代码生成测试成功!', 'green')}
  速度: {result['speed']:.1f} tok/s
  回复:
{result['content'][:500]}{'...' if len(result['content']) > 500 else ''}
""")


def cmd_compare(args: argparse.Namespace) -> None:
    """同一 prompt 跑多个模型,横向对比输出和速度。"""
    api = make_api(args)
    if api is None:
        return

    if not args.prompt:
        print(f"\n{color('错误: 请提供 prompt', 'red')}")
        return

    # --models 逗号分隔,未指定则取 list 前 3 个
    if args.models:
        models = [m.strip() for m in args.models.split(",") if m.strip()]
    else:
        print(f"\n{color('[1/2] 获取模型列表...', 'cyan')}")
        try:
            data = api.get_models()
        except Exception as e:
            print(f"\n{color(f'错误: {e}', 'red')}")
            return
        ids = [m.get("id", "") for m in data.get("data", [])]
        models = [m for m in ids if not should_exclude(m)][:3]
        if not models:
            print(f"\n{color('没有可用模型', 'red')}")
            return

    print(f"\n{color(f'[2/2] 对比 {len(models)} 个模型...', 'cyan')}\n")
    print(f"{color('Prompt:', 'yellow')} {args.prompt[:200]}{'...' if len(args.prompt) > 200 else ''}\n")

    from concurrent.futures import ThreadPoolExecutor, as_completed

    results: Dict[str, Dict[str, Any]] = {}

    def _run_one(model_id: str) -> tuple[str, dict]:
        try:
            return model_id, api.test_model(
                model=model_id,
                prompt=args.prompt,
                max_tokens=args.max_tokens,
                temperature=args.temperature,
            )
        except Exception as e:
            return model_id, {
                "success": False, "model": model_id,
                "error": f"unexpected: {type(e).__name__}: {e}",
                "elapsed": 0.0, "http_code": 0,
            }

    with ThreadPoolExecutor(max_workers=max(1, args.parallel)) as ex:
        futures = [ex.submit(_run_one, m) for m in models]
        for future in as_completed(futures):
            model_id, result = future.result()
            results[model_id] = result
            if result["success"]:
                speed = result.get("speed", 0.0)
                print(f"  {color(model_id, 'cyan'):<55} ✓ {speed:5.1f} tok/s  {result.get('elapsed', 0):.2f}s")
            else:
                err = result.get("error", "未知")[:60]
                print(f"  {color(model_id, 'cyan'):<55} ✗ {err}")

    # 横向对比表格
    print(f"\n{color('=' * 100, 'header')}")
    print(f"{color('横向对比:', 'bold')}")
    print(f"{color('=' * 100, 'header')}")
    for model_id in models:
        r = results.get(model_id, {})
        print(f"\n{color(f'▸ {model_id}', 'cyan')}")
        if r.get("success"):
            content = r.get("content", "")
            print(f"  速度: {r.get('speed', 0):.1f} tok/s | 耗时: {r.get('elapsed', 0):.2f}s | TTFB: {r.get('time_ttfb', 0):.3f}s")
            print(f"  输出: {content[:300]}{'...' if len(content) > 300 else ''}")
        else:
            print(f"  失败: {r.get('error', '未知')}")


def cmd_bench(args: argparse.Namespace) -> None:
    """批量性能测试"""
    api = make_api(args)
    if api is None:
        return

    # --history: 直接打印上次跑的结果,不发请求
    if getattr(args, "history", False):
        latest = bench_history.get_latest()
        last = bench_history.get_last_run_time()
        if not latest:
            print(f"\n{color('尚无历史记录。请先跑一次 bench。', 'yellow')}\n")
            return
        print(f"\n{color(f'最近一次 bench: {last}', 'cyan')}\n")
        print(f"{'#':<4} {'模型':<50} {'速度':<15}")
        print("-" * 70)
        sorted_items = sorted(latest.items(), key=lambda x: x[1].get("speed", 0), reverse=True)
        for i, (model, stats) in enumerate(sorted_items, 1):
            speed = stats.get("speed", 0.0)
            print(f"{i:<4} {model:<50} {speed:5.1f} tok/s")
        print()
        return

    print(f"\n{color('[1/2] 获取模型列表...', 'cyan')}")

    try:
        data = api.get_models()
    except Exception as e:
        print(f"\n{color(f'错误: {e}', 'red')}")
        return
    
    all_models = data.get("data", [])

    # 过滤对话模型
    chat_models = []
    for m in all_models:
        model_id = m.get("id", "")
        if should_exclude(model_id):
            continue
        chat_models.append(model_id)

    # --vendor 过滤:只保留 vendor/ 开头的模型
    vendor = getattr(args, "vendor", None)
    if vendor:
        chat_models = [m for m in chat_models if m.lower().startswith(f"{vendor.lower()}/")]
        if not chat_models:
            print(f"\n{color(f'厂商 {vendor!r} 下没有可用模型', 'red')}")
            return

    # --random N 随机抽样 N 个(在所有过滤之后)
    random_n = getattr(args, "random", None)
    if random_n is not None and random_n > 0 and random_n < len(chat_models):
        import random as _random
        chat_models = _random.sample(chat_models, random_n)

    # 限制数量（避免测试太多）
    if args.limit:
        chat_models = chat_models[:args.limit]
    
    print(f"{color(f'待测试模型数: {len(chat_models)}', 'green')}")
    parallel = max(1, getattr(args, "parallel", 4))
    print(f"\n{color(f'[2/2] 开始性能测试 (并发 {parallel})...', 'cyan')}\n")

    from concurrent.futures import ThreadPoolExecutor, as_completed

    n = len(chat_models)
    bench_start = time.time()

    def _run_one(model_id: str) -> dict:
        """单模型测试,异常时返回合成失败结果而非逃逸。"""
        try:
            return api.test_model(
                model=model_id,
                prompt=TEST_PROMPT,
                max_tokens=50,
                temperature=TEST_TEMPERATURE,
            )
        except Exception as e:
            return {
                "success": False,
                "model": model_id,
                "error": f"unexpected: {type(e).__name__}: {e}",
                "elapsed": 0.0,
                "http_code": 0,
            }

    # 按提交顺序占位,as_completed 完成后回填,保持结果顺序与输入一致
    results: list[dict | None] = [None] * n

    with ThreadPoolExecutor(max_workers=parallel) as ex:
        future_to_idx = {
            ex.submit(_run_one, m): i for i, m in enumerate(chat_models)
        }
        done = 0
        for future in as_completed(future_to_idx):
            idx = future_to_idx[future]
            result = future.result()
            results[idx] = result
            done += 1

            # 累计 ETA: 用已完成的 done 个样本算平均,推算剩余
            elapsed_total = time.time() - bench_start
            avg_per_model = elapsed_total / done
            eta_remaining = avg_per_model * (n - done)
            eta_str = f"ETA {eta_remaining:5.0f}s" if eta_remaining >= 1 else "ETA   0s"

            model_id = chat_models[idx]
            print(f"[{done}/{n}] {color(model_id, 'cyan')}", end=" ")
            if result["success"]:
                speed = result['speed']
                print(f"✓ {speed:5.1f} tok/s | {result['content'][:25]:<25} | {eta_str}")
            else:
                # 实时进度行也保留足够长度(60),不放过有诊断价值的信息
                print(f"✗ {result.get('error', '未知错误')[:60]:<60} | {eta_str}")

    # 排序并显示结果
    print("\n" + "=" * 100)
    print(f"{color('性能测试结果（按速度排序）:', 'bold')}")
    print("=" * 100)
    print(f"{'#':<4} {'模型':<50} {'速度':<15} {'延迟':<10} {'状态'}")
    print("-" * 100)

    success_results = [r for r in results if r["success"]]
    fail_results = [r for r in results if not r["success"]]

    success_results.sort(key=lambda x: x["speed"], reverse=True)

    for i, r in enumerate(success_results):
        speed_str = format_speed(r["speed"])
        print(f"{i+1:<4} {r['model']:<50} {speed_str:<15} {r['elapsed']:.2f}s    ✓")

    for i, r in enumerate(fail_results):
        # 表格里只显示前 30 字避免列宽爆炸,完整错误在下方"失败详情"列出
        print(f"{len(success_results)+i+1:<4} {r['model']:<50} {'--':<15} {r['elapsed']:.2f}s    ✗ {r.get('error', '')[:30]}")

    # 失败详情: 完整错误信息,不被截断
    if fail_results:
        print("\n" + "=" * 100)
        print(f"{color('失败详情 (完整错误):', 'bold')}")
        print("=" * 100)
        for i, r in enumerate(fail_results, 1):
            model_name = r["model"]
            print(f"\n{color(f'[{i}] {model_name}', 'red')}")
            print(f"  错误: {r.get('error', '未知错误')}")
            print(f"  HTTP: {r.get('http_code', 0)}")
            print(f"  耗时: {r.get('elapsed', 0):.2f}s")

    # 持久化本次成功的结果到历史文件,供下次 `bench --history` 查看
    if success_results:
        try:
            path = bench_history.save_run(results)
            print(f"\n{color(f'✓ 已保存 {len(success_results)} 个结果到 {path}', 'green')}")
        except Exception as e:
            print(f"\n{color(f'! 保存历史失败: {e}', 'yellow')}")

    # --export json/csv: 把成功结果导出到指定文件
    export_path = getattr(args, "export", None)
    if export_path:
        try:
            _export_results(success_results, export_path)
            print(f"\n{color(f'✓ 已导出 {len(success_results)} 个结果到 {export_path}', 'green')}")
        except Exception as e:
            print(f"\n{color(f'! 导出失败: {e}', 'yellow')}")


# 思考内容的"严格"标记: 几乎只出现在 thinking 阶段,不太可能
# 出现在最终答案里。模糊标记(好的,、首先,、I think、Let me 等)
# 在最终答案中也很常见,不纳入过滤,避免误判合法回答。
_STRICT_THINKING_MARKERS = (
    '嗯，', '啊，', '呃，',
    'Hmm,', 'Hmm ', 'Hmm.',
    'Wait,', 'Wait.',
    'Let me think', 'Let me consider',
    'So,',  # 仅当单独成段时,作为思考的开场
)

# 流式场景下,只要缓冲的前缀匹配上面任一标记,就进入 skip 模式,
# 直到遇到空行才退出。
_STREAMING_THINKING_PATTERNS = _STRICT_THINKING_MARKERS


def filter_thinking_content(text: str) -> str:
    """过滤明显的思考前缀块。

    保守策略: 只剥离由"严格标记"开头的整段(以空行为结束),不会
    触碰"好的, "、"首先,"、"I think" 等模糊词(它们常常是答案本
    身的一部分,误判成本太高)。如果剥离后剩余内容 < 10 字符,
    视为没过滤到,原样返回。
    """
    import re

    lines = text.split('\n')
    filtered_lines: list[str] = []
    skip_mode = False

    for line in lines:
        if not skip_mode:
            stripped = line.lstrip()
            if stripped and any(stripped.startswith(m) for m in _STRICT_THINKING_MARKERS):
                # 进入思考段
                skip_mode = True
                continue
        else:
            # 已经在思考段中: 空行 → 退出 skip
            if not line.strip():
                skip_mode = False
                # 保留这个空行作为段落分隔
                filtered_lines.append(line)
                continue
            # 否则继续丢
            continue

        filtered_lines.append(line)

    result = '\n'.join(filtered_lines)

    if len(result.strip()) < 10:
        return text

    return result


class ThinkingSkipper:
    """流式输出时跳过思考内容的状态机"""

    THINKING_PATTERNS = list(_STREAMING_THINKING_PATTERNS)

    def __init__(self):
        self.in_thinking = False
        self.buffer = ""

    def should_skip(self, chunk: str) -> bool:
        """判断是否跳过当前 chunk"""
        self.buffer += chunk

        if self.in_thinking:
            if chunk == '\n':
                self.buffer = ""
                self.in_thinking = False
                return False
            return True

        for pattern in self.THINKING_PATTERNS:
            if self.buffer.startswith(pattern):
                self.in_thinking = True
                self.buffer = ""
                return True

        return False


def should_skip_chunk(chunk: str) -> bool:
    """全局思考跳过检测（使用单例模式）"""
    if not hasattr(should_skip_chunk, '_skipper'):
        should_skip_chunk._skipper = ThinkingSkipper()
    return should_skip_chunk._skipper.should_skip(chunk)


def reset_thinking_skipper():
    """重置思考跳过状态（每轮对话前调用）"""
    if hasattr(should_skip_chunk, '_skipper'):
        should_skip_chunk._skipper = ThinkingSkipper()


def cmd_chat(args: argparse.Namespace) -> None:
    """对话交互"""
    api = make_api(args)
    if api is None:
        return

    model = args.model or "qwen/qwen3-next-80b-a3b-thinking"

    # 打印标题栏
    print(f"""
{color('┌──────────────────────────────────────────────────────────────────────┐', 'header')}
{color('│', 'header')}  NVIDIA AI Chat                                                        {color('│', 'header')}
{color('│', 'header')}  模型: {model:<57} {color('│', 'header')}
{color('└──────────────────────────────────────────────────────────────────────┘', 'header')}
""")
    
    # 对话历史
    messages = []

    # --resume: 启动时从文件加载历史
    if getattr(args, "resume", None):
        try:
            with open(args.resume, encoding="utf-8") as f:
                loaded = json.load(f)
            if isinstance(loaded, list):
                messages = loaded
                print(f"{color(f'  [已从 {args.resume} 加载 {len(messages)} 条消息]', 'yellow')}\n")
        except (OSError, json.JSONDecodeError) as e:
            print(f"{color(f'  [加载历史失败: {e}]', 'red')}\n")

    if args.system and not any(m.get("role") == "system" for m in messages):
        messages.append({"role": "system", "content": args.system})
        print(f"{color('  [系统消息]', 'yellow')}  {args.system}\n")
    
    def print_message(role, content, stream=False):
        """打印消息（支持流式）"""
        role_color = 'cyan' if role == 'assistant' else 'green'
        role_icon = '❯' if role == 'user' else '🤖'
        role_label = 'USER' if role == 'user' else 'AI'
        
        # 如果是流式，在同一行输出
        if stream:
            print(f"{color(role_icon, role_color)} ", end="", flush=True)
            return
        
        # 非流式，打印完整消息
        lines = content.strip().split('\n')
        print(f"{color(role_icon, role_color)} {color(role_label, role_color)}")
        for line in lines:
            print(f"  {line}")
        print()
    
    def print_separator():
        """打印分隔线"""
        print(color("─" * 78, 'header'))
    
    while True:
        try:
            user_input = input(f"{color('❯', 'green')} ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n")
            # Ctrl-C / EOF 也走 save 逻辑
            if getattr(args, "save", None):
                try:
                    with open(args.save, "w", encoding="utf-8") as f:
                        json.dump(messages, f, ensure_ascii=False, indent=2)
                    print(f"{color(f'  [对话已保存到 {args.save} ({len(messages)} 条消息)]', 'green')}\n")
                except OSError as e:
                    print(f"{color(f'  [保存失败: {e}]', 'red')}\n")
            break

        if user_input.lower() in ["/quit", "/exit", "/q"]:
            print(f"{color('  再见!', 'cyan')}\n")
            # --save: 退出时把历史写到文件
            if getattr(args, "save", None):
                try:
                    with open(args.save, "w", encoding="utf-8") as f:
                        json.dump(messages, f, ensure_ascii=False, indent=2)
                    print(f"{color(f'  [对话已保存到 {args.save} ({len(messages)} 条消息)]', 'green')}\n")
                except OSError as e:
                    print(f"{color(f'  [保存失败: {e}]', 'red')}\n")
            break

        if user_input.lower() == "/help":
            TQ = chr(34) * 3  # 三个双引号,避免 f-string 解析问题
            print(f"""
{color('  快捷命令:', 'bold')}
  {color('/quit, /exit, /q', 'cyan')} - 退出对话
  {color('/clear', 'cyan')}              - 清空对话历史
  {color('/model <id>', 'cyan')}         - 切换模型
  {color('/stream', 'cyan')}             - 切换流式/非流式
  {color('/thinking on/off', 'cyan')}    - 开启/关闭思考
  {color('/help', 'cyan')}              - 显示此帮助

{color('  多行输入:', 'bold')}
  以 {color(TQ, 'cyan')} 开头的行进入多行模式,直到下一个独立的 {color(TQ, 'cyan')} 才发送。
  适合粘贴代码、长 prompt。
""")
            continue

        # 多行输入:""" 开头 → 读到下一个独立 """ 才发送
        if user_input == '"""':
            print(f"{color('  (多行模式,输入 ' + chr(34)*3 + ' 结束,Ctrl-C 取消)', 'yellow')}")
            ml_lines: list[str] = []
            try:
                while True:
                    line = input(f"{color('...', 'green')} ")
                    if line.strip() == '"""':
                        break
                    ml_lines.append(line)
            except (EOFError, KeyboardInterrupt):
                print(f"\n{color('  (多行输入已取消)', 'yellow')}")
                continue
            user_input = "\n".join(ml_lines).strip()
            if not user_input:
                print(f"{color('  (空内容,未发送)', 'yellow')}")
                continue
        
        if user_input.lower() == "/clear":
            messages = [] if not args.system else [{"role": "system", "content": args.system}]
            print(f"{color('  [对话已清空]', 'yellow')}\n")
            continue
        
        if user_input.lower() == "/stream":
            args.stream = not args.stream
            print(f"{color('  [流式输出: ' + ('开启' if args.stream else '关闭') + ']', 'yellow')}\n")
            continue
        
        if user_input.lower().startswith("/model "):
            new_model = user_input[7:].strip()
            if new_model:
                args.model = new_model
                print(f"{color('  [已切换到: ' + new_model + ']', 'yellow')}\n")
            continue
        
        if user_input.lower().startswith("/thinking "):
            thinking = user_input[11:].strip().lower()
            if thinking == "on":
                args.no_thinking = False
                print(f"{color('  [思考模式: 开启]', 'yellow')}\n")
            elif thinking == "off":
                args.no_thinking = True
                print(f"{color('  [思考模式: 关闭]', 'yellow')}\n")
            continue
        
        if not user_input:
            continue
        
        # 打印用户消息
        print_separator()
        messages.append({"role": "user", "content": user_input})
        print_message('user', user_input)
        
        # 重置思考跳过状态
        reset_thinking_skipper()

        # 工具模式:走 run_tool_loop,完全绕过原流式/非流式分支
        if args.tools:
            from tools import run_tool_loop
            from pathlib import Path as _Path
            if args.stream:
                print(f"{color('  [--tools 模式下使用非流式响应]', 'yellow')}\n")
            updated, final_text = run_tool_loop(
                api, model, messages, max_iters=5, root=_Path.cwd(),
                max_tokens=args.max_tokens, temperature=args.temperature,
            )
            messages = updated
            print()  # newline
            lines = final_text.splitlines()
            for line in lines:
                print(f"  {line}")
            print()
            print_separator()
            print()
            continue

        # 准备AI响应
        print(f"{color('🤖', 'cyan')} AI", end=" ", flush=True)
        
        # 如果启用思考过滤但使用流式输出，临时切换到非流式
        if args.stream and args.no_thinking:
            args.stream = False
            use_streaming = False
        else:
            use_streaming = args.stream
        
        # 流式输出
        if use_streaming:
            full_response = ""
            start_time = time.time()
            first_token_time = None
            try:
                token_count = 0
                for chunk in api._chat_stream({
                    "model": model,
                    "messages": messages,
                    "max_tokens": args.max_tokens,
                    "temperature": args.temperature,
                }, timeout=180):
                    if first_token_time is None:
                        first_token_time = time.time() - start_time
                    print(chunk, end="", flush=True)
                    full_response += chunk
                    token_count += 1
                
                elapsed = time.time() - start_time
                ttft = first_token_time or 0
                speed = token_count / elapsed if elapsed > 0 else 0
                
                print()  # 换行
                print(f"  {color(f'✨ {token_count} tokens · {elapsed:.1f}s · TTFT: {ttft:.2f}s · {speed:.1f} tok/s', 'yellow')}")
                messages.append({"role": "assistant", "content": full_response})
                
            except Exception as e:
                print(f"\n  {color(f'错误: {e}', 'red')}")
                messages.pop()  # 移除失败的消息
        else:
            # 非流式输出
            start_time = time.time()
            result = api.chat(
                model=model,
                messages=messages,
                max_tokens=args.max_tokens,
                temperature=args.temperature,
            )
            elapsed = time.time() - start_time
            
            response = result["response"]
            
            if "choices" in response:
                content = extract_content(response)

                # 过滤思考内容
                if args.no_thinking:
                    content = filter_thinking_content(content)
                
                tokens = response.get("usage", {}).get("completion_tokens", 0)
                ttft = result.get("time_ttfb", 0)
                speed = tokens / elapsed if elapsed > 0 else 0
                
                print()  # 换行
                lines = content.strip().split('\n')
                for line in lines:
                    print(f"  {line}")
                print()
                print(f"  {color(f'✨ {tokens} tokens · {elapsed:.1f}s · TTFT: {ttft:.2f}s · {speed:.1f} tok/s', 'yellow')}")
                messages.append({"role": "assistant", "content": content})
            else:
                error = response.get("error", {}).get("message", str(response)[:200])
                print(f"\n  {color(f'错误: {error}', 'red')}")
                messages.pop()  # 移除失败的消息
        
        print_separator()
        print()


# 子命令注册表: name → (handler, add_args_fn)
# 每个 add_args_* 函数只负责给对应的子解析器挂参数,
# 主体逻辑(cmd_list / cmd_test / ...)与参数定义分离,便于扩展。
def _add_list_args(subparsers: argparse._SubParsersAction) -> None:
    p = subparsers.add_parser("list", help="列出可用模型")
    p.add_argument("--vendor", "-v", help="按厂商过滤")
    p.add_argument("--summary", "-s", action="store_true",
                   help="只显示厂商摘要,不显示详细列表")


def _add_test_args(subparsers: argparse._SubParsersAction) -> None:
    p = subparsers.add_parser("test", help="测试模型性能")
    p.add_argument("model", nargs="?", help="模型 ID")
    p.add_argument("--full", "-f", action="store_true",
                   help="完整测试(包含代码生成)")


def _add_bench_args(subparsers: argparse._SubParsersAction) -> None:
    p = subparsers.add_parser("bench", help="批量性能测试")
    p.add_argument("--limit", "-l", type=int, help="限制测试数量")
    p.add_argument("--parallel", "-p", type=int, default=4,
                   help="并发数 (默认 4, 设为 1 = 串行)")
    p.add_argument("--history", action="store_true",
                   help="只看上次跑的结果,不实际请求")
    p.add_argument("--export", metavar="PATH",
                   help="把结果导出到文件,后缀 .json / .csv 自动选格式")
    p.add_argument("--vendor", metavar="NAME",
                   help="只测指定厂商的模型(按 vendor/ 前缀过滤)")
    p.add_argument("--random", type=int, metavar="N",
                   help="在过滤后随机抽样 N 个")


def _add_compare_args(subparsers: argparse._SubParsersAction) -> None:
    p = subparsers.add_parser("compare", help="同一 prompt 对比多个模型")
    p.add_argument("prompt", nargs="?", help="要发送的 prompt")
    p.add_argument("--models", "-m",
                   help="模型列表,逗号分隔(不指定则取前 3 个对话模型)")
    p.add_argument("--max-tokens", type=int, default=512, help="最大生成 token 数")
    p.add_argument("--temperature", type=float, default=0.7, help="温度参数")
    p.add_argument("--parallel", type=int, default=4,
                   help="并发数 (默认 4)")


def _add_chat_args(subparsers: argparse._SubParsersAction) -> None:
    p = subparsers.add_parser("chat", help="对话交互")
    p.add_argument("--model", "-m",
                   default="qwen/qwen3-next-80b-a3b-thinking",
                   help="模型 ID")
    p.add_argument("--stream", "-s", action="store_true", help="启用流式输出")
    p.add_argument("--system", help="系统提示词")
    p.add_argument("--max-tokens", type=int, default=1024, help="最大生成 Token 数")
    p.add_argument("--temperature", type=float, default=0.7, help="温度参数")
    p.add_argument("--no-thinking", action="store_true",
                   help="禁用思考过程(仅适用 qwen3 模型)")
    p.add_argument("--debug", action="store_true", help="显示调试信息")
    p.add_argument("--save", metavar="FILE",
                   help="退出时把对话历史保存到 JSON 文件")
    p.add_argument("--resume", metavar="FILE",
                   help="从 JSON 文件加载历史,继续之前的对话")
    p.add_argument("--tools", action="store_true",
                   help="启用工具调用(function calling):LLM 可读写当前目录下的文件(写需 y/n 确认)")


def _add_serve_args(subparsers: argparse._SubParsersAction) -> None:
    p = subparsers.add_parser("serve", help="OpenAI 兼容 HTTP 代理(默认前台,Ctrl-C 停止)")
    p.add_argument("action", nargs="?", default="start", choices=["start", "stop", "status"],
                   help="start(默认) / stop / status")
    p.add_argument("--host", default="127.0.0.1", help="绑定地址 (默认 127.0.0.1)")
    p.add_argument("--port", "-p", type=int, default=8000, help="端口 (默认 8000)")
    p.add_argument("--api-key", help="非本地绑定时需要的 Bearer 令牌")
    p.add_argument("--background", action="store_true", help="后台 daemon (POSIX only)")


def cmd_serve(args: argparse.Namespace) -> None:
    """Start/stop/status the OpenAI-compatible proxy."""
    from serve import (
        ServeServer, cmd_serve_stop, cmd_serve_status, write_pid_file,
        remove_pid_file, PID_FILE, LOG_FILE,
    )

    action = getattr(args, "action", "start")
    if action == "stop":
        sys.exit(cmd_serve_stop())
    if action == "status":
        sys.exit(cmd_serve_status())

    # action == "start"
    api = make_api(args)
    if api is None:
        return

    # Override the api_key on the server-side api with the explicit --api-key
    if getattr(args, "api_key", None):
        api.api_key = args.api_key

    if args.background:
        import os
        if os.name != "posix":
            print(f"\n{color('错误: --background 仅支持 POSIX 系统(macOS/Linux)', 'red')}\n")
            return
        from serve import daemonize
        daemonize(PID_FILE, LOG_FILE)
        # After daemonize, we're the grandchild process. Continue serving.

    print(f"""
{color('┌──────────────────────────────────────────────────────────────────────┐', 'header')}
{color('│', 'header')}  OpenAI 兼容代理已启动                                                {color('│', 'header')}
{color('│', 'header')}  端点: http://{args.host}:{args.port}/v1                              {color('│', 'header')}
{color('│', 'header')}  状态页: http://{args.host}:{args.port}/                            {color('│', 'header')}
{color('│', 'header')}  鉴权: {'关闭(localhost)' if args.host in ('127.0.0.1', '::1') else 'Bearer Token'}            {color('│', 'header')}
{color('│', 'header')}  停止: Ctrl-C (前台) / serve stop (后台)                          {color('│', 'header')}
{color('└──────────────────────────────────────────────────────────────────────┘', 'header')}
""")

    server = ServeServer(
        host=args.host,
        port=args.port,
        api_key=getattr(args, "api_key", "") or "",
    )
    server.api = api  # reuse the API we already created (with the right key)
    # In daemon mode, record our PID
    if args.background:
        write_pid_file(os.getpid())

    def _shutdown(signum, frame):
        print(f"\n  {color('收到信号,关闭中...', 'yellow')}")
        server.shutdown()
        if args.background:
            remove_pid_file()

    signal.signal(signal.SIGTERM, _shutdown)
    signal.signal(signal.SIGINT, _shutdown)

    try:
        server.serve_forever()
    finally:
        server.server_close()
        if args.background:
            remove_pid_file()


# 注册表: 命令名 → (handler, arg-adder)。main() 启动时按表挂载。
SUBCOMMANDS: Dict[str, tuple] = {
    "list": (cmd_list, _add_list_args),
    "test": (cmd_test, _add_test_args),
    "bench": (cmd_bench, _add_bench_args),
    "compare": (cmd_compare, _add_compare_args),
    "chat": (cmd_chat, _add_chat_args),
    "serve": (cmd_serve, _add_serve_args),  # ← new
}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="NVIDIA API Chat Tool - 模型查询、性能测试、对话交互",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  %(prog)s list                              列出所有模型
  %(prog)s list --vendor qwen                列出 qwen 厂商的模型
  %(prog)s test qwen/qwen3-next-80b-a3b-instruct   测试指定模型
  %(prog)s test qwen/qwen3-next-80b-a3b-instruct --full  完整测试
  %(prog)s bench                             批量测试所有模型
  %(prog)s bench --limit 20                  测试前 20 个模型
  %(prog)s chat                              开始对话(默认模型)
  %(prog)s chat --model mistralai/mixtral-8x7b-instruct-v0.1
  %(prog)s chat --stream                     启用流式输出
  %(prog)s chat --system "You are a pirate"  设置系统提示

API Key 配置(优先级从高到低):
  1. --api-key <key>
  2. export NVIDIA_API_KEY=<key>(推荐)
  3. config.py 中的 DEFAULT_API_KEY(开发回退)
""",
    )

    parser.add_argument(
        "--api-key", "-k",
        help="NVIDIA API Key(也可用 NVIDIA_API_KEY 环境变量)",
        default=None,
    )

    subparsers = parser.add_subparsers(dest="command", help="命令")
    for _name, (_handler, add_args) in SUBCOMMANDS.items():
        add_args(subparsers)

    args = parser.parse_args()

    if not args.command:
        print_banner()
        parser.print_help()
        print()
        print(f"{color('快速开始:', 'bold')}")
        print(f"  {color('python nvidia_chat.py list', 'cyan')}     - 查看可用模型")
        print(f"  {color('python nvidia_chat.py test <模型>', 'cyan')} - 测试模型性能")
        print(f"  {color('python nvidia_chat.py chat', 'cyan')}       - 开始对话")
        return

    handler, _ = SUBCOMMANDS[args.command]
    handler(args)


if __name__ == "__main__":
    main()
