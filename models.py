"""
模型列表管理
"""

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional
from config import COLORS


@dataclass
class ModelInfo:
    """模型信息"""
    id: str
    vendor: str
    is_chat: bool = True
    is_available: bool = True
    speed: Optional[float] = None  # tok/s
    latency: Optional[float] = None  # seconds
    note: str = ""

    @property
    def speed_display(self) -> str:
        if self.speed is None:
            return "未知"
        return f"{self.speed:.1f} tok/s"
    
    @property
    def latency_display(self) -> str:
        if self.latency is None:
            return "未知"
        return f"{self.latency:.2f}s"


# 排除模式数据源:
#   1. 默认: <package>/data/exclude_patterns.json (随包分发)
#   2. 用户覆盖: $NVIDIA_CHAT_EXCLUDE_FILE 或 ~/.nvidia_chat/exclude_patterns.json
#
# 用户文件完全替换默认(简单可预测),不是合并。
_USER_EXCLUDE = Path(
    os.environ.get(
        "NVIDIA_CHAT_EXCLUDE_FILE",
        str(Path.home() / ".nvidia_chat" / "exclude_patterns.json"),
    )
)
_DEFAULT_EXCLUDE = Path(__file__).parent / "data" / "exclude_patterns.json"


def _load_exclude_patterns() -> list[str]:
    """加载排除模式列表:用户文件优先,缺失则回退到默认。"""
    path = _USER_EXCLUDE if _USER_EXCLUDE.is_file() else _DEFAULT_EXCLUDE
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, list):
            return [str(p) for p in data]
    except (OSError, json.JSONDecodeError):
        pass
    return []


EXCLUDE_PATTERNS = _load_exclude_patterns()


def should_exclude(model_id: str) -> bool:
    """判断模型是否应被排除(专用模型)"""
    model_lower = model_id.lower()
    for pattern in EXCLUDE_PATTERNS:
        if pattern.lower() in model_lower:
            return True
    return False


def get_vendor(model_id: str) -> str:
    """获取模型厂商"""
    if "/" in model_id:
        return model_id.split("/")[0]
    return "unknown"


def filter_chat_models(models: List[ModelInfo]) -> List[ModelInfo]:
    """过滤出对话模型"""
    return [m for m in models if m.is_chat and m.is_available]


def group_by_vendor(models: List[ModelInfo]) -> dict:
    """按厂商分组"""
    vendors = {}
    for m in models:
        if m.vendor not in vendors:
            vendors[m.vendor] = []
        vendors[m.vendor].append(m)
    return vendors


def format_speed(speed: Optional[float]) -> str:
    """格式化速度显示"""
    if speed is None:
        return f"{COLORS['yellow']}未知{COLORS['end']}"
    if speed >= 40:
        return f"{COLORS['green']}{speed:.1f} tok/s 🚀{COLORS['end']}"
    elif speed >= 15:
        return f"{COLORS['cyan']}{speed:.1f} tok/s ⚡{COLORS['end']}"
    elif speed >= 5:
        return f"{COLORS['blue']}{speed:.1f} tok/s 💨{COLORS['end']}"
    else:
        return f"{COLORS['yellow']}{speed:.1f} tok/s 🐢{COLORS['end']}"


def print_model_table(models: List[ModelInfo], show_speed: bool = True):
    """打印模型表格"""
    if not models:
        print("没有可显示的模型")
        return
    
    # 按速度排序
    sorted_models = sorted(
        [m for m in models if m.speed is not None],
        key=lambda x: x.speed or 0,
        reverse=True
    ) + [m for m in models if m.speed is None]
    
    header = f"{'#':<4} {'模型':<50} {'厂商':<15} {'速度':<20} {'延迟':<10}"
    if show_speed:
        print("\n" + "=" * 100)
        print(f"{'#':<4} {'模型':<50} {'厂商':<15} {'速度':<20} {'延迟':<10}")
        print("-" * 100)
    
    for i, m in enumerate(sorted_models):
        speed_str = format_speed(m.speed) if show_speed else ""
        latency_str = m.latency_display if m.latency else "未知"
        note_str = f" ({m.note})" if m.note else ""
        
        print(
            f"{i+1:<4} {m.id:<50} {m.vendor:<15} "
            f"{speed_str:<20} {latency_str:<10}{note_str}"
        )


def print_vendor_summary(vendors: dict):
    """打印厂商摘要"""
    print("\n" + "=" * 60)
    print(f"{'厂商':<30} {'模型数量':<10} {'可用模型':<10}")
    print("-" * 60)
    
    for vendor, models in sorted(vendors.items()):
        available = len([m for m in models if m.is_available])
        print(f"{vendor:<30} {len(models):<10} {available:<10}")
    
    print("=" * 60)
    total = sum(len(v) for v in vendors.values())
    total_avail = sum(len([m for m in v if m.is_available]) for v in vendors.values())
    print(f"{'总计':<30} {total:<10} {total_avail:<10}")
