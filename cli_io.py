"""
CLI 渲染工具: 颜色、banner、表格、表格分隔线等所有和"如何把
结果呈现给用户"相关的代码集中在这里。业务逻辑不应该关心颜色。
"""
from config import COLORS


def color(text: str, color_name: str) -> str:
    """给文本添加颜色,未知颜色名退化为无色(不会抛异常)。"""
    return f"{COLORS.get(color_name, '')}{text}{COLORS['end']}"


def print_banner() -> None:
    """打印启动 banner。"""
    banner = f"""
{color('╔══════════════════════════════════════════════════════════════════╗', 'header')}
{color('║', 'header')}          NVIDIA API Chat Tool v1.0                              {color('║', 'header')}
{color('║', 'header')}          支持模型查询 | 性能测试 | 对话交互                      {color('║', 'header')}
{color('╚══════════════════════════════════════════════════════════════════╝', 'header')}
"""
    print(banner)


def print_section(title: str, width: int = 70) -> None:
    """打印一级标题 (header 颜色),带 = 上下边框。"""
    bar = "=" * width
    print(f"\n{color(bar, 'header')}")
    print(f"{color(title, 'header'):^{width}}")
    print(f"{color(bar, 'header')}")


def print_subsection(title: str, width: int = 70) -> None:
    """打印二级标题 (bold),带 - 上下边框。"""
    bar = "-" * width
    print(f"\n{color(bar, 'header')}")
    print(f"{color(title, 'bold'):^{width}}")
    print(f"{color(bar, 'header')}")
