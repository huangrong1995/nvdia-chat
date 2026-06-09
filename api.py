"""
NVIDIA API 调用封装
"""

import subprocess
import json
import time
import threading
import os
from pathlib import Path
from queue import Queue, Empty
from typing import Optional, Dict, Any, Generator, List, Tuple
from config import API_KEY, API_ENDPOINT, MODELS_ENDPOINT, CURL_OPTIONS


# get_models 缓存:5 分钟 TTL,跨进程共享(~/.nvidia_chat/models_cache.json)
# 用单文件 last-writer-wins,5 分钟窗口内并发写概率极低,可接受。
_MODELS_CACHE_FILE = Path.home() / ".nvidia_chat" / "models_cache.json"
_MODELS_CACHE_TTL = 300  # seconds


def _read_models_cache(ttl: int) -> Optional[Dict[str, Any]]:
    """如果缓存存在且新鲜,返回缓存的 data;否则返回 None。"""
    if not _MODELS_CACHE_FILE.is_file():
        return None
    try:
        with open(_MODELS_CACHE_FILE, encoding="utf-8") as f:
            payload = json.load(f)
        fetched_at = float(payload.get("fetched_at", 0))
        if (time.time() - fetched_at) > ttl:
            return None
        data = payload.get("data")
        return data if isinstance(data, dict) else None
    except (OSError, json.JSONDecodeError, ValueError):
        return None


def _write_models_cache(data: Dict[str, Any]) -> None:
    """原子写入:tmp file + os.replace。"""
    try:
        _MODELS_CACHE_FILE.parent.mkdir(parents=True, exist_ok=True)
        import tempfile
        fd, tmp = tempfile.mkstemp(
            dir=_MODELS_CACHE_FILE.parent,
            prefix=".models_cache.",
            suffix=".tmp",
        )
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(
                {"fetched_at": time.time(), "data": data},
                f, ensure_ascii=False,
            )
        os.replace(tmp, _MODELS_CACHE_FILE)
    except OSError:
        # 缓存写失败不影响主流程
        pass


def clear_models_cache() -> bool:
    """手动清空缓存(供 CLI --refresh-cache 等场景)。返回是否真有文件被删。"""
    try:
        if _MODELS_CACHE_FILE.is_file():
            _MODELS_CACHE_FILE.unlink()
            return True
    except OSError:
        pass
    return False


def extract_content(response: Dict[str, Any]) -> str:
    """从 chat 响应中安全提取 assistant 文本。

    某些模型(推理/工具调用/拒绝)可能返回 HTTP 200 + choices 但
    message.content 为 None 或缺失。统一规范成字符串,避免调用方
    对 None 做切片/strip/append 时崩溃。
    """
    try:
        return response["choices"][0]["message"].get("content") or ""
    except (KeyError, IndexError, TypeError):
        return ""


# curl 退出码中代表"瞬时网络错误,值得重试"的子集(参见 `man curl`):
#   7  = couldn't connect
#   28 = operation timeout (curl 自己的 --max-time)
#   35 = SSL connect error
#   52 = empty reply from server
#   56 = receive failure
#   92 = HTTP/2 framing layer problem
RETRY_CURL_EXIT_CODES = {7, 28, 35, 52, 56, 92}


class NVIDIAAPI:
    """NVIDIA API 封装类"""
    
    def __init__(self, api_key: Optional[str] = None):
        self.api_key = api_key or API_KEY
        self.endpoint = API_ENDPOINT
        self.models_endpoint = MODELS_ENDPOINT
    
    def _run_curl(self, cmd: List[str], timeout: int = 120) -> Tuple[str, str, int]:
        """执行 curl 命令

        超时返回哨兵值 (stdout="", stderr="request timed out after Ns", returncode=-1),
        让上层走错误处理路径而不是让 TimeoutExpired 异常逃逸中断整个调用。
        """
        try:
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=timeout
            )
            return result.stdout, result.stderr, result.returncode
        except subprocess.TimeoutExpired:
            return ("", f"request timed out after {timeout}s", -1)

    def _run_curl_with_retry(self, cmd: List[str], timeout: int = 120,
                              max_retries: int = 2) -> Tuple[str, str, int]:
        """带指数退避重试的 curl 执行。

        仅对网络级瞬时错误重试(子进程 timeout + curl 退出码
        RETRY_CURL_EXIT_CODES),不解析 HTTP 状态码(留给 chat 层
        处理 429/503)。max_retries=2 表示最多尝试 3 次。
        """
        result: tuple[str, str, int] = ("", "", -1)
        for attempt in range(max_retries + 1):
            result = self._run_curl(cmd, timeout)
            _, _, returncode = result
            # 成功: returncode == 0 → 直接返回
            if returncode == 0:
                return result
            # 业务错误(curl 连上了但服务器回了非 2xx,exit code 22 等):
            # 留给上层解析 HTTP body,这里不重试
            if returncode != -1 and returncode not in RETRY_CURL_EXIT_CODES:
                return result
            # 其余 (returncode == -1 timeout, 或网络错误码): 重试
            if attempt < max_retries:
                time.sleep(0.5 * (2 ** attempt))  # 0.5s, 1.0s
        return result
    
    def get_models(self, *, use_cache: bool = True,
                    cache_ttl: int = _MODELS_CACHE_TTL) -> Dict[str, Any]:
        """获取模型列表

        默认使用磁盘缓存(TTL 5 分钟),跨进程共享。
        传 use_cache=False 强制实时拉取。
        """
        if use_cache:
            cached = _read_models_cache(cache_ttl)
            if cached is not None:
                return cached

        cmd = [
            "curl", "-s",
            *CURL_OPTIONS,
            "-H", f"Authorization: Bearer {self.api_key}",
            self.models_endpoint
        ]

        stdout, stderr, code = self._run_curl_with_retry(cmd)

        if code != 0:
            raise Exception(f"API 请求失败: {stderr}")

        data = json.loads(stdout)
        _write_models_cache(data)
        return data
    
    def chat(
        self,
        model: str,
        messages: List[Dict[str, str]],
        max_tokens: int = 1024,
        temperature: float = 0.7,
        stream: bool = False,
        timeout: int = 120,
        thinking: bool = True,
        tools: Optional[List[Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        """发送对话请求"""
        payload = {
            "model": model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
        }

        if tools is not None:
            payload["tools"] = tools
        
        # Qwen3 thinking 模型支持禁用思考过程
        if not thinking and ("qwen3" in model.lower() or "qwen" in model.lower()):
            payload["thinking"] = {"type": "disabled"}
        
        if stream:
            return self._chat_stream(payload, timeout, thinking=thinking)
        
        cmd = [
            "curl", "-s", "-w", "\n%{http_code}|%{time_total}|%{time_starttransfer}",
            *CURL_OPTIONS,
            "-X", "POST",
            self.endpoint,
            "-H", f"Authorization: Bearer {self.api_key}",
            "-H", "Content-Type: application/json",
            "-d", json.dumps(payload),
        ]

        # 重试策略: 单层循环处理两种瞬时失败
        #   - curl 退出码表示网络错误 (RETRY_CURL_EXIT_CODES 或 timeout sentinel -1)
        #   - HTTP 状态码 429/5xx
        # 不重试: HTTP 4xx (业务错误)、HTTP 200 (成功)
        # 最多 3 次尝试,指数退避 0.5s, 1.0s
        HTTP_RETRY_CODES = {429, 500, 502, 503, 504}
        max_attempts = 3
        start = time.time()
        stdout = stderr = ""
        http_code = 0
        time_total = 0.0
        time_ttfb = 0.0
        elapsed = 0.0
        body = ""
        for attempt in range(max_attempts):
            stdout, stderr, code = self._run_curl(cmd, timeout)
            elapsed = time.time() - start

            # 解析响应
            if "\n" in stdout:
                parts = stdout.rsplit("\n", 1)
                body = parts[0]
                timing_info = parts[1] if len(parts) > 1 else ""
            else:
                body = stdout
                timing_info = ""

            http_code = 0
            time_total = elapsed
            time_ttfb = 0.0

            if "|" in timing_info:
                try:
                    http_code = int(timing_info.split("|")[0].replace("HTTP:", ""))
                except:
                    pass
                try:
                    time_total = float(timing_info.split("|")[1].replace("TIME:", ""))
                except:
                    pass
                try:
                    time_ttfb = float(timing_info.split("|")[2].replace("TTFB:", ""))
                except:
                    pass

            # 决策: 是否重试?
            transport_error = code != 0 and (code == -1 or code in RETRY_CURL_EXIT_CODES)
            http_transient = http_code in HTTP_RETRY_CODES
            if not (transport_error or http_transient):
                break  # 成功 OR 业务错误,不再重试
            if attempt >= max_attempts - 1:
                break  # 已用尽所有尝试
            time.sleep(0.5 * (2 ** attempt))
        
        try:
            response = json.loads(body)
        except:
            # 解析失败时优先使用 stderr(可能来自 _run_curl 的超时哨兵)
            msg = stderr if stderr else body[:500]
            response = {"error": {"message": msg[:500]}}
        
        return {
            "response": response,
            "http_code": http_code,
            "elapsed": elapsed,
            "time_total": time_total,
            "time_ttfb": time_ttfb,
        }
    
    def _chat_stream(self, payload: Dict[str, Any], timeout: int,
                     thinking: bool = True) -> Generator[str, None, None]:
        """流式对话 (带总超时保护)"""
        # Qwen3 thinking 模型支持禁用思考过程
        if not thinking and ("qwen3" in payload.get("model", "").lower() or "qwen" in payload.get("model", "").lower()):
            payload["thinking"] = {"type": "disabled"}

        cmd = [
            "curl", "-s", "-N",
            *CURL_OPTIONS,
            "-X", "POST",
            self.endpoint,
            "-H", f"Authorization: Bearer {self.api_key}",
            "-H", "Content-Type: application/json",
            "-d", json.dumps(payload),
        ]

        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )

        # 用 reader 线程把行推入队列,主生成器按"总截止时间"等待,
        # 避免服务器挂着不发送时永久阻塞。SENTINEL_DONE 标识流结束。
        SENTINEL_DONE = ("__done__", None)
        queue: Queue = Queue()

        def _reader():
            try:
                for line in proc.stdout:
                    queue.put(("line", line))
            except Exception as e:
                queue.put(("error", e))
            finally:
                queue.put(SENTINEL_DONE)

        reader = threading.Thread(target=_reader, daemon=True)
        reader.start()

        deadline = time.monotonic() + timeout
        try:
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise subprocess.TimeoutExpired(cmd, timeout)
                try:
                    kind, value = queue.get(timeout=remaining)
                except Empty:
                    raise subprocess.TimeoutExpired(cmd, timeout)

                if kind == "__done__":
                    break
                if kind == "error":
                    raise value

                line = value
                if line.startswith("data: "):
                    data = line[6:].strip()
                    if data == "[DONE]":
                        break
                    try:
                        chunk = json.loads(data)
                        content = chunk.get("choices", [{}])[0].get("delta", {}).get("content", "")
                        if content:
                            yield content
                    except json.JSONDecodeError:
                        # 忽略不完整的 chunk(流末尾的半行)
                        pass
        finally:
            # 任何路径退出都要确保子进程死掉。kill/wait 都可能抛
            # OSError(进程已死),用 try/except 兜住避免掩盖原异常。
            if proc.poll() is None:
                try:
                    proc.kill()
                except OSError:
                    pass
                try:
                    proc.wait(timeout=5)
                except (subprocess.TimeoutExpired, OSError):
                    pass
            reader.join(timeout=2)
    
    def test_model(
        self,
        model: str,
        prompt: str = "What is 2+2?",
        max_tokens: int = 50,
        temperature: float = 0.7,
    ) -> Dict[str, Any]:
        """测试模型性能"""
        messages = [{"role": "user", "content": prompt}]
        
        result = self.chat(
            model=model,
            messages=messages,
            max_tokens=max_tokens,
            temperature=temperature,
        )
        
        response = result["response"]
        elapsed = result["elapsed"]
        time_ttfb = result["time_ttfb"]
        http_code = result["http_code"]
        
        if http_code == 200 and "choices" in response:
            content = extract_content(response)
            tokens = response.get("usage", {}).get("completion_tokens", 0)
            speed = tokens / elapsed if elapsed > 0 else 0
            
            return {
                "success": True,
                "model": model,
                "content": content,
                "tokens": tokens,
                "elapsed": elapsed,
                "time_ttfb": time_ttfb,
                "speed": speed,
                "http_code": http_code,
            }
        else:
            error = response.get("error", {}).get("message", str(response)[:200])
            return {
                "success": False,
                "model": model,
                "error": error,
                "elapsed": elapsed,
                "http_code": http_code,
            }


# 全局 API 实例
api = NVIDIAAPI()
