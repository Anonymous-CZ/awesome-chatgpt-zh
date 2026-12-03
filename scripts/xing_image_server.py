#!/usr/bin/env python3
"""本地静态站点 + TeleAI Xing-Image2.0 API 代理（仅依赖 Python 标准库）。

配置：在项目根目录 .env 中填写（环境变量优先级更高，可覆盖 .env）：
  TELEAI_API_KEY     必填，TeleAI 控制台申请的长效 API Key
  TELEAI_APP_ID      必填，TeleAI 控制台创建应用得到的 AppID
  TELEAI_DEVICE_UUID 可选，设备管理中的设备 UUID

启动：
  python scripts/xing_image_server.py
然后访问 http://127.0.0.1:8000/xing-image.html
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SITE_DIR = ROOT / "site"

SUBMIT_URL = "https://api-maas.teleai.com.cn/aipaas/mllm/v1/aiGeneratedImage/multimodal"
RESULT_URL = "https://api-maas.teleai.com.cn/aipaas/lm/v1/asyncResult/query"
FILE_BASE = "https://api-maas.teleai.com.cn/aipaas-file/lm"
TELEAI_HOST = "api-maas.teleai.com.cn"
TASK_ID = 10001
MAX_CONCURRENCY = 4
MAX_PROMPTS = 20

RATIOS = {(1, 1), (9, 16), (16, 9), (4, 3), (3, 4), (2, 3), (3, 2)}
QUALITIES = {"highres", "midres", "lowres", "normal"}


class ConfigError(Exception):
    """缺少必要的本地配置。"""


class TeleAIError(Exception):
    """TeleAI 接口调用失败。"""


def as_code(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        return int(str(value).strip())
    except (TypeError, ValueError):
        return None


def load_env_file(path: Path) -> None:
    if not path.is_file():
        return
    for raw in path.read_text(encoding="utf-8-sig").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key, value = key.strip(), value.strip()
        if not key:
            continue
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
            value = value[1:-1]
        os.environ.setdefault(key, value)


def missing_config() -> list[str]:
    missing = []
    if not os.environ.get("TELEAI_API_KEY", "").strip():
        missing.append("TELEAI_API_KEY")
    if not os.environ.get("TELEAI_APP_ID", "").strip():
        missing.append("TELEAI_APP_ID")
    return missing


def auth_headers() -> dict[str, str]:
    missing = missing_config()
    if missing:
        raise ConfigError("缺少配置（.env 或环境变量）：" + ", ".join(missing))

    api_key = os.environ["TELEAI_API_KEY"].strip()
    app_id = os.environ["TELEAI_APP_ID"].strip()
    authorization = api_key if api_key.lower().startswith("bearer ") else f"Bearer {api_key}"

    headers = {
        "Content-Type": "application/json",
        "X-APP-ID": app_id,
        "Authorization": authorization,
    }
    device_uuid = os.environ.get("TELEAI_DEVICE_UUID", "").strip()
    if device_uuid:
        headers["Device-Uuid"] = device_uuid
    return headers


def http_json(
    url: str,
    *,
    method: str = "GET",
    payload: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
    timeout: int = 30,
) -> dict[str, Any]:
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(url, data=data, headers=headers or {}, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", "replace")[:800]
        raise TeleAIError(f"TeleAI 返回 HTTP {exc.code}：{body}") from exc
    except urllib.error.URLError as exc:
        raise TeleAIError(f"无法连接 TeleAI：{exc.reason}") from exc

    if not raw.strip():
        return {}
    try:
        result = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise TeleAIError(f"TeleAI 返回内容不是 JSON：{raw[:300]}") from exc
    if isinstance(result, str):
        try:
            result = json.loads(result)
        except json.JSONDecodeError:
            pass
    if not isinstance(result, dict):
        raise TeleAIError("TeleAI 返回结构异常")
    return result


def gateway_error(result: dict[str, Any]) -> str | None:
    if result.get("success") is False:
        return str(result.get("msg") or result.get("message") or "网关校验失败")
    if as_code(result.get("code")) == -1 and result.get("data") is None:
        return str(result.get("msg") or result.get("message") or "网关错误")
    return None


def normalize_result_url(url: Any) -> str:
    if not isinstance(url, str) or not url.strip():
        return RESULT_URL
    candidate = url.strip()
    parsed = urllib.parse.urlsplit(candidate)
    if parsed.scheme == "https" and parsed.hostname == TELEAI_HOST:
        return candidate
    return RESULT_URL


def image_url(path: str) -> str:
    path = path.strip()
    if path.startswith(("http://", "https://")):
        return path
    return f"{FILE_BASE}/{path.lstrip('/')}"


def validate_task(raw: Any, defaults: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(raw, dict):
        raise ValueError("每个任务必须是 JSON 对象")

    prompt = raw.get("prompt", defaults.get("prompt"))
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("prompt 不能为空")
    if len(prompt) > 2000:
        raise ValueError("prompt 不能超过 2000 个字符")

    batch_size = raw.get("batch_size", defaults.get("batch_size", 1))
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or not 1 <= batch_size <= 4:
        raise ValueError("batch_size 必须是 1~4 的整数")

    ratio = raw.get("resolution_ratio", defaults.get("resolution_ratio", [1, 1]))
    if (
        not isinstance(ratio, list)
        or len(ratio) != 2
        or any(isinstance(x, bool) or not isinstance(x, int) for x in ratio)
        or tuple(ratio) not in RATIOS
    ):
        raise ValueError("resolution_ratio 必须是 [1,1]/[9,16]/[16,9]/[4,3]/[3,4]/[2,3]/[3,2] 之一")

    quality = raw.get("quality", defaults.get("quality", "normal"))
    if quality not in QUALITIES:
        raise ValueError("quality 必须是 highres/midres/lowres/normal 之一")

    add_logo = raw.get("add_logo", defaults.get("add_logo", False))
    if not isinstance(add_logo, bool):
        raise ValueError("add_logo 必须是布尔值")

    return {
        "prompt": prompt.strip(),
        "batch_size": batch_size,
        "resolution_ratio": ratio,
        "quality": quality,
        "add_logo": add_logo,
    }


def validate_payload(payload: Any) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise ValueError("请求体必须是 JSON 对象")

    defaults = {
        "prompt": payload.get("prompt"),
        "batch_size": payload.get("batch_size", 1),
        "resolution_ratio": payload.get("resolution_ratio", [1, 1]),
        "quality": payload.get("quality", "normal"),
        "add_logo": payload.get("add_logo", False),
    }

    raw_tasks = payload.get("tasks")
    if isinstance(raw_tasks, list) and raw_tasks:
        if len(raw_tasks) > MAX_PROMPTS:
            raise ValueError(f"一次最多提交 {MAX_PROMPTS} 个任务")
        tasks = [validate_task(t, defaults) for t in raw_tasks]
    else:
        raw_prompts = payload.get("prompts")
        if raw_prompts is None:
            raw_prompts = [payload.get("prompt")]
        if not isinstance(raw_prompts, list) or not raw_prompts:
            raise ValueError("prompt、prompts 或 tasks 不能为空")
        if len(raw_prompts) > MAX_PROMPTS:
            raise ValueError(f"一次最多提交 {MAX_PROMPTS} 个任务")
        tasks = [validate_task({"prompt": p}, defaults) for p in raw_prompts]

    concurrency = payload.get("concurrency", 1)
    if (
        isinstance(concurrency, bool)
        or not isinstance(concurrency, int)
        or not 1 <= concurrency <= MAX_CONCURRENCY
    ):
        raise ValueError(f"concurrency 必须是 1~{MAX_CONCURRENCY} 的整数")

    max_wait = payload.get("max_wait", 180)
    if isinstance(max_wait, bool) or not isinstance(max_wait, int) or not 5 <= max_wait <= 600:
        raise ValueError("max_wait 必须是 5~600 的整数秒")

    poll_interval = payload.get("poll_interval", 3)
    if (
        isinstance(poll_interval, bool)
        or not isinstance(poll_interval, (int, float))
        or not 1 <= poll_interval <= 10
    ):
        raise ValueError("poll_interval 必须是 1~10 的秒数")

    first = tasks[0]
    return {
        **first,
        "tasks": tasks,
        "prompts": [t["prompt"] for t in tasks],
        "concurrency": concurrency,
        "max_wait": max_wait,
        "poll_interval": float(poll_interval),
    }


def submit_job(opts: dict[str, Any], headers: dict[str, str]) -> dict[str, Any]:
    seq_id = uuid.uuid4().hex
    body = {
        "seq_id": seq_id,
        "task_id": TASK_ID,
        "prompt": opts["prompt"],
        "batch_size": opts["batch_size"],
        "resolution_ratio": opts["resolution_ratio"],
        "add_logo": opts["add_logo"],
        "return_mode": 1,
        "extra_message": [
            {"key": "quality", "value": opts["quality"]},
            {"key": "task", "value": "t2i"},
        ],
    }

    resp = http_json(SUBMIT_URL, method="POST", payload=body, headers=headers, timeout=30)
    error = gateway_error(resp)
    if error:
        raise TeleAIError(error)

    code = as_code(resp.get("code"))
    flag = as_code(resp.get("flag"))
    if code not in (10000, 0) or flag == 0:
        raise TeleAIError(
            f"提交任务失败：code={code}, message={resp.get('message') or resp.get('msg') or '未知错误'}"
        )

    request_id = str(resp.get("requestId") or seq_id)
    return {
        "requestId": request_id,
        "resultUrl": normalize_result_url(resp.get("resultUrl")),
        "taskId": TASK_ID,
    }


def query_result(request_id: str, result_url: str, headers: dict[str, str]) -> dict[str, Any]:
    parsed = urllib.parse.urlsplit(result_url)
    query = dict(urllib.parse.parse_qsl(parsed.query, keep_blank_values=True))
    query["requestId"] = request_id
    url = urllib.parse.urlunsplit(
        (parsed.scheme, parsed.netloc, parsed.path, urllib.parse.urlencode(query), "")
    )

    resp = http_json(url, method="GET", headers=headers, timeout=20)
    error = gateway_error(resp)
    if error:
        raise TeleAIError(error)

    code = as_code(resp.get("code"))
    flag = as_code(resp.get("flag"))
    message = str(resp.get("message") or resp.get("msg") or "")
    data = resp.get("data")
    if isinstance(data, str):
        try:
            data = json.loads(data)
        except json.JSONDecodeError:
            data = None

    status = as_code(data.get("status")) if isinstance(data, dict) else None
    pending_hint = ("任务处理中", "获取信息失败", "处理中")

    if code in (990003, 992008) or any(hint in message for hint in pending_hint):
        state = "pending"
    elif status == 2:
        state = "success"
    elif status == 3 or flag == 0:
        state = "failed"
    elif code not in (None, 0, 10000) and not isinstance(data, dict):
        state = "failed"
    else:
        state = "pending"

    images: list[str] = []
    meta: dict[str, Any] = {}
    if isinstance(data, dict):
        task_result = data.get("task_result")
        if isinstance(task_result, str):
            try:
                task_result = json.loads(task_result)
            except json.JSONDecodeError:
                task_result = None
        if isinstance(task_result, dict):
            images = [image_url(p) for p in (task_result.get("out_image") or []) if isinstance(p, str) and p.strip()]
            for item in task_result.get("out_extra_message") or []:
                if isinstance(item, dict) and "key" in item:
                    meta[str(item["key"])] = item.get("value")

    if state == "success" and not images:
        state = "failed"
        message = message or "任务完成但未返回图片"

    return {
        "state": state,
        "code": code,
        "message": message,
        "status": status,
        "requestId": request_id,
        "images": images,
        "meta": meta,
    }


def submit_with_retry(opts: dict[str, Any], headers: dict[str, str]) -> dict[str, Any]:
    delay = 3
    for attempt in range(4):
        try:
            return submit_job(opts, headers)
        except TeleAIError as exc:
            text = str(exc)
            retriable = (
                "10401" in text
                or "任务繁忙" in text
                or "HTTP 429" in text
                or "TOO_MANY_REQUESTS" in text
            )
            if not retriable or attempt == 3:
                raise
            time.sleep(delay)
            delay *= 2
    raise TeleAIError("提交失败")


def wait_for_job(
    job: dict[str, Any], headers: dict[str, str], max_wait: int, poll_interval: float
) -> dict[str, Any]:
    deadline = time.time() + max_wait
    last: dict[str, Any] | None = None
    while time.time() < deadline:
        last = query_result(job["requestId"], job["resultUrl"], headers)
        if last["state"] != "pending":
            return last
        time.sleep(poll_interval)
    return last or {"state": "pending", "message": "尚未开始轮询"}


def run_one(opts: dict[str, Any], headers: dict[str, str]) -> dict[str, Any]:
    job = submit_with_retry(opts, headers)
    result = wait_for_job(job, headers, opts["max_wait"], opts["poll_interval"])
    return {"prompt": opts["prompt"], "job": job, **result}


class Handler(SimpleHTTPRequestHandler):
    server_version = "AwesomeChatGPTZH/1.0"

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, directory=str(SITE_DIR), **kwargs)

    def log_message(self, fmt: str, *args: Any) -> None:
        sys.stderr.write("%s - %s\n" % (self.log_date_time_string(), fmt % args))

    def _json(self, status: int, obj: dict[str, Any]) -> None:
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _origin_ok(self) -> bool:
        origin = self.headers.get("Origin")
        if not origin:
            return True
        try:
            parsed = urllib.parse.urlsplit(origin)
        except ValueError:
            return False
        return parsed.scheme in ("http", "https") and parsed.netloc == self.headers.get("Host", "")

    def _read_json(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0") or 0)
        if length <= 0 or length > 65536:
            raise ValueError("请求体为空或超过 64 KB")
        payload = json.loads(self.rfile.read(length).decode("utf-8"))
        if not isinstance(payload, dict):
            raise ValueError("请求体必须是 JSON 对象")
        return payload

    def do_GET(self) -> None:
        split = urllib.parse.urlsplit(self.path)
        if split.path == "/api/xing-image/config":
            if not self._origin_ok():
                return self._json(403, {"error": "Origin 不允许"})
            missing = missing_config()
            return self._json(200, {
                "configured": not missing,
                "missing": missing,
                "model": "Xing-Image2.0",
                "taskId": TASK_ID,
            })

        if split.path == "/api/xing-image/result":
            if not self._origin_ok():
                return self._json(403, {"error": "Origin 不允许"})
            query = urllib.parse.parse_qs(split.query, keep_blank_values=True)
            request_id = (query.get("requestId") or [""])[0].strip()
            if not request_id:
                return self._json(400, {"error": "缺少 requestId"})
            result_url = normalize_result_url((query.get("resultUrl") or [""])[0])
            try:
                result = query_result(request_id, result_url, auth_headers())
                return self._json(200, result)
            except ConfigError as exc:
                return self._json(503, {"error": str(exc)})
            except TeleAIError as exc:
                return self._json(502, {"error": str(exc)})

        return super().do_GET()

    def do_POST(self) -> None:
        split = urllib.parse.urlsplit(self.path)
        allowed = (
            "/api/xing-image/generate",
            "/api/xing-image/generate-and-wait",
            "/api/xing-image/generate-batch-and-wait",
        )
        if split.path not in allowed:
            return super().do_POST()
        if not self._origin_ok():
            return self._json(403, {"error": "Origin 不允许"})

        try:
            opts = validate_payload(self._read_json())
        except (ValueError, json.JSONDecodeError) as exc:
            return self._json(400, {"error": str(exc)})

        try:
            headers = auth_headers()
            if split.path == "/api/xing-image/generate":
                job = submit_with_retry(opts, headers)
                return self._json(202, {"state": "submitted", **job})

            if split.path == "/api/xing-image/generate-batch-and-wait":
                collected: list[tuple[int, dict[str, Any]]] = []
                with ThreadPoolExecutor(max_workers=opts["concurrency"]) as pool:
                    futures = {
                        pool.submit(
                            run_one,
                            {
                                **task,
                                "max_wait": opts["max_wait"],
                                "poll_interval": opts["poll_interval"],
                            },
                            headers,
                        ): index
                        for index, task in enumerate(opts["tasks"])
                    }
                    for future in as_completed(futures):
                        index = futures[future]
                        try:
                            collected.append((index, future.result()))
                        except TeleAIError as exc:
                            collected.append((index, {
                                "prompt": opts["tasks"][index]["prompt"],
                                "state": "failed",
                                "message": str(exc),
                                "images": [],
                            }))
                jobs = [item for _, item in sorted(collected)]
                summary = {
                    "total": len(jobs),
                    "success": sum(1 for j in jobs if j.get("state") == "success"),
                    "failed": sum(1 for j in jobs if j.get("state") == "failed"),
                    "pending": sum(1 for j in jobs if j.get("state") == "pending"),
                    "concurrency": opts["concurrency"],
                }
                return self._json(200, {"state": "completed", "summary": summary, "jobs": jobs})

            job = submit_with_retry(opts, headers)
            result = wait_for_job(job, headers, opts["max_wait"], opts["poll_interval"])
            return self._json(200, {"state": result["state"], "job": job, "result": result})
        except ConfigError as exc:
            return self._json(503, {"error": str(exc)})
        except TeleAIError as exc:
            return self._json(502, {"error": str(exc)})


def main() -> None:
    parser = argparse.ArgumentParser(description="运行本站并提供 Xing-Image2.0 本地 API 代理")
    parser.add_argument("--host", default="127.0.0.1", help="监听地址，默认 127.0.0.1")
    parser.add_argument("--port", type=int, default=8000, help="监听端口，默认 8000")
    args = parser.parse_args()

    load_env_file(ROOT / ".env")
    missing = missing_config()
    if missing:
        print(
            "警告：.env / 环境变量未配置 " + ", ".join(missing) + "，生图接口会返回 503；静态站点仍可正常访问。",
            file=sys.stderr,
        )

    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"服务已启动：http://{args.host}:{args.port}/")
    print(f"生图页面：http://{args.host}:{args.port}/xing-image.html")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
