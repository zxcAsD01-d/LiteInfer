#!/usr/bin/env python3
"""Run a built gateway against a local mock; no weights or external network."""
from __future__ import annotations
import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import secrets
import socket
import subprocess
import tempfile
import threading
import time
import urllib.error
import urllib.request


class Backend(BaseHTTPRequestHandler):
    def log_message(self, *_args):
        pass  # Suppress standard access logging; assertions still surface failures.

    def do_POST(self):
        request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        usage = {"prompt_tokens": 3, "completion_tokens": 1, "total_tokens": 4}
        payload = {"id": "smoke", "model": "smoke", "object": "chat.completion",
                   "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"},
                                "finish_reason": "stop"}], "usage": usage}
        if request.get("stream"):
            chunks = [{"id": "smoke", "choices": [{"index": 0, "delta": {"content": "ok"},
                       "finish_reason": "stop"}]}, {"choices": [], "usage": usage}]
            data = ("".join("data: " + json.dumps(chunk) + "\n\n" for chunk in chunks) +
                    "data: [DONE]\n\n").encode()
            content_type = "text/event-stream"
        else:
            data, content_type = json.dumps(payload).encode(), "application/json"
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def request(base: str, path: str, token: str = "", payload: dict | None = None):
    headers = {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}
    if path.startswith("/admin/"):
        headers["x-admin-key"] = token
    data = None if payload is None else json.dumps(payload).encode()
    query = urllib.request.Request(base + path, data=data, headers=headers)
    try:
        with urllib.request.urlopen(query, timeout=10) as response:
            return response.status, response.read()
    except urllib.error.HTTPError as error:
        return error.code, error.read()


def wait_ready(process: subprocess.Popen, base: str):
    for _ in range(100):
        if process.poll() is not None:
            raise RuntimeError("Release gateway exited before readiness")
        try:
            if request(base, "/health")[0] == 200:
                return
        except urllib.error.URLError:
            time.sleep(.05)
    raise TimeoutError("Release gateway did not become ready")


def verify(base: str, key: str, admin: str, version: str):
    assert json.loads(request(base, "/health")[1])["version"] == version
    assert request(base, "/v1/models")[0] == 401
    assert request(base, "/admin/system", key)[0] == 401
    assert json.loads(request(base, "/v1/models", key)[1])["data"][0]["id"] == "smoke"
    system = json.loads(request(base, "/admin/system", admin)[1])
    assert system["version"] == version and system["memory"]["total_bytes"] > 0
    payload = {"model": "smoke", "messages": [{"role": "user", "content": "test"}], "max_tokens": 8}
    status, response = request(base, "/v1/chat/completions", key, payload)
    assert status == 200 and json.loads(response)["choices"][0]["message"]["content"] == "ok"
    status, response = request(base, "/v1/chat/completions", key, {**payload, "stream": True})
    assert status == 200 and b"[DONE]" in response and b'"ok"' in response
    return {"health": True, "auth": True, "models": True, "telemetry": True,
            "json_proxy": True, "sse_proxy": True, "version": version, "os": system["os"]}


def run(binary: Path, version: str):
    backend = ThreadingHTTPServer(("127.0.0.1", 0), Backend)
    thread = threading.Thread(target=backend.serve_forever, daemon=True)
    thread.start()
    try:
        with tempfile.TemporaryDirectory(prefix="liteinfer-smoke-") as temporary:
            directory = Path(temporary)
            port, upstream = free_port(), backend.server_port
            config = directory / "config.toml"
            config.write_text(f'listen = "127.0.0.1:{port}"\ndatabase = "state.sqlite3"\n'
                f'[[models]]\nid = "smoke"\nupstream_model = "smoke"\n'
                f'base_url = "http://127.0.0.1:{upstream}/v1"\nmax_output_tokens = 16\n')
            key, admin = secrets.token_hex(32), secrets.token_hex(32)
            env = {**os.environ, "LITEINFER_API_KEY": key, "LITEINFER_ADMIN_KEY": admin}
            with (directory / "gateway.log").open("wb") as log:
                process = subprocess.Popen([str(binary), "--config", str(config), "serve"],
                    cwd=directory, env=env, stdout=log, stderr=log)
                try:
                    base = f"http://127.0.0.1:{port}"
                    wait_ready(process, base)
                    result = verify(base, key, admin, version)
                finally:
                    process.terminate()
                    try:
                        process.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait()
                        raise RuntimeError("Gateway did not stop gracefully")
                if process.returncode != 0:
                    raise RuntimeError(f"Gateway exit code {process.returncode}")
                return result
    finally:
        backend.shutdown()
        backend.server_close()
        thread.join(timeout=5)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--expected-version", default="1.1.0")
    args = parser.parse_args()
    print(json.dumps(run(args.binary.resolve(), args.expected_version), ensure_ascii=False))


if __name__ == "__main__":
    main()
