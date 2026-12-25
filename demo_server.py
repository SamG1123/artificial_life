"""Browser demo server for the hosted AI agent.

Run with:
    python demo_server.py
"""

from __future__ import annotations

import argparse
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

from agent import AgentController
from demo_page import HTML_PAGE, key_ok


class DemoRuntime:
    def __init__(self):
        self.agent = AgentController(headless=True)
        self._lock = threading.Lock()
        self._messages: list[dict] = []
        self._next_id = 1
        self._patch_speech_output()
        self.agent.start(install_signal_handlers=False)

    def _patch_speech_output(self) -> None:
        original_say = self.agent.brain._say

        def hooked_say(text: str):
            if text:
                self.record_message("agent", text)
            return original_say(text)

        self.agent.brain._say = hooked_say

    def record_message(self, role: str, text: str) -> dict:
        with self._lock:
            message = {
                "id": self._next_id,
                "role": role,
                "text": text,
                "ts": time.time(),
            }
            self._next_id += 1
            self._messages.append(message)
            del self._messages[:-1000]
            return dict(message)

    def get_messages(self, after: int = 0, limit: int = 100) -> list[dict]:
        with self._lock:
            return [m for m in self._messages if m["id"] > after][:limit]

    def status(self) -> dict:
        return self.agent.status()

    def chat(self, text: str) -> dict:
        user_message = self.record_message("user", text)
        self.agent.send_message(text)
        return {"ok": True, "message": user_message}

    def stop(self) -> None:
        self.agent.stop()


class DemoRequestHandler(BaseHTTPRequestHandler):
    server_version = "ArtificialLifeDemo/1.0"

    @property
    def runtime(self) -> DemoRuntime:
        return self.server.runtime  # type: ignore[attr-defined]

    def do_GET(self):
        parsed = urlparse(self.path)
        if parsed.path == "/":
            self._send_html(HTML_PAGE)
            return
        if not self._authorized():
            return
        if parsed.path == "/status":
            self._send_json(self.runtime.status())
            return
        if parsed.path == "/messages":
            after = int(parse_qs(parsed.query).get("after", ["0"])[0] or 0)
            messages = self.runtime.get_messages(after=after)
            self._send_json({"messages": messages})
            return
        self.send_error(404, "Not found")

    def do_POST(self):
        parsed = urlparse(self.path)
        if parsed.path != "/chat":
            self.send_error(404, "Not found")
            return
        if not self._authorized():
            return
        length = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(length) if length else b""
        text = ""
        if body:
            try:
                payload = json.loads(body.decode("utf-8"))
            except json.JSONDecodeError:
                payload = parse_qs(body.decode("utf-8"))
            if isinstance(payload, dict):
                text = payload.get("text") or ""
                if isinstance(text, list):
                    text = text[0] if text else ""
        text = text.strip()
        if not text:
            self.send_error(400, "Missing text")
            return
        result = self.runtime.chat(text)
        self._send_json(result, status=201)

    def _authorized(self) -> bool:
        if key_ok(self.headers.get("x-api-key")):
            return True
        self.send_error(401, "Unauthorized")
        return False

    def log_message(self, format, *args):
        return

    def _send_json(self, payload: dict, status: int = 200):
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _send_html(self, content: str, status: int = 200):
        data = content.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


def main() -> None:
    parser = argparse.ArgumentParser(description="Artificial Life demo server")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    runtime = DemoRuntime()
    server = ThreadingHTTPServer((args.host, args.port), DemoRequestHandler)
    server.runtime = runtime  # type: ignore[attr-defined]

    try:
        print(f"Demo server running at http://{args.host}:{args.port}")
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.shutdown()
        runtime.stop()


if __name__ == "__main__":
    main()