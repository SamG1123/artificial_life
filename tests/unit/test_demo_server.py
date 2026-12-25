"""FastAPI demo server with a fake agent."""
import asyncio
import os
import threading
from types import SimpleNamespace

import pytest

os.environ.setdefault("GROQ_API_KEY", "test-key")
pytest.importorskip("fastapi")
httpx = pytest.importorskip("httpx")
import demo_server_fastapi as demo  # noqa: E402


class FakeAgent:
    def __init__(self, headless=True):
        self.brain = SimpleNamespace(_say=lambda text: None)

    def start(self, install_signal_handlers=True):
        assert install_signal_handlers is False

    def send_message(self, text):       # answers from another thread, like the real brain
        threading.Thread(target=lambda: self.brain._say(f"echo {text}")).start()

    def status(self):
        return {"running": True}


def test_chat_replies_and_api_key(monkeypatch):
    monkeypatch.setattr(demo, "AgentController", FakeAgent)
    monkeypatch.setenv("DEMO_API_KEY", "k")

    async def go():
        monkeypatch.setattr(demo, "runtime", demo.Runtime())
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=demo.app), base_url="http://t") as c:
            for method, path in (("POST", "/chat"), ("GET", "/messages"), ("GET", "/status")):
                assert (await c.request(method, path)).status_code == 401
                assert (await c.request(method, path, headers={"x-api-key": "bad"})).status_code == 401
            key = {"x-api-key": "k"}
            assert (await c.post("/chat", headers=key, content=b"not json")).status_code == 400
            assert (await c.post("/chat", headers=key, json={"text": "hi"})).status_code == 201
            for _ in range(100):
                msgs = (await c.get("/messages", headers=key)).json()["messages"]
                if len(msgs) == 2:
                    break
                await asyncio.sleep(0.02)
            assert [(m["role"], m["text"]) for m in msgs] == [("user", "hi"), ("agent", "echo hi")]
            page = (await c.get("/")).text
            assert page.startswith("<!doctype html>") and page.rstrip().endswith("</html>")
    asyncio.run(go())
