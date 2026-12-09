import os
import types

from reasoning.policy import LLMPolicy


class _FakeMessage:
    def __init__(self, content):
        self.content = content


class _FakeChoices:
    def __init__(self, content):
        self.message = _FakeMessage(content)


class _FakeResp:
    def __init__(self, content):
        self.choices = [types.SimpleNamespace(message=types.SimpleNamespace(content=content))]


class SeqGroq:
    """Return a sequence of predefined responses for each create() call."""

    def __init__(self, responses):
        self._responses = list(responses)

    class Chat:
        def __init__(self, parent):
            self._parent = parent

        class Completions:
            def __init__(self, parent):
                self._parent = parent

            def create(self, *args, **kwargs):
                if not self._parent._responses:
                    raise RuntimeError("No more fake responses")
                return _FakeResp(self._parent._responses.pop(0))

        @property
        def completions(self):
            return SeqGroq.Chat.Completions(self._parent)

    @property
    def chat(self):
        return SeqGroq.Chat(self)


def test_repair_succeeds(monkeypatch):
    # First LLM response contains invalid target_id (string), second is repaired
    responses = [
        '{"action":"click","target_id":"abc"}',
        '{"action":"click","target_id":7}',
    ]
    fake = SeqGroq(responses)

    policy = LLMPolicy()
    # inject fake groq client
    policy.groq_client = fake

    res = policy.select_action("click the first item", elements=[], history_context="")
    assert isinstance(res, dict)
    assert res.get("action") == "click"
    assert int(res.get("target_id")) == 7


def test_repair_fails_and_falls_back(monkeypatch):
    # Always-returning invalid JSON -> fallback should be used
    responses = [
        '{"action":"click","target_id":"notanint"}',
        '{"action":"click","target_id":"stillbad"}',
    ]
    fake = SeqGroq(responses)

    policy = LLMPolicy()
    policy.REPAIR_RETRIES = 2
    policy.groq_client = fake

    # Patch the local fallback to return a known sentinel
    def _fallback(goal, elements, history_context, **kwargs):
        return {"action": "open_app", "app_name": "notepad"}

    policy.local_fallback.select_action = _fallback

    res = policy.select_action("open notepad", elements=[], history_context="")
    assert res == {"action": "open_app", "app_name": "notepad"}
