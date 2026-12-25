"""Camera loop without a camera or a model (torch, YOLO and transformers are stubbed)."""
import importlib
import sys
import threading
import types
from collections import deque

import pytest

pytest.importorskip("cv2")
import numpy as np  # noqa: E402


@pytest.fixture
def ip(monkeypatch):
    for name, attrs in (("torch", ()), ("ultralytics", ("YOLO",)),
                        ("transformers", ("pipeline", "AutoTokenizer", "AutoModel"))):
        stub = types.ModuleType(name)
        for attr in attrs:
            setattr(stub, attr, object)
        monkeypatch.setitem(sys.modules, name, stub)
    monkeypatch.delitem(sys.modules, "image_processing", raising=False)
    module = importlib.import_module("image_processing")
    yield module
    sys.modules.pop("image_processing", None)       # don't leave the stubbed copy behind


class FakeCapture:
    def __init__(self, count):
        self.left = count

    def read(self):
        self.left -= 1
        return (True, np.zeros((4, 4, 3), "uint8")) if self.left >= 0 else (False, None)

    def release(self):
        pass


@pytest.mark.parametrize("count", [0, 8])
def test_agent_keeps_running_without_a_camera_and_frames_are_bounded(ip, monkeypatch, count):
    eyes = ip.ObjectDetection.__new__(ip.ObjectDetection)
    eyes.frame_buffer = deque(maxlen=5)
    eyes.detect = lambda frame: ([], [])
    monkeypatch.setattr(ip.cv2, "VideoCapture", lambda index: FakeCapture(count))
    for name in ("imshow", "destroyAllWindows"):
        monkeypatch.setattr(ip.cv2, name, lambda *a: None)
    monkeypatch.setattr(ip.cv2, "waitKey", lambda ms: 0)
    stop = threading.Event()
    t = threading.Thread(target=eyes.camera_infer, args=(stop,), daemon=True)
    t.start()
    t.join(0.5)
    assert t.is_alive() and not stop.is_set()
    assert len(eyes.frame_buffer) == min(count, 5)
    stop.set()
    t.join(2)
    assert not t.is_alive()


def test_detect_runs_the_model_once(ip):
    calls = []

    class Box:
        xyxy, cls = [[1.0, 2.0, 3.0, 4.0]], [0]

    class Result:
        boxes, names = [Box()], {0: "cat"}

    eyes = ip.ObjectDetection.__new__(ip.ObjectDetection)
    eyes.model = type("Model", (), {"predict": lambda self, **k: calls.append(1) or [Result()]})()
    assert eyes.detect(None) == ([(1, 2, 3, 4)], ["cat"]) and len(calls) == 1
