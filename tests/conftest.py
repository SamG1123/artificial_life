"""Shared pytest setup.

Puts the repo root on sys.path and replaces GUI libraries with no-op stubs so
unit tests never move the real mouse or press real keys. Integration tests
(RUN_INTEGRATION=1) keep the real libraries.
"""
import os
import sys
import types

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


def _install_gui_stubs() -> None:
    pag = types.ModuleType("pyautogui")
    pag.FAILSAFE = False
    pag.size = lambda: (800, 600)
    pag.position = lambda: (0, 0)
    pag.screenshot = lambda *a, **k: None
    for name in ("click", "doubleClick", "rightClick", "moveTo", "dragTo",
                 "press", "write", "typewrite", "hotkey", "scroll",
                 "keyDown", "keyUp", "mouseDown", "mouseUp"):
        setattr(pag, name, lambda *a, **k: None)
    import contextlib
    pag.hold = lambda *a, **k: contextlib.nullcontext()
    sys.modules["pyautogui"] = pag

    clip = types.ModuleType("pyperclip")         # in-memory clipboard: never the real one
    clip.buffer = ""
    clip.copy = lambda text: setattr(clip, "buffer", text)
    clip.paste = lambda: clip.buffer
    sys.modules["pyperclip"] = clip
    sys.modules.setdefault("pygetwindow", types.ModuleType("pygetwindow"))


if os.getenv("RUN_INTEGRATION", "0") != "1":
    _install_gui_stubs()
