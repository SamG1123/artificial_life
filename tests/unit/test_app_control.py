import pytest
import sys
import os

# Ensure repo root is on sys.path for imports
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

# Provide lightweight fakes for GUI modules that may not be installed in test env
import types
if 'pyautogui' not in sys.modules:
    fake_pag = types.ModuleType('pyautogui')
    fake_pag.size = lambda: (800, 600)
    fake_pag.screenshot = lambda: None
    fake_pag.click = lambda *a, **k: None
    fake_pag.press = lambda *a, **k: None
    fake_pag.write = lambda *a, **k: None
    fake_pag.hotkey = lambda *a, **k: None
    sys.modules['pyautogui'] = fake_pag

if 'pygetwindow' not in sys.modules:
    sys.modules['pygetwindow'] = types.ModuleType('pygetwindow')

from action.app_control import AppController


def test_open_app_success(monkeypatch):
    ctrl = AppController()

    # Patch _launch_windows_app to avoid actually launching anything
    monkeypatch.setattr(ctrl, "_launch_windows_app", lambda app: True)
    monkeypatch.setattr(ctrl, "_focus_window", lambda app: None)

    res = ctrl.open_app("Notepad")
    assert "SUCCESS: opened" in res
    assert ctrl.pop_undo() is not None


def test_open_app_empty_name():
    ctrl = AppController()
    res = ctrl.open_app("")
    assert res.startswith("FAILED:" )
