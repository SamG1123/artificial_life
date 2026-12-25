"""action — the action layer for the AI agent.

Exposes domain controllers that execute commands in the environment:
    BrowserController  — click, scroll, type, navigate (via Selenium)
    AppController      — open, close, switch desktop apps
    SystemController   — shell commands, file ops, power management
    CameraController   — capture images, track objects
"""

from importlib import import_module

# Loaded on first use: the controllers need pyautogui, which can't be imported
# without a display (the hosted demo), and action_validator doesn't need them.
_WHERE = {
    "AppController": "app_control",
    "SystemController": "system_control",
    "CameraController": "camera_control",
    "BaseController": "base",
    "OfficeController": "office_control",
}

__all__ = list(_WHERE)


def __getattr__(name: str):
    if name in _WHERE:
        return getattr(import_module(f".{_WHERE[name]}", __name__), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
