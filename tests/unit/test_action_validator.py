import pytest
import sys
import os

# Ensure repo root is on sys.path for imports
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

# Provide lightweight fake modules to avoid importing heavy GUI libs during tests
import types
if 'pyautogui' not in sys.modules:
    fake_pag = types.ModuleType('pyautogui')
    fake_pag.size = lambda: (800, 600)
    sys.modules['pyautogui'] = fake_pag
if 'pygetwindow' not in sys.modules:
    sys.modules['pygetwindow'] = types.ModuleType('pygetwindow')

from action.action_validator import validate_action


def test_validate_action_click_ok():
    action = {"action": "click", "target_id": 5}
    ok, errs = validate_action(action)
    assert ok and not errs


def test_validate_action_click_missing_target():
    action = {"action": "click"}
    ok, errs = validate_action(action)
    assert not ok
    assert any("target_id" in e for e in errs)


def test_validate_action_open_app_ok():
    action = {"action": "open_app", "app_name": "PowerPoint"}
    ok, errs = validate_action(action)
    assert ok


def test_validate_action_invalid_type():
    action = "not a dict"
    ok, errs = validate_action(action)
    assert not ok
    assert "must be a JSON object" in errs[0]
