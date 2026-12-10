"""Simple action JSON validator used by the executor and LLMPolicy.

This lightweight validator enforces a small, well-known schema so we
can detect malformed LLM outputs early and attempt a repair prompt.
"""
from typing import Tuple, List

ALLOWED_ACTIONS = {
    "click",
    "download",
    "type",
    "press_key",
    "scroll",
    "navigate",
    "go_back",
    "open_browser",
    "open_app",
    "hotkey",
    "mouse_click_xy",
    "mouse_drag",
    "run_command",
    "draw_plan",
    "add_slide",
    "done",
}


def validate_action(action: object) -> Tuple[bool, List[str]]:
    """Validate an action dict against a minimal schema.

    Returns (is_valid, errors).
    """
    errs: List[str] = []
    if not isinstance(action, dict):
        errs.append("action must be a JSON object/dict")
        return False, errs

    if "action" not in action:
        errs.append("missing required field: action")
        return False, errs

    act = action.get("action")
    if not isinstance(act, str):
        errs.append("field 'action' must be a string")
        return False, errs

    if act not in ALLOWED_ACTIONS:
        errs.append(f"unsupported action '{act}'")

    # Basic per-action expectations
    if act in ("click", "download"):
        if "target_id" not in action:
            errs.append("'target_id' required for click/download")
        else:
            if not isinstance(action.get("target_id"), int):
                errs.append("'target_id' must be an integer")

    if act == "type":
        if "text" not in action or not isinstance(action.get("text"), str):
            errs.append("'text' string required for type action")

    if act == "mouse_click_xy":
        x = action.get("x")
        y = action.get("y")
        if not (isinstance(x, (int, float)) and isinstance(y, (int, float))):
            errs.append("'x' and 'y' numeric required for mouse_click_xy")

    if act == "open_browser":
        if "query" not in action or not isinstance(action.get("query"), str):
            errs.append("'query' string required for open_browser")

    if act == "open_app":
        if "app_name" not in action or not isinstance(action.get("app_name"), str):
            errs.append("'app_name' string required for open_app")

    # run_command may be dangerous — at least require a string
    if act == "run_command":
        if "command" not in action or not isinstance(action.get("command"), str):
            errs.append("'command' string required for run_command")

    if act == "add_slide":
        # allow either title/body or content
        if not (isinstance(action.get("title"), str) or isinstance(action.get("body"), str) or isinstance(action.get("content"), str)):
            errs.append("'add_slide' requires at least one of 'title', 'body', or 'content' as strings")

    # Accept 'done' with no extra fields
    if act == "done" and len(action.keys()) > 1:
        errs.append("'done' should not have extra fields")

    return (len(errs) == 0), errs
