"""Tools the TaskAgent can call to get real work done on this computer.

Each tool has:
  * a JSON schema (sent to the LLM as an OpenAI-style function definition)
  * an implementation that returns a plain-text result
  * a safety check that returns ALLOW, CONFIRM or BLOCK before it runs

Heavy dependencies (Selenium, EasyOCR, pyautogui) load lazily, so a task
that only uses the shell or files starts instantly.
"""

from __future__ import annotations

import base64
import difflib
import glob
import os
import re
import subprocess
import time
import webbrowser
from dataclasses import dataclass
from io import BytesIO
from typing import Callable

from automation import guards
from automation.guards import redact
from decision.safety import SafetyValidator, SafetyVerdict
from logging_config import get_logger

log = get_logger("tools")

MAX_RESULT_CHARS = 6000      # default cap on what a tool returns to the model
HARD_RESULT_CHARS = 20000    # cap even when a tool is asked for more (max_chars)
SHELL_TIMEOUT = 60

# Models sometimes wrap commands in `powershell -Command "..."`; we already run in PowerShell.
_PS_WRAPPER = re.compile(r'^\s*(powershell|pwsh)(\.exe)?\s+(-\w+\s+)*-c(ommand)?\s+(?P<q>["\']?)(?P<cmd>.*)(?P=q)\s*$',
                         re.IGNORECASE | re.DOTALL)


def _unwrap_shell(command: str) -> str:
    m = _PS_WRAPPER.match(command or "")
    return m.group("cmd").strip() if m else (command or "").strip()


# Set an input's value so frameworks (React etc.) notice, as if the user typed it.
_JS_SET_VALUE = """
const el = arguments[0], text = arguments[1];
const proto = el.tagName === 'TEXTAREA' ? HTMLTextAreaElement.prototype : HTMLInputElement.prototype;
const setter = Object.getOwnPropertyDescriptor(proto, 'value').set;
el.focus(); setter.call(el, text);
el.dispatchEvent(new Event('input', {bubbles: true}));
el.dispatchEvent(new Event('change', {bubbles: true}));
"""
# Submit the field's form (fallback when Enter didn't navigate).
_JS_SUBMIT = """
const el = arguments[0];
if (el.form) { el.form.requestSubmit ? el.form.requestSubmit() : el.form.submit(); return; }
for (const t of ['keydown', 'keypress', 'keyup'])
  el.dispatchEvent(new KeyboardEvent(t, {key: 'Enter', code: 'Enter', keyCode: 13, which: 13, bubbles: true}));
"""


def _truncate(text: str, limit: int = MAX_RESULT_CHARS) -> str:
    text = text or ""
    if len(text) <= limit:
        return text
    return text[:limit] + f"\n... [truncated {len(text) - limit} chars]"


@dataclass
class Tool:
    name: str
    description: str
    parameters: dict
    run: Callable[..., str]
    check: Callable[..., tuple[SafetyVerdict, str]] | None = None

    def schema(self) -> dict:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


def _params(props: dict, required: list[str] | None = None) -> dict:
    return {"type": "object", "properties": props, "required": required or []}


class ToolBox:
    """All tools plus the lazily created resources they share."""

    def __init__(self, safety: SafetyValidator | None = None):
        self.safety = safety or SafetyValidator()
        self._browser = None
        self._browser_elements: list[dict] = []
        self._ocr = None
        self._groq = None
        self._office = None
        self._saw_secrets = False    # a secret file was read during this task
        self.tools: dict[str, Tool] = {t.name: t for t in self._build()}

    @property
    def office(self):
        if self._office is None:
            from automation.office_tools import OfficeTools
            self._office = OfficeTools()
        return self._office

    # ── public API ────────────────────────────────────────────────

    # Tool groups sent to the model only when a task needs them: every tool
    # definition costs tokens on every step (Groq's free tier allows 8k/min).
    GROUPS = {
        "browser": ("browser_open", "browser_search", "browser_read", "browser_click",
                    "browser_type", "browser_press", "browser_scroll", "browser_back"),
        "office": ("excel_read", "excel_write", "word_read", "word_write"),
    }
    GROUP_HINTS = {
        "browser": "control a real Chrome browser: log-ins, forms, buttons, JavaScript pages",
        "office": "read/write Excel cells and Word document text directly",
    }

    def start_task(self) -> None:
        """Forget per-task safety state."""
        self._saw_secrets = False

    def schemas(self, groups: set[str] | None = None) -> list[dict]:
        """All tools, or the core tools plus the named groups."""
        if groups is None:
            return [t.schema() for t in self.tools.values()]
        hidden = {n for g, names in self.GROUPS.items() if g not in groups for n in names}
        return [t.schema() for name, t in self.tools.items() if name not in hidden]

    def check(self, name: str, args: dict) -> tuple[SafetyVerdict, str]:
        tool = self.tools.get(name)
        if tool is None:
            return SafetyVerdict.BLOCK, f"unknown tool '{name}'"
        if tool.check is None:
            return SafetyVerdict.ALLOW, ""
        try:
            return tool.check(**args)
        except Exception as e:      # never run something that could not be checked
            return SafetyVerdict.BLOCK, f"could not check this call: {type(e).__name__}: {e}"

    def run(self, name: str, args: dict) -> str:
        tool = self.tools[name]
        try:
            limit = MAX_RESULT_CHARS
            if isinstance(args.get("max_chars"), int):
                limit = max(MAX_RESULT_CHARS, min(args["max_chars"], HARD_RESULT_CHARS))
            return _truncate(redact(tool.run(**args)), limit)
        except TypeError as e:
            return f"ERROR: bad arguments for {name}: {e}"
        except Exception as e:  # tools must never crash the agent loop
            log.exception("Tool %s failed", name)
            return f"ERROR: {type(e).__name__}: {e}"

    def close(self) -> None:
        if self._browser is not None:
            try:
                self._browser.close_browser()
            except Exception:
                pass
            self._browser = None

    # ── safety checks ─────────────────────────────────────────────

    def _check_shell(self, command: str = "", **_) -> tuple[SafetyVerdict, str]:
        command = _unwrap_shell(command)
        verdict, _risk, reason = self.safety.validate(
            {"action": "run_command", "command": re.sub(r"[;|\r\n`]+", " ", command)}
        )
        if verdict == SafetyVerdict.BLOCK:
            return verdict, reason
        if guards.is_read_only(command):
            if guards.reads_secrets(command):
                return SafetyVerdict.CONFIRM, f"read something that may contain secrets: {command}"
            return SafetyVerdict.ALLOW, ""
        return SafetyVerdict.CONFIRM, f"run shell command: {command}"

    def _check_write(self, path: str = "", mode: str = "overwrite", **_) -> tuple[SafetyVerdict, str]:
        full = os.path.abspath(os.path.expanduser(path))
        if os.path.exists(full):
            verb = "append to" if mode == "append" else "overwrite"
            return SafetyVerdict.CONFIRM, f"{verb} existing file {full}"
        if guards.autorun_path(full):
            return SafetyVerdict.CONFIRM, f"create {full}, which can run by itself later"
        return SafetyVerdict.ALLOW, ""

    def _check_read(self, path: str = "", **_) -> tuple[SafetyVerdict, str]:
        if guards.sensitive_path(path):
            return SafetyVerdict.CONFIRM, f"read {path}, which may contain passwords or keys"
        return SafetyVerdict.ALLOW, ""

    def _check_open_app(self, name: str = "", **_) -> tuple[SafetyVerdict, str]:
        risk = guards.launch_risk(name)
        return (SafetyVerdict.CONFIRM, risk) if risk else (SafetyVerdict.ALLOW, "")

    def _check_outgoing(self, text: str, what: str) -> tuple[SafetyVerdict, str]:
        """Text that leaves this computer (an address, a search, a web form)."""
        if guards.carries_secret(text):
            return SafetyVerdict.BLOCK, f"{what} contains a password or key"
        if self._saw_secrets:
            return SafetyVerdict.CONFIRM, (f"send data to the web after reading a file with secrets "
                                           f"({what}: {text[:150]})")
        return SafetyVerdict.ALLOW, ""

    def _check_open_url(self, url: str = "", **_) -> tuple[SafetyVerdict, str]:
        # Same rule as open_url: without a scheme, only an existing file is opened as a file.
        is_file = os.path.exists(os.path.expanduser(url)) or guards._scheme(url) or re.match(r"^[A-Za-z]:", url)
        risk = guards.launch_risk(url) if is_file else ""
        if risk:
            return SafetyVerdict.CONFIRM, risk
        return self._check_outgoing(url, "the address")

    def _check_fetch(self, url: str = "", **_) -> tuple[SafetyVerdict, str]:
        verdict, reason = self._check_outgoing(url, "the address")
        if verdict != SafetyVerdict.ALLOW:
            return verdict, reason
        if guards.is_private_host(url):
            return SafetyVerdict.CONFIRM, f"open an address on this computer or local network: {url[:150]}"
        if guards.long_url(url):
            return SafetyVerdict.CONFIRM, f"open an unusually long address: {url[:200]}..."
        return SafetyVerdict.ALLOW, ""

    def _check_browser_open(self, url: str = "", **_) -> tuple[SafetyVerdict, str]:
        if url.strip().lower().startswith(("file:", "view-source:")):
            return SafetyVerdict.CONFIRM, f"open a local file in the browser: {url[:150]}"
        verdict, reason = self._check_outgoing(url, "the address")
        if verdict == SafetyVerdict.ALLOW and guards.long_url(url):
            return SafetyVerdict.CONFIRM, f"open an unusually long address: {url[:200]}..."
        return verdict, reason

    def _check_search(self, query: str = "", **_) -> tuple[SafetyVerdict, str]:
        return self._check_outgoing(query, "the search")

    def _check_browser_type(self, text: str = "", **_) -> tuple[SafetyVerdict, str]:
        return self._check_outgoing(text, "the text")

    def _is_terminal(self, window: str) -> bool:
        """Is this window (or the front one, for 'any') a console or the Run dialog?"""
        title, cls = window or "", ""
        if title.lower() in ("", "any"):
            title = self._active_window()
        try:
            win = self._find_window(title)
            if win is not None:
                title = win.window_text()
                cls = win.class_name()
        except Exception as e:
            log.debug("window lookup for the safety check failed: %s", e)
        return guards.is_terminal(window, cls) or guards.is_terminal(title, cls)

    def _check_type(self, text: str = "", window: str = "", **_) -> tuple[SafetyVerdict, str]:
        # Text typed into a terminal is a command, so it can't skip the shell checks.
        if self._is_terminal(window):
            verdict, reason = self._check_shell(command=text)
            if verdict == SafetyVerdict.BLOCK and text.strip():
                return verdict, reason
            return SafetyVerdict.CONFIRM, f"type into the terminal '{window}': {text}"
        return SafetyVerdict.ALLOW, ""

    @staticmethod
    def _split_keys(keys: list | str) -> list[str]:
        """['ctrl+s'], 'ctrl+s' and ['Ctrl', 'S'] all mean ['ctrl', 's']."""
        out: list[str] = []
        for key in ([keys] if isinstance(keys, str) else list(keys)):
            key = str(key).lower()
            out += [key] if len(key) <= 1 else [p.strip() for p in key.split("+") if p.strip()]
        return out

    def _check_keys(self, keys: list | str = "", window: str = "", **_) -> tuple[SafetyVerdict, str]:
        keys = self._split_keys(keys)
        verdict, _risk, reason = self.safety.validate({"action": "hotkey", "keys": keys})
        if verdict == SafetyVerdict.ALLOW and self._is_terminal(window):
            return SafetyVerdict.CONFIRM, f"press {'+'.join(keys)} in the terminal '{window}'"
        return verdict, reason

    # ── tool definitions ──────────────────────────────────────────

    def _build(self) -> list[Tool]:
        s = {"type": "string"}
        i = {"type": "integer"}
        b = {"type": "boolean"}
        return [
            # System
            Tool("run_shell",
                 "Run a command in PowerShell (Windows) or sh and return its output. Pass the bare "
                 "command, e.g. Get-ChildItem C:/Users; do not wrap it in 'powershell -Command'. "
                 "Single read-only commands run immediately; others ask the user first.",
                 _params({"command": s, "timeout_seconds": i}, ["command"]),
                 self.run_shell, self._check_shell),
            Tool("open_app", "Open a desktop application by name, e.g. 'notepad', 'calculator', 'spotify'.",
                 _params({"name": s}, ["name"]), self.open_app, self._check_open_app),
            Tool("open_url", "Open a URL or file in the user's default browser/app (not controllable afterwards).",
                 _params({"url": s}, ["url"]), self.open_url, self._check_open_url),
            Tool("get_clipboard", "Read the clipboard text.", _params({}), self.get_clipboard),
            Tool("set_clipboard", "Put text on the clipboard.", _params({"text": s}, ["text"]), self.set_clipboard),
            Tool("wait", "Pause for a few seconds (max 15), e.g. while an app loads.",
                 _params({"seconds": {"type": "number"}}, ["seconds"]), self.wait),
            # Files
            Tool("list_dir", "List files in a folder. Supports glob patterns like '*.pdf'.",
                 _params({"path": s, "pattern": s}), self.list_dir),
            Tool("read_file", "Read a text file.", _params({"path": s, "max_chars": i}, ["path"]), self.read_file, self._check_read),
            Tool("write_file",
                 "Write text to a file. mode is 'overwrite' (default) or 'append'. Creates folders as needed.",
                 _params({"path": s, "content": s, "mode": {"type": "string", "enum": ["overwrite", "append"]}},
                         ["path", "content"]),
                 self.write_file, self._check_write),
            # Web (no browser)
            Tool("web_search", "Search the web. Returns titles, URLs and snippets.",
                 _params({"query": s, "num_results": i}, ["query"]), self.web_search, self._check_search),
            Tool("fetch_url", "Download a web page and return its readable text.",
                 _params({"url": s, "max_chars": i}, ["url"]), self.fetch_url, self._check_fetch),
            # Browser (Selenium-controlled Chrome)
            Tool("browser_open", "Open a URL in the controlled Chrome browser and return the page's elements.",
                 _params({"url": s}, ["url"]), self.browser_open, self._check_browser_open),
            Tool("browser_search", "Google-search in the controlled browser and return the results page.",
                 _params({"query": s}, ["query"]), self.browser_search, self._check_search),
            Tool("browser_read", "Return the current browser page: URL, title, numbered elements and text.",
                 _params({}), self.browser_read),
            Tool("browser_click", "Click an element by its number from the last browser_read/browser_open.",
                 _params({"element_id": i}, ["element_id"]), self.browser_click),
            Tool("browser_type",
                 "Type into the browser. Give element_id to click an input first; submit=true presses Enter.",
                 _params({"text": s, "element_id": i, "submit": b}, ["text"]), self.browser_type,
                 self._check_browser_type),
            Tool("browser_press", "Press a key in the browser (Enter, Tab, Escape, ArrowDown...).",
                 _params({"key": s}, ["key"]), self.browser_press),
            Tool("browser_scroll", "Scroll the browser page 'up' or 'down'.",
                 _params({"direction": {"type": "string", "enum": ["up", "down"]}}, ["direction"]),
                 self.browser_scroll),
            Tool("browser_back", "Go back one page in the browser.", _params({}), self.browser_back),
            # Desktop GUI
            Tool("screen_read",
                 "OCR the active window (or the whole screen with full_screen=true). Returns visible text "
                 "items with screen coordinates you can pass to click.",
                 _params({"full_screen": b}), self.screen_read),
            Tool("look_at_screen", "Ask a vision model a question about what is currently on screen.",
                 _params({"question": s}, ["question"]), self.look_at_screen),
            Tool("click_text", "Find visible text (via OCR, active window first, then whole screen) and click it.",
                 _params({"text": s, "double": b, "occurrence": i}, ["text"]), self.click_text),
            Tool("click", "Click at screen coordinates.",
                 _params({"x": i, "y": i, "button": {"type": "string", "enum": ["left", "right"]}, "double": b},
                         ["x", "y"]),
                 self.click),
            Tool("type_text",
                 "Type text with the keyboard. `window` (part of a window title from list_windows) is "
                 "focused first; typing is refused if that window can't be brought to the front.",
                 _params({"text": s, "window": s}, ["text", "window"]), self.type_text, self._check_type),
            Tool("press_keys",
                 "Press a key or combination, e.g. ['enter'], ['ctrl','s']. `window` is focused first. "
                 "Use window='any' only for system-wide shortcuts such as ['win','d'].",
                 _params({"keys": {"type": "array", "items": s}, "window": s}, ["keys", "window"]),
                 self.press_keys, self._check_keys),
            Tool("list_windows", "List open windows (titles). Use instead of alt-tab.",
                 _params({}), self.list_windows),
            Tool("focus_window", "Bring a window to the front by part of its title.",
                 _params({"window": s}, ["window"]), self.focus_window),
            Tool("window_controls",
                 "List a window's buttons, menus, text fields and their text via Windows UI Automation "
                 "(fast and exact). Returns numbered controls for click_control. `filter` matches a "
                 "control's text or its type (e.g. 'ListItem', 'Button', 'Edit').",
                 _params({"window": s, "filter": s}, ["window"]), self.window_controls),
            Tool("click_control",
                 "Click/press a control in a window, by number from window_controls or by its name. "
                 "To press several in a row (a keypad, a menu path), pass `sequence`: a list of "
                 "control names, e.g. ['One','Two','Multiply by','Five','Equals'].",
                 _params({"window": s, "control_id": i, "name": s,
                          "sequence": {"type": "array", "items": s}}, ["window"]),
                 self.click_control, self._check_click),
            Tool("set_text",
                 "Put text into ONE specific text field of a window (by number from window_controls, or "
                 "by its name/label), replacing what it holds, and verify it. Use this for forms and "
                 "fields; use type_text only for free typing where the cursor already is. "
                 "submit=true presses Enter afterwards.",
                 _params({"window": s, "text": s, "control_id": i, "name": s, "submit": b},
                         ["window", "text"]), self.set_text, self._check_type),
            Tool("scroll",
                 "Scroll a desktop window (or one of its controls, by number from window_controls) "
                 "with the mouse wheel. amount = notches (default 5).",
                 _params({"window": s, "direction": {"type": "string", "enum": ["up", "down", "left", "right"]},
                          "amount": i, "control_id": i}, ["window", "direction"]), self.scroll),
            Tool("window_action",
                 "Close, minimize, maximize or restore a window. Closing asks the user first; if the app "
                 "then asks to save, handle that dialog with window_controls.",
                 _params({"window": s, "action": {"type": "string",
                                                  "enum": ["close", "minimize", "maximize", "restore"]}},
                         ["window", "action"]), self.window_action, self._check_window_action),
            Tool("wait_for",
                 "Wait until a window appears (optionally containing a control whose text includes "
                 "`text`), or with gone=true until it disappears. Use after actions that open dialogs "
                 "or load slowly, instead of fixed waits. timeout in seconds (max 60).",
                 _params({"window": s, "text": s, "timeout": {"type": "number"}, "gone": b}, ["window"]),
                 self.wait_for),
            Tool("drag",
                 "Drag with the mouse from one screen point to another (drag-and-drop, selecting, "
                 "sliders). Get coordinates from window_controls or screen_read.",
                 _params({"from_x": i, "from_y": i, "to_x": i, "to_y": i, "window": s,
                          "button": {"type": "string", "enum": ["left", "right"]}},
                         ["from_x", "from_y", "to_x", "to_y"]), self.drag),
            # Microsoft Office (COM: direct and exact, no clicking)
            Tool("excel_read",
                 "Read cells from Excel: a range like 'A1:D20' (default: the used range) of a sheet "
                 "(default: active) in the workbook at `path` (default: the active workbook). "
                 "Prefer this over clicking in Excel.",
                 _params({"range": s, "sheet": s, "path": s, "max_rows": i}),
                 lambda **kw: self.office.excel_read(**kw)),
            Tool("excel_write",
                 "Write values to Excel starting at `cell` (e.g. 'B2'). `values` is a list of rows, e.g. "
                 "[['Name','Total'],['Ann','=SUM(C2:C9)']]; strings starting with '=' are formulas. "
                 "Opens/creates the workbook at `path` (default: active, or a new one). save=true saves.",
                 _params({"cell": s, "values": {"type": "array", "items": {"type": "array", "items": {}}},
                          "sheet": s, "path": s, "save": b}, ["cell", "values"]),
                 lambda **kw: self.office.excel_write(**kw), self._check_office_save),
            Tool("word_read",
                 "Read the text of a Word document at `path` (default: the active document).",
                 _params({"path": s, "max_chars": i}), lambda **kw: self.office.word_read(**kw)),
            Tool("word_write",
                 "Write text into Word: mode 'append' (default) adds to the end, 'replace' replaces "
                 "everything. Opens/creates the document at `path` (default: active, or a new one). "
                 "save=true saves.",
                 _params({"text": s, "mode": {"type": "string", "enum": ["append", "replace"]},
                          "path": s, "save": b}, ["text"]),
                 lambda **kw: self.office.word_write(**kw), self._check_word_write),
        ]

    def _check_office_save(self, **kw) -> tuple[SafetyVerdict, str]:
        from automation.office_tools import OfficeTools
        return OfficeTools.check_save(**kw)

    def _check_word_write(self, mode: str = "append", path: str = "", save: bool = False,
                          **_) -> tuple[SafetyVerdict, str]:
        from automation.office_tools import OfficeTools
        if mode == "replace" and path and not os.path.exists(os.path.abspath(os.path.expanduser(path))):
            return OfficeTools.check_save(path=path, save=save)    # a new file: nothing to lose
        return OfficeTools.check_word_write(mode=mode, path=path, save=save)

    # ── system ────────────────────────────────────────────────────

    def run_shell(self, command: str, timeout_seconds: int = SHELL_TIMEOUT) -> str:
        command = _unwrap_shell(command)
        if guards.reads_secrets(command):
            self._saw_secrets = True
        timeout = max(1, min(int(timeout_seconds or SHELL_TIMEOUT), 300))
        if os.name == "nt":
            argv = ["powershell", "-NoProfile", "-NonInteractive", "-Command", command]
        else:
            argv = ["/bin/sh", "-c", command]
        try:
            res = subprocess.run(argv, capture_output=True, text=True, timeout=timeout,
                                 encoding="utf-8", errors="replace")
        except subprocess.TimeoutExpired:
            return f"ERROR: command timed out after {timeout}s"
        out = (res.stdout or "").strip()
        err = (res.stderr or "").strip()
        parts = [f"exit code {res.returncode}"]
        if out:
            parts.append(f"stdout:\n{out}")
        if err:
            parts.append(f"stderr:\n{err}")
        return "\n".join(parts)

    # Common names that don't match an installed .exe or shortcut.
    _APP_ALIASES = {
        "calculator": "calc.exe", "calc": "calc.exe",
        "settings": "ms-settings:", "windows settings": "ms-settings:",
        "paint": "mspaint.exe", "file explorer": "explorer.exe", "explorer": "explorer.exe",
        "task manager": "taskmgr.exe", "command prompt": "cmd.exe", "cmd": "cmd.exe",
        "microsoft store": "ms-windows-store:", "store": "ms-windows-store:",
        "clock": "ms-clock:", "alarms": "ms-clock:", "camera": "microsoft.windows.camera:",
    }

    def _start_apps(self) -> list[tuple[str, str]]:
        """(name, AppID) of every app in the Start menu, Store apps included. Cached."""
        if getattr(self, "_start_apps_cache", None) is None:
            self._start_apps_cache = []
            try:
                res = subprocess.run(
                    ["powershell", "-NoProfile", "-Command",
                     "Get-StartApps | ForEach-Object { $_.Name + [char]9 + $_.AppID }"],
                    capture_output=True, text=True, timeout=20)
                for line in res.stdout.splitlines():
                    if "\t" in line:
                        app_name, app_id = line.split("\t", 1)
                        self._start_apps_cache.append((app_name.strip(), app_id.strip()))
            except Exception as e:
                log.debug("Get-StartApps failed: %s", e)
        return self._start_apps_cache

    def _find_start_app(self, name: str) -> str | None:
        want = name.lower().removesuffix(".exe").strip()
        apps = self._start_apps()
        for test in (lambda n: n == want, lambda n: n.startswith(want), lambda n: want in n):
            hits = [app_id for app_name, app_id in apps if test(app_name.lower())]
            if hits:
                return hits[0]
        return None

    def open_app(self, name: str) -> str:
        """Launch an app directly, then wait for its window and focus it."""
        name = (name or "").strip()
        if not name:
            return "ERROR: empty app name"
        self._warm_ocr()
        before = set(self._window_titles())
        launched = False
        if os.name == "nt":
            from action.app_control import AppController
            target = self._APP_ALIASES.get(name.lower())
            if target is None:
                target = AppController()._resolve_windows_app(name)
                if target == name and not os.path.exists(name):
                    # Nothing on disk by that name: Store apps live in shell:AppsFolder.
                    app_id = self._find_start_app(name)
                    if app_id:
                        target = f"shell:AppsFolder\\{app_id}"
            try:
                os.startfile(target)          # shortcut, .exe path, URI or registered alias
                launched = True
            except OSError:
                quoted = "'" + re.sub("(['\u2018-\u201b])", r"\1\1", name) + "'"    # one literal, not code
                res = subprocess.run(["powershell", "-NoProfile", "-Command", f"Start-Process -FilePath {quoted}"],
                                     capture_output=True, text=True, timeout=20)
                launched = res.returncode == 0
            if not launched:                  # last resort: Start-menu search (slow)
                result = AppController().open_app(name)
                if not result.startswith("SUCCESS"):
                    return f"ERROR: could not open '{name}': {result}"
                launched = True
        else:
            subprocess.Popen([name])
            launched = True

        title = self._wait_for_window(name, before, timeout=12)
        if title:
            return f"Opened '{name}'. Active window: {title}"
        return (f"Launched '{name}' but no new window appeared within 12s. "
                f"Active window: {self._active_window()}")

    def _window_titles(self) -> list[str]:
        try:
            import pygetwindow as gw
            return [t for t in gw.getAllTitles() if t.strip()]
        except Exception:
            return []

    def _wait_for_window(self, name: str, before: set[str], timeout: float) -> str | None:
        key = name.lower().removesuffix(".exe")
        deadline = time.time() + timeout
        while time.time() < deadline:
            time.sleep(0.5)
            titles = self._window_titles()
            new = [t for t in titles if t not in before]
            named = [t for t in titles if key in t.lower()]
            pick = next((t for t in new if key in t.lower()), None) or (new[0] if new else None) \
                or (named[0] if named else None)
            if pick:
                self._last_opened_title = pick
                ok, msg = self._focus(pick)
                return msg if ok else f"{pick} (but it could not be brought to the front: {msg})"
        return None

    def open_url(self, url: str) -> str:
        if not re.match(r"^[a-z]+:", url) and not os.path.exists(os.path.expanduser(url)):
            url = "https://" + url
        webbrowser.open(url)
        return f"Opened {url}"

    def get_clipboard(self) -> str:
        import pyperclip
        return pyperclip.paste() or "(clipboard is empty)"

    def set_clipboard(self, text: str) -> str:
        import pyperclip
        pyperclip.copy(text)
        return f"Copied {len(text)} characters to the clipboard"

    def wait(self, seconds: float) -> str:
        seconds = max(0.0, min(float(seconds), 15.0))
        time.sleep(seconds)
        return f"Waited {seconds:g}s"

    # ── files ─────────────────────────────────────────────────────

    def list_dir(self, path: str = ".", pattern: str = "*") -> str:
        base = os.path.abspath(os.path.expanduser(path or "."))
        if not os.path.isdir(base):
            return f"ERROR: not a folder: {base}"
        entries = sorted(glob.glob(os.path.join(base, pattern or "*")))
        lines = [f"{base} ({len(entries)} entries)"]
        for p in entries[:200]:
            if os.path.isdir(p):
                lines.append(f"  [dir]  {os.path.basename(p)}")
            else:
                lines.append(f"  {os.path.getsize(p):>10,}  {os.path.basename(p)}")
        if len(entries) > 200:
            lines.append(f"  ... {len(entries) - 200} more")
        return "\n".join(lines)

    def read_file(self, path: str, max_chars: int = 8000) -> str:
        full = os.path.abspath(os.path.expanduser(path))
        if guards.sensitive_path(path):
            self._saw_secrets = True
        with open(full, "r", encoding="utf-8", errors="replace") as f:
            text = f.read()
        return _truncate(text, max(100, min(int(max_chars or 8000), 20000)))

    def write_file(self, path: str, content: str, mode: str = "overwrite") -> str:
        full = os.path.abspath(os.path.expanduser(path))
        os.makedirs(os.path.dirname(full) or ".", exist_ok=True)
        with open(full, "a" if mode == "append" else "w", encoding="utf-8") as f:
            f.write(content)
        return f"Wrote {len(content)} characters to {full}"

    # ── web without a browser ─────────────────────────────────────

    def web_search(self, query: str, num_results: int = 6) -> str:
        n = max(1, min(int(num_results or 6), 10))
        lines: list[str] = []
        try:
            from googlesearch import search
            for r in search(query, num_results=n, advanced=True):
                lines.append(f"- {r.title}\n  {r.url}\n  {(r.description or '')[:200]}")
        except Exception as e:
            log.debug("googlesearch failed: %s", e)
        if not lines:
            lines = self._duckduckgo(query, n)
        return "\n".join(lines) if lines else "No results found."

    def _duckduckgo(self, query: str, n: int) -> list[str]:
        import requests
        from bs4 import BeautifulSoup
        resp = requests.post("https://html.duckduckgo.com/html/", data={"q": query},
                             headers={"User-Agent": "Mozilla/5.0"}, timeout=15)
        soup = BeautifulSoup(resp.text, "html.parser")
        out = []
        for res in soup.select(".result")[:n]:
            a = res.select_one(".result__a")
            snip = res.select_one(".result__snippet")
            if a:
                out.append(f"- {a.get_text(strip=True)}\n  {a.get('href', '')}\n  "
                           f"{snip.get_text(strip=True)[:200] if snip else ''}")
        return out

    def fetch_url(self, url: str, max_chars: int = 6000) -> str:
        import requests
        from bs4 import BeautifulSoup
        if not url.startswith("http"):
            url = "https://" + url
        resp = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=20)
        ctype = resp.headers.get("content-type", "")
        limit = max(500, min(int(max_chars or 6000), HARD_RESULT_CHARS))
        if "json" in ctype:
            try:
                import json
                data = resp.json()
                if isinstance(data, dict):  # drop bulky nested lists (e.g. PyPI "releases")
                    data = {k: v for k, v in data.items() if len(json.dumps(v, default=str)) < 4000}
                return _truncate(f"[{resp.status_code} JSON]\n{json.dumps(data, indent=1, default=str)}", limit)
            except ValueError:
                pass
        if "html" not in ctype:
            return _truncate(f"[{resp.status_code} {ctype}]\n{resp.text}", limit)
        soup = BeautifulSoup(resp.text, "html.parser")
        for tag in soup(["script", "style", "nav", "footer", "header", "noscript", "svg"]):
            tag.decompose()
        title = soup.title.get_text(strip=True) if soup.title else ""
        text = re.sub(r"\n\s*\n+", "\n\n", soup.get_text("\n", strip=True))
        return _truncate(f"[{resp.status_code}] {title}\n\n{text}", limit)

    # ── browser ───────────────────────────────────────────────────

    @property
    def browser(self):
        if self._browser is None or not self._browser.is_running:
            from automation.browser_control import BrowserController
            self._browser = BrowserController()
            self._browser.start_browser()
        return self._browser

    def _browser_state(self, with_text: bool = False) -> str:
        br = self.browser
        time.sleep(0.5)
        self._browser_elements = br.get_page_elements(max_elements=40)
        lines = [f"URL: {br.get_current_url()}", f"Title: {br.get_page_title()}", "Elements:"]
        for idx, el in enumerate(self._browser_elements):
            href = f" -> {el['href'][:80]}" if el.get("href") and el["type"] == "link" else ""
            lines.append(f"  [{idx}] {el['type']}: {el['text'][:80]}{href}")
        if with_text:
            lines.append("Page text:\n" + br.get_page_text(max_chars=1500))
        return "\n".join(lines)

    def _browser_element(self, element_id: int):
        """The live DOM element tagged by the last browser_read, or None."""
        from selenium.webdriver.common.by import By
        self.browser.bring_to_front()
        if not self._browser_elements:
            self._browser_state()
        found = self.browser.driver.find_elements(By.CSS_SELECTOR, f'[data-agent-id="{int(element_id)}"]')
        return found[0] if found else None

    def browser_open(self, url: str) -> str:
        self.browser.navigate(url)
        return self._browser_state(with_text=True)

    def browser_search(self, query: str) -> str:
        self.browser.search(query)
        return self._browser_state()

    def browser_read(self) -> str:
        return self._browser_state(with_text=True)

    def browser_click(self, element_id: int) -> str:
        el = self._browser_element(element_id)
        if el is None:
            return f"ERROR: no element [{element_id}] on the current page; call browser_read"
        label = (el.text or el.get_attribute("aria-label") or "")[:60]
        try:
            self.browser.driver.execute_script("arguments[0].scrollIntoView({block: 'center'});", el)
            el.click()
        except Exception:
            self.browser.driver.execute_script("arguments[0].click();", el)  # covered/odd elements
        time.sleep(1.5)
        return f'Clicked [{element_id}] "{label}"\n' + self._browser_state()

    _BROWSER_KEYS = {
        "enter": "RETURN", "return": "RETURN", "tab": "TAB", "escape": "ESCAPE", "esc": "ESCAPE",
        "backspace": "BACKSPACE", "delete": "DELETE", "space": "SPACE",
        "arrowdown": "ARROW_DOWN", "down": "ARROW_DOWN", "arrowup": "ARROW_UP", "up": "ARROW_UP",
        "arrowleft": "ARROW_LEFT", "left": "ARROW_LEFT", "arrowright": "ARROW_RIGHT", "right": "ARROW_RIGHT",
        "pagedown": "PAGE_DOWN", "pageup": "PAGE_UP", "home": "HOME", "end": "END",
    }

    def _type_into(self, el, text: str) -> None:
        """send_keys, then fall back to setting the value if keystrokes were dropped."""
        el.send_keys(text)
        if text and text not in (el.get_attribute("value") or el.text or ""):
            self.browser.driver.execute_script(_JS_SET_VALUE, el, text)
            log.info("browser_type: keystrokes dropped, set value via JS")

    def _press_enter(self, el) -> None:
        from selenium.webdriver.common.keys import Keys
        driver = self.browser.driver
        url_before = driver.current_url
        el.send_keys(Keys.RETURN)
        time.sleep(1.5)
        if driver.current_url == url_before:
            driver.execute_script(_JS_SUBMIT, el)
            time.sleep(1.0)

    def browser_type(self, text: str, element_id: int | None = None, submit: bool = False) -> str:
        if element_id is not None:
            el = self._browser_element(element_id)
            if el is None:
                return f"ERROR: no element [{element_id}] on the current page; call browser_read"
            try:
                self.browser.driver.execute_script("arguments[0].scrollIntoView({block: 'center'});", el)
                el.click()
                el.clear()
            except Exception:
                pass  # some fields can't be clicked/cleared; typing may still work
        else:
            self.browser.bring_to_front()
            el = self.browser.driver.switch_to.active_element
        try:
            self._type_into(el, text)
            if submit:
                self._press_enter(el)
        except Exception as e:
            return f"ERROR: could not type into that element: {type(e).__name__}"
        if submit:
            return f"Typed and submitted.\n{self._browser_state()}"
        return f"Typed {len(text)} characters."

    def browser_press(self, key: str) -> str:
        from selenium.webdriver.common.keys import Keys
        name = self._BROWSER_KEYS.get((key or "").lower().replace(" ", "").replace("_", ""))
        if name is None:
            return f"ERROR: unknown key '{key}'. Use one of: " + ", ".join(sorted(set(self._BROWSER_KEYS)))
        self.browser.bring_to_front()
        el = self.browser.driver.switch_to.active_element
        if name == "RETURN":
            self._press_enter(el)
        else:
            el.send_keys(getattr(Keys, name))
            time.sleep(0.5)
        return f"Pressed {key}.\n{self._browser_state()}"

    def browser_scroll(self, direction: str = "down") -> str:
        self.browser.scroll_page(direction)
        return self._browser_state(with_text=True)

    def browser_back(self) -> str:
        self.browser.go_back()
        return self._browser_state()

    # ── desktop GUI ───────────────────────────────────────────────

    def _active_window(self) -> str:
        try:
            import pygetwindow as gw
            win = gw.getActiveWindow()
            return win.title if win else "(unknown)"
        except Exception:
            return "(unknown)"

    # Windows UI Automation (pywinauto) ─────────────────────────

    def _desktop(self):
        from pywinauto import Desktop
        return Desktop(backend="uia")

    def _find_window(self, title: str):
        """Best match for part of a window title, or None."""
        want = (title or "").lower().strip()
        if not want:
            return None
        wins = self._all_windows()
        exact = [w for w in wins if w.window_text().lower() == want]
        part = [w for w in wins if want in w.window_text().lower()]
        if not exact:
            # Prefer the front window, then the window the agent opened last.
            front = self._foreground_handle()
            last = getattr(self, "_last_opened_title", "")
            part.sort(key=lambda w: (w.handle != front, w.window_text() != last))
        found = (exact or part or [None])[0]
        seen = self.__dict__.setdefault("_title_handles", {})
        if found is not None:
            seen[want] = found.handle
            return found
        # Apps rename their windows ("Untitled - Notepad" becomes "eggs - Notepad"
        # after typing): keep following the window this name referred to before.
        handle = seen.get(want)
        return next((w for w in wins if w.handle == handle), None) if handle else None

    def _all_windows(self) -> list:
        """Titled windows, front to back, including dialogs.

        UI Automation lists a dialog such as 'Save as' as a child of the window
        that owns it, not as a top-level window, so dialogs are added through
        their Win32 handles (the same windows list_windows shows).
        """
        desktop = self._desktop()
        wins = [w for w in desktop.windows() if w.window_text().strip()]
        seen = {w.handle for w in wins}
        try:
            import pygetwindow as gw
            handles = [w._hWnd for w in gw.getAllWindows() if w.title.strip()]
        except Exception:
            handles = []
        for h in handles:
            if h in seen:
                continue
            try:
                wins.insert(0, desktop.window(handle=h).wrapper_object())   # dialogs sit in front
                seen.add(h)
            except Exception:
                continue
        return wins

    def _focus(self, title: str) -> tuple[bool, str]:
        """Focus a window and verify it is really in front. Returns (ok, message)."""
        win = self._find_window(title)
        if win is None:
            open_titles = ", ".join(f"'{t}'" for t in self._window_titles()[:15])
            return False, f"no window matching '{title}'. Open windows: {open_titles}"
        for _ in range(3):
            try:
                if win.is_minimized():
                    win.restore()
                win.set_focus()
            except Exception as e:
                log.debug("set_focus failed: %s", e)
            time.sleep(0.3)
            if self._foreground_handle() == win.handle:
                return True, win.window_text()
        return False, (f"could not bring '{win.window_text()}' to the front "
                       f"(active window is '{self._active_window()}')")

    @staticmethod
    def _foreground_handle() -> int:
        try:
            import ctypes
            return ctypes.windll.user32.GetForegroundWindow()
        except Exception:
            return 0

    def list_windows(self) -> str:
        titles = self._window_titles()
        active = self._active_window()
        return "\n".join(f"{'* ' if t == active else '  '}{t}" for t in titles) + "\n(* = active)"

    def focus_window(self, window: str) -> str:
        ok, msg = self._focus(window)
        return f"Focused '{msg}'" if ok else f"ERROR: {msg}"

    _INTERESTING = {"Button", "MenuItem", "Edit", "Document", "TabItem", "ListItem", "Hyperlink",
                    "CheckBox", "RadioButton", "ComboBox", "Text", "TreeItem", "SplitButton", "DataItem"}

    def window_controls(self, window: str, filter: str = "") -> str:
        win = self._find_window(window)
        if win is None:
            return f"ERROR: no window matching '{window}'"
        want = (filter or "").lower()
        # Numbers stay the same with or without a filter: every readable control
        # is numbered, and the filter only decides which ones are printed.
        self._controls = []
        self._controls_window = win.window_text()
        lines = [f"Window: {win.window_text()}"]
        shown = 0
        for c in win.descendants():
            try:
                ctype = c.element_info.control_type
                if ctype not in self._INTERESTING or not c.is_visible():
                    continue
                if ctype == "Edit":
                    # Cells of a file list/table (name, date, type of every row) are
                    # noise; the row itself is listed as a ListItem/DataItem.
                    try:
                        if c.parent().element_info.control_type in ("ListItem", "DataItem"):
                            continue
                    except Exception:
                        pass
                name = c.window_text().strip()
                value = ""
                if ctype in ("Edit", "Document", "ComboBox"):
                    try:
                        value = c.iface_value.CurrentValue or ""
                    except Exception:
                        value = ""
                    if not value and ctype == "Document":
                        value = name
                if not name and not value:
                    continue
                idx = len(self._controls)
                self._controls.append(c)
                if len(self._controls) >= 800:
                    break
                if want and want not in name.lower() and want not in value.lower() \
                        and want != ctype.lower():
                    continue
                if shown >= 150:
                    continue
                shown += 1
                r = c.rectangle()
                val = f" = {value[:300]!r}" if value and value != name else ""
                lines.append(f"  [{idx}] {ctype}: {name[:80]!r}{val} @({r.mid_point().x}, {r.mid_point().y})")
            except Exception:
                continue
        if shown >= 150:
            lines.append("  ... (more controls; pass a filter to see them)")
        if len(lines) == 1:
            lines.append("  (no matching controls)" if want and self._controls
                         else "  (no readable controls; try screen_read for OCR)")
        return "\n".join(lines)

    def _resolve_control(self, window: str, control_id: int | None = None, name: str = "",
                         types: set[str] | None = None):
        """A control by number from the last window_controls, or by (part of) its name."""
        types = types or self._INTERESTING
        if control_id is not None and getattr(self, "_controls", None) \
                and window.lower() in self._controls_window.lower() and 0 <= int(control_id) < len(self._controls):
            return self._controls[int(control_id)]
        if name:
            win = self._find_window(window)
            if win is None:
                return None
            want = name.lower()
            cands = [c for c in win.descendants()
                     if c.element_info.control_type in types and want in c.window_text().lower()]
            cands.sort(key=lambda c: (c.window_text().lower() != want, len(c.window_text())))
            return cands[0] if cands else None
        return None

    def click_control(self, window: str, control_id: int | None = None, name: str = "",
                      sequence: list | None = None) -> str:
        if sequence:
            return self._click_sequence(window, sequence)
        ok, msg = self._focus(window)
        if not ok:
            return f"ERROR: {msg}"
        ctrl = self._resolve_control(window, control_id, name)
        if ctrl is None:
            return "ERROR: control not found; call window_controls first"
        label = ctrl.window_text()[:60]
        ctype = ctrl.element_info.control_type        # read before the click may close it
        try:
            ctrl.invoke()
        except Exception:
            ctrl.click_input()
        time.sleep(0.5)
        return f"Clicked {ctype} '{label}'. Active window: {self._active_window()}"

    def _click_sequence(self, window: str, sequence: list) -> str:
        """Click several controls in order (keypads, menu paths); stop at the first miss."""
        done = []
        for item in sequence[:40]:
            if isinstance(item, int):
                result = self.click_control(window, control_id=item)
            else:
                result = self.click_control(window, name=str(item))
            if result.startswith("ERROR"):
                return (f"ERROR: clicked {len(done)} of {len(sequence)} ({', '.join(done) or 'none'}), "
                        f"then {item!r} failed: {result}")
            done.append(str(item))
        return f"Clicked in order: {', '.join(done)}. Active window: {self._active_window()}"

    _TEXT_TYPES = {"Edit", "Document", "ComboBox"}

    @staticmethod
    def _control_value(ctrl) -> str | None:
        try:
            return ctrl.iface_value.CurrentValue or ""
        except Exception:
            return None

    def set_text(self, window: str, text: str, control_id: int | None = None, name: str = "",
                 submit: bool = False) -> str:
        """Put text into one specific field, replacing what it holds, and check it took."""
        import pyautogui as pag
        ok, msg = self._focus(window)
        if not ok:
            return f"ERROR: nothing typed: {msg}"
        ctrl = self._resolve_control(window, control_id, name, self._TEXT_TYPES)
        if ctrl is None:
            return "ERROR: text field not found; call window_controls and pass its number as control_id"
        label = ctrl.window_text()[:60] or ctrl.element_info.control_type
        method = "value"
        try:
            ctrl.set_edit_text(text)              # UI Automation ValuePattern: exact, no keystrokes
        except Exception:
            method = "keyboard"
            try:
                ctrl.set_focus()
            except Exception:
                ctrl.click_input()
            pag.hotkey("ctrl", "a")
            self._type(text)
        if submit:
            pag.press("enter")
        time.sleep(0.3)
        value = self._control_value(ctrl)
        if value is None:
            check = "(could not read the field back to check)"
        elif value.strip() == text.strip() or submit:
            check = "verified"
        else:
            check = f"WARNING: the field now holds {value[:200]!r}"
        return f"Set '{label}' via {method}{' and pressed Enter' if submit else ''}: {check}"

    def scroll(self, window: str, direction: str = "down", amount: int = 5,
               control_id: int | None = None) -> str:
        """Scroll a window (or one control in it) with the mouse wheel."""
        from pywinauto import mouse
        ok, msg = self._focus(window)
        if not ok:
            return f"ERROR: {msg}"
        target = self._resolve_control(window, control_id) if control_id is not None else None
        target = target or self._find_window(window)
        mid = target.rectangle().mid_point()
        notches = max(1, min(int(amount or 5), 30))
        direction = (direction or "down").lower()
        if direction in ("up", "down"):
            mouse.scroll(coords=(mid.x, mid.y), wheel_dist=notches if direction == "up" else -notches)
        elif direction in ("left", "right"):
            import pyautogui as pag
            pag.moveTo(mid.x, mid.y)
            with pag.hold("shift"):                # shift+wheel scrolls sideways in most apps
                mouse.scroll(coords=(mid.x, mid.y), wheel_dist=notches if direction == "left" else -notches)
        else:
            return "ERROR: direction must be up, down, left or right"
        time.sleep(0.3)
        return (f"Scrolled {direction} {notches} notches in '{self._active_window()}'. "
                "Call window_controls or screen_read to see what is visible now.")

    _QUIT_WORDS = ("exit", "quit", "close all", "close window", "exit all")

    def _check_click(self, window: str = "", control_id: int | None = None, name: str = "",
                     sequence: list | None = None, **_) -> tuple[SafetyVerdict, str]:
        """Menu items like File > Exit can quit every window of an app (Windows 11
        Notepad closes all its windows, unsaved ones included), so they ask first."""
        labels = [str(x) for x in (sequence or [])] + ([name] if name else [])
        if control_id is not None and getattr(self, "_controls", None):
            try:
                labels.append(self._controls[int(control_id)].window_text())
            except Exception:
                pass
        for label in labels:
            if label.strip().lower().replace("&", "") in self._QUIT_WORDS:
                return SafetyVerdict.CONFIRM, (f"click '{label}' in '{window}': this can quit the whole app "
                                               "and close the user's other windows; window_action close "
                                               "closes just one window")
        return SafetyVerdict.ALLOW, ""

    def _check_window_action(self, window: str = "", action: str = "", **_) -> tuple[SafetyVerdict, str]:
        if (action or "").lower() == "close":
            return SafetyVerdict.CONFIRM, f"close the window '{window}' (unsaved work may be lost)"
        return SafetyVerdict.ALLOW, ""

    def window_action(self, window: str, action: str) -> str:
        """close / minimize / maximize / restore a window (no hotkeys needed)."""
        win = self._find_window(window)
        if win is None:
            return f"ERROR: no window matching '{window}'"
        title = win.window_text()
        action = (action or "").lower()
        before = set(self._window_titles())
        if action == "close":
            win.close()
        elif action == "minimize":
            win.minimize()
        elif action == "maximize":
            win.maximize()
        elif action == "restore":
            win.restore()
        else:
            return "ERROR: action must be close, minimize, maximize or restore"
        time.sleep(0.8)
        result = f"{action.capitalize()}d '{title}'. Active window: {self._active_window()}"
        if action == "close":
            new = [t for t in self._window_titles() if t not in before]
            if title in self._window_titles():
                result += (". The window is still open; it may be asking to save "
                           "(call window_controls on it)")
            elif new:
                result += f". New window appeared: {new[0]!r}"
        return result

    def wait_for(self, window: str, text: str = "", timeout: float = 10, gone: bool = False) -> str:
        """Wait until a window (optionally containing a control with `text`) appears or goes away."""
        timeout = max(0.5, min(float(timeout or 10), 60))
        want = (text or "").lower()
        deadline = time.time() + timeout
        while True:
            win = self._find_window(window)
            present = win is not None
            if present and want:
                try:
                    present = any(want in c.window_text().lower() for c in win.descendants())
                except Exception:
                    present = False
            if present != bool(gone):
                what = f"'{text}' in '{window}'" if want else f"window '{window}'"
                state = "is gone" if gone else f"appeared ({win.window_text()!r})"
                return f"{what} {state}"
            if time.time() >= deadline:
                break
            time.sleep(0.5)
        what = f"'{text}' in '{window}'" if want else f"window '{window}'"
        return (f"ERROR: timed out after {timeout:.0f}s: {what} "
                f"{'is still there' if gone else 'did not appear'}. Open windows: "
                + ", ".join(f"'{t}'" for t in self._window_titles()[:12]))

    def drag(self, from_x: int, from_y: int, to_x: int, to_y: int, window: str = "",
             button: str = "left") -> str:
        """Press at one point, move to another and release (drag-and-drop, selections, sliders)."""
        import pyautogui as pag
        if window:
            ok, msg = self._focus(window)
            if not ok:
                return f"ERROR: {msg}"
        pag.moveTo(int(from_x), int(from_y))
        pag.dragTo(int(to_x), int(to_y), duration=0.6, button=button or "left")
        time.sleep(0.4)
        return f"Dragged ({from_x}, {from_y}) -> ({to_x}, {to_y}). Active window: {self._active_window()}"

    def _warm_ocr(self) -> None:
        """Start loading EasyOCR in the background (takes ~10s the first time)."""
        if self._ocr is not None or getattr(self, "_ocr_thread", None) is not None:
            return
        import threading

        def load():
            try:
                import easyocr
                self._ocr = easyocr.Reader(["en"], verbose=False)
            except Exception as e:
                log.warning("EasyOCR failed to load: %s", e)

        self._ocr_thread = threading.Thread(target=load, daemon=True)
        self._ocr_thread.start()

    def _get_ocr(self):
        self._warm_ocr()
        self._ocr_thread.join()
        if self._ocr is None:
            raise RuntimeError("EasyOCR is not available")
        return self._ocr

    def _active_region(self) -> tuple[int, int, int, int] | None:
        """(left, top, width, height) of the active window, clipped to the screen."""
        try:
            import pygetwindow as gw
            import pyautogui as pag
            win = gw.getActiveWindow()
            if not win or win.width < 50 or win.height < 50:
                return None
            sw, sh = pag.size()
            left, top = max(0, win.left), max(0, win.top)
            right, bottom = min(sw, win.left + win.width), min(sh, win.top + win.height)
            if right - left < 50 or bottom - top < 50:
                return None
            return left, top, right - left, bottom - top
        except Exception:
            return None

    def _ocr_screen(self, full_screen: bool = True) -> list[tuple[str, int, int, float]]:
        import numpy as np
        import pyautogui as pag
        reader = self._get_ocr()
        region = None if full_screen else self._active_region()
        img = np.array(pag.screenshot(region=region) if region else pag.screenshot())
        ox, oy = (region[0], region[1]) if region else (0, 0)
        items = []
        for box, text, conf in reader.readtext(img):
            xs = [p[0] for p in box]
            ys = [p[1] for p in box]
            items.append((text, ox + int(sum(xs) / 4), oy + int(sum(ys) / 4), float(conf)))
        items.sort(key=lambda t: (t[2] // 15, t[1]))  # rows, then left-to-right
        return items

    def screen_read(self, full_screen: bool = False) -> str:
        items = self._ocr_screen(full_screen=bool(full_screen))
        scope = "whole screen" if full_screen or not self._active_region() else "active window"
        lines = [f"Active window: {self._active_window()}", f"{len(items)} text items in {scope} (x, y):"]
        for text, x, y, conf in items[:120]:
            if conf >= 0.3:
                lines.append(f"  ({x}, {y}) {text}")
        return "\n".join(lines)

    def click_text(self, text: str, double: bool = False, occurrence: int = 1) -> str:
        import pyautogui as pag
        want = text.lower().strip()
        items = self._ocr_screen(full_screen=False)
        if not any(want in t.lower() for t, *_ in items):
            items = self._ocr_screen(full_screen=True)
        scored = []
        for t, x, y, conf in items:
            low = t.lower().strip()
            if want == low:
                score = 1.0
            elif want in low:
                score = 0.9 - 0.001 * len(low)
            else:
                score = difflib.SequenceMatcher(None, want, low).ratio() * 0.8
            scored.append((score, t, x, y))
        matches = sorted((m for m in scored if m[0] >= 0.6), key=lambda m: (-m[0], m[3], m[2]))
        if not matches:
            close = sorted(scored, reverse=True)[:5]
            return f"ERROR: '{text}' not found on screen. Closest: " + ", ".join(f"'{m[1]}'" for m in close)
        idx = max(0, min(int(occurrence or 1) - 1, len(matches) - 1))
        _score, found, x, y = matches[idx]
        pag.click(x, y, clicks=2 if double else 1)
        time.sleep(0.5)
        return f"Clicked '{found}' at ({x}, {y}). Active window: {self._active_window()}"

    def click(self, x: int, y: int, button: str = "left", double: bool = False) -> str:
        import pyautogui as pag
        pag.click(int(x), int(y), clicks=2 if double else 1, button=button or "left")
        time.sleep(0.4)
        return f"Clicked ({x}, {y}). Active window: {self._active_window()}"

    @staticmethod
    def _type(text: str) -> str:
        """Enter text at the cursor. Pasting is used because fast keystrokes get
        dropped by some apps (Windows 11 Notepad typed 'milk' as 'mlk'); the
        user's clipboard is put back afterwards. Falls back to slow typing."""
        import pyautogui as pag
        try:
            import pyperclip
            saved = pyperclip.paste()
            pyperclip.copy(text)
            pag.hotkey("ctrl", "v")
            time.sleep(0.3)                   # let the app read the clipboard first
            pyperclip.copy(saved)
            return "pasted"
        except Exception:
            if not text.isascii():
                raise
            pag.write(text, interval=0.04)
            return "typed"

    def type_text(self, text: str, window: str = "") -> str:
        ok, msg = self._focus(window)
        if not ok:
            return f"ERROR: nothing typed: {msg}"
        how = self._type(text)
        return f"Entered {len(text)} characters ({how}) into '{self._active_window()}'"

    def press_keys(self, keys: list | str, window: str = "") -> str:
        import pyautogui as pag
        if (window or "").lower() != "any":
            ok, msg = self._focus(window)
            if not ok:
                return f"ERROR: keys not pressed: {msg}"
        keys = self._split_keys(keys)
        if len(keys) == 1:
            pag.press(keys[0])
        else:
            pag.hotkey(*keys)
        time.sleep(0.3)
        return f"Pressed {'+'.join(keys)}. Active window: {self._active_window()}"

    def look_at_screen(self, question: str) -> str:
        import pyautogui as pag
        from llm import make_client
        from config import GROQ_VISION_MODEL
        if self._groq is None:
            self._groq = make_client()
        img = pag.screenshot()
        w, h = img.size
        img.thumbnail((1280, 1280))
        buf = BytesIO()
        img.convert("RGB").save(buf, format="JPEG", quality=70)
        b64 = base64.b64encode(buf.getvalue()).decode()
        scale = w / img.size[0]
        resp = self._groq.chat.completions.create(
            model=GROQ_VISION_MODEL,
            messages=[{"role": "user", "content": [
                {"type": "text", "text": (
                    f"{question}\nThe image is {img.size[0]}x{img.size[1]}. If you mention where "
                    "something is, give approximate pixel coordinates in this image.")},
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
            ]}],
            max_tokens=500,
            temperature=0.2,
        )
        answer = resp.choices[0].message.content or ""
        return (f"{answer}\n(Multiply image coordinates by {scale:.2f} to get screen coordinates; "
                f"prefer screen_read/click_text for precise clicks.)")
