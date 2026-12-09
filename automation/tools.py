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

from decision.safety import SafetyValidator, SafetyVerdict
from logging_config import get_logger

log = get_logger("tools")

MAX_RESULT_CHARS = 6000      # default cap on what a tool returns to the model
HARD_RESULT_CHARS = 20000    # cap even when a tool is asked for more (max_chars)
SHELL_TIMEOUT = 60

# Shell commands whose first word is in this set only read state, so they run
# without asking. Anything else needs confirmation; destructive patterns are
# blocked outright by SafetyValidator.
_READ_ONLY_COMMANDS = {
    "dir", "ls", "get-childitem", "gci", "type", "cat", "get-content", "gc",
    "echo", "write-output", "get-date", "date", "whoami", "hostname",
    "ipconfig", "get-process", "tasklist", "systeminfo", "where", "where.exe",
    "get-command", "test-path", "get-item", "get-itemproperty", "select-string",
    "findstr", "ping", "get-location", "pwd", "resolve-path", "measure-object",
    "get-ciminstance", "get-wmiobject", "get-service", "get-volume", "get-psdrive",
    "get-netipaddress", "get-computerinfo", "get-clipboard", "nslookup", "git",
}
# Commands that may follow a pipe without changing anything.
_PIPE_FILTERS = {
    "select-object", "select", "sort-object", "sort", "where-object", "where", "?",
    "format-table", "ft", "format-list", "fl", "format-wide", "measure-object", "measure",
    "out-string", "convertto-json", "convertto-csv", "group-object", "group", "findstr",
    "select-string",
}
# A Verb-Noun cmdlet anywhere in the command must use one of these verbs.
_READ_ONLY_VERBS = {"get", "select", "sort", "where", "format", "measure", "test", "resolve",
                    "convertto", "convertfrom", "compare", "group", "find", "search", "show"}
_READ_ONLY_CMDLETS = {"write-output", "out-string"}
# git is read-only only for these sub-commands.
_GIT_READ_ONLY = re.compile(r"^git\s+(status|log|diff|show|branch|remote|rev-parse|ls-files)\b", re.IGNORECASE)
_FORBIDDEN = re.compile(r"[;&>]|`|::|\.\w+\s*\(")   # chaining, redirects, .NET / method calls


def _is_read_only(command: str) -> bool:
    """True only if every part of a (piped) command just reads state."""
    cmd = re.sub(r"'[^']*'", "''", command.strip())     # ignore single-quoted literals
    if not cmd or _FORBIDDEN.search(cmd):
        return False
    allowed_heads = _READ_ONLY_COMMANDS | _PIPE_FILTERS
    for i, segment in enumerate(cmd.split("|")):
        words = segment.strip().lstrip("(").split()
        if not words:
            return False
        head = words[0].lower()
        if head not in (_READ_ONLY_COMMANDS if i == 0 else allowed_heads):
            return False
        if head == "git" and not (_GIT_READ_ONLY.match(segment.strip()) and
                                  not re.search(r"\bbranch\s+-[dD]\b", segment)):
            return False
    for verb, noun in re.findall(r"(?<![\w$-])([A-Za-z]+)-([A-Za-z]{2,})", cmd):
        if verb.lower() not in _READ_ONLY_VERBS and f"{verb}-{noun}".lower() not in _READ_ONLY_CMDLETS:
            return False
    for word in re.findall(r"\{\s*([A-Za-z][\w.-]*)", cmd):  # first command inside { } blocks
        if word.lower() not in allowed_heads:
            return False
    return True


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
        self.tools: dict[str, Tool] = {t.name: t for t in self._build()}

    # ── public API ────────────────────────────────────────────────

    def schemas(self) -> list[dict]:
        return [t.schema() for t in self.tools.values()]

    def check(self, name: str, args: dict) -> tuple[SafetyVerdict, str]:
        tool = self.tools.get(name)
        if tool is None:
            return SafetyVerdict.BLOCK, f"unknown tool '{name}'"
        if tool.check is None:
            return SafetyVerdict.ALLOW, ""
        return tool.check(**args)

    def run(self, name: str, args: dict) -> str:
        tool = self.tools[name]
        try:
            limit = MAX_RESULT_CHARS
            if isinstance(args.get("max_chars"), int):
                limit = max(MAX_RESULT_CHARS, min(args["max_chars"], HARD_RESULT_CHARS))
            return _truncate(tool.run(**args), limit)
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
            {"action": "run_command", "command": command.replace(";", " ").replace("|", " ")}
        )
        if verdict == SafetyVerdict.BLOCK:
            return verdict, reason
        if _is_read_only(command):
            return SafetyVerdict.ALLOW, ""
        return SafetyVerdict.CONFIRM, f"run shell command: {command}"

    def _check_write(self, path: str = "", mode: str = "overwrite", **_) -> tuple[SafetyVerdict, str]:
        full = os.path.abspath(os.path.expanduser(path))
        if os.path.exists(full):
            verb = "append to" if mode == "append" else "overwrite"
            return SafetyVerdict.CONFIRM, f"{verb} existing file {full}"
        return SafetyVerdict.ALLOW, ""

    def _check_keys(self, keys: list | str = "", **_) -> tuple[SafetyVerdict, str]:
        keys = [keys] if isinstance(keys, str) else list(keys)
        verdict, _risk, reason = self.safety.validate({"action": "hotkey", "keys": keys})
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
                 _params({"name": s}, ["name"]), self.open_app),
            Tool("open_url", "Open a URL or file in the user's default browser/app (not controllable afterwards).",
                 _params({"url": s}, ["url"]), self.open_url),
            Tool("get_clipboard", "Read the clipboard text.", _params({}), self.get_clipboard),
            Tool("set_clipboard", "Put text on the clipboard.", _params({"text": s}, ["text"]), self.set_clipboard),
            Tool("wait", "Pause for a few seconds (max 15), e.g. while an app loads.",
                 _params({"seconds": {"type": "number"}}, ["seconds"]), self.wait),
            # Files
            Tool("list_dir", "List files in a folder. Supports glob patterns like '*.pdf'.",
                 _params({"path": s, "pattern": s}), self.list_dir),
            Tool("read_file", "Read a text file.", _params({"path": s, "max_chars": i}, ["path"]), self.read_file),
            Tool("write_file",
                 "Write text to a file. mode is 'overwrite' (default) or 'append'. Creates folders as needed.",
                 _params({"path": s, "content": s, "mode": {"type": "string", "enum": ["overwrite", "append"]}},
                         ["path", "content"]),
                 self.write_file, self._check_write),
            # Web (no browser)
            Tool("web_search", "Search the web. Returns titles, URLs and snippets.",
                 _params({"query": s, "num_results": i}, ["query"]), self.web_search),
            Tool("fetch_url", "Download a web page and return its readable text.",
                 _params({"url": s, "max_chars": i}, ["url"]), self.fetch_url),
            # Browser (Selenium-controlled Chrome)
            Tool("browser_open", "Open a URL in the controlled Chrome browser and return the page's elements.",
                 _params({"url": s}, ["url"]), self.browser_open),
            Tool("browser_search", "Google-search in the controlled browser and return the results page.",
                 _params({"query": s}, ["query"]), self.browser_search),
            Tool("browser_read", "Return the current browser page: URL, title, numbered elements and text.",
                 _params({}), self.browser_read),
            Tool("browser_click", "Click an element by its number from the last browser_read/browser_open.",
                 _params({"element_id": i}, ["element_id"]), self.browser_click),
            Tool("browser_type",
                 "Type into the browser. Give element_id to click an input first; submit=true presses Enter.",
                 _params({"text": s, "element_id": i, "submit": b}, ["text"]), self.browser_type),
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
                 _params({"text": s, "window": s}, ["text", "window"]), self.type_text),
            Tool("press_keys",
                 "Press a key or combination, e.g. ['enter'], ['ctrl','s']. `window` is focused first. "
                 "Use window='any' only for system-wide shortcuts such as ['win','r'].",
                 _params({"keys": {"type": "array", "items": s}, "window": s}, ["keys", "window"]),
                 self.press_keys, self._check_keys),
            Tool("list_windows", "List open windows (titles). Use instead of alt-tab.",
                 _params({}), self.list_windows),
            Tool("focus_window", "Bring a window to the front by part of its title.",
                 _params({"window": s}, ["window"]), self.focus_window),
            Tool("window_controls",
                 "List a window's buttons, menus, text fields and their text via Windows UI Automation "
                 "(fast and exact). Returns numbered controls for click_control.",
                 _params({"window": s, "filter": s}, ["window"]), self.window_controls),
            Tool("click_control",
                 "Click/press a control in a window, by number from window_controls or by its name.",
                 _params({"window": s, "control_id": i, "name": s}, ["window"]), self.click_control),
        ]

    # ── system ────────────────────────────────────────────────────

    def run_shell(self, command: str, timeout_seconds: int = SHELL_TIMEOUT) -> str:
        command = _unwrap_shell(command)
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
            target = AppController()._resolve_windows_app(name)
            try:
                os.startfile(target)          # shortcut, .exe path, URI or registered alias
                launched = True
            except OSError:
                res = subprocess.run(["powershell", "-NoProfile", "-Command", "Start-Process", name],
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
        wins = [w for w in self._desktop().windows() if w.window_text().strip()]  # front-to-back order
        exact = [w for w in wins if w.window_text().lower() == want]
        part = [w for w in wins if want in w.window_text().lower()]
        if not exact:
            # Prefer the front window, then the window the agent opened last.
            front = self._foreground_handle()
            last = getattr(self, "_last_opened_title", "")
            part.sort(key=lambda w: (w.handle != front, w.window_text() != last))
        return (exact or part or [None])[0]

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
        self._controls = []
        self._controls_window = win.window_text()
        lines = [f"Window: {win.window_text()}"]
        for c in win.descendants():
            try:
                ctype = c.element_info.control_type
                if ctype not in self._INTERESTING or not c.is_visible():
                    continue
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
                if want and want not in name.lower() and want not in value.lower():
                    continue
                r = c.rectangle()
                idx = len(self._controls)
                self._controls.append(c)
                val = f" = {value[:300]!r}" if value and value != name else ""
                lines.append(f"  [{idx}] {ctype}: {name[:80]!r}{val} @({r.mid_point().x}, {r.mid_point().y})")
                if idx >= 150:
                    lines.append("  ... (more; use filter)")
                    break
            except Exception:
                continue
        if len(lines) == 1:
            lines.append("  (no readable controls; try screen_read for OCR)")
        return "\n".join(lines)

    def click_control(self, window: str, control_id: int | None = None, name: str = "") -> str:
        ok, msg = self._focus(window)
        if not ok:
            return f"ERROR: {msg}"
        ctrl = None
        if control_id is not None and getattr(self, "_controls", None) \
                and window.lower() in self._controls_window.lower() and 0 <= int(control_id) < len(self._controls):
            ctrl = self._controls[int(control_id)]
        elif name:
            win = self._find_window(window)
            want = name.lower()
            cands = [c for c in win.descendants()
                     if c.element_info.control_type in self._INTERESTING and want in c.window_text().lower()]
            cands.sort(key=lambda c: (c.window_text().lower() != want, len(c.window_text())))
            ctrl = cands[0] if cands else None
        if ctrl is None:
            return "ERROR: control not found; call window_controls first"
        label = ctrl.window_text()[:60]
        try:
            ctrl.invoke()
        except Exception:
            ctrl.click_input()
        time.sleep(0.5)
        return f"Clicked {ctrl.element_info.control_type} '{label}'. Active window: {self._active_window()}"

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

    def type_text(self, text: str, window: str = "") -> str:
        import pyautogui as pag
        ok, msg = self._focus(window)
        if not ok:
            return f"ERROR: nothing typed: {msg}"
        if text.isascii():
            pag.write(text, interval=0.01)
        else:  # pyautogui can't type non-ASCII: paste it instead
            import pyperclip
            pyperclip.copy(text)
            pag.hotkey("ctrl", "v")
        return f"Typed {len(text)} characters into '{self._active_window()}'"

    def press_keys(self, keys: list | str, window: str = "") -> str:
        import pyautogui as pag
        if (window or "").lower() != "any":
            ok, msg = self._focus(window)
            if not ok:
                return f"ERROR: keys not pressed: {msg}"
        keys = [keys] if isinstance(keys, str) else [str(k).lower() for k in keys]
        if len(keys) == 1:
            pag.press(keys[0])
        else:
            pag.hotkey(*keys)
        time.sleep(0.3)
        return f"Pressed {'+'.join(keys)}. Active window: {self._active_window()}"

    def look_at_screen(self, question: str) -> str:
        import pyautogui as pag
        from groq import Groq
        from config import GROQ_VISION_MODEL
        if self._groq is None:
            self._groq = Groq(api_key=os.getenv("GROQ_API_KEY"))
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
