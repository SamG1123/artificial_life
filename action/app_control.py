"""AppController — launch, close, and switch desktop applications.

Wraps pyautogui + pygetwindow for window management and os.startfile /
subprocess for launching apps.
"""

import os
import time
import subprocess
import shutil
import re

try:
    import easyocr
except ImportError:
    easyocr = None

try:
    import numpy as np
except ImportError:
    np = None

if os.name == "nt":
    try:
        import winreg
    except ImportError:
        winreg = None

import pyautogui as pag

try:
    import pygetwindow as gw
except ImportError:
    gw = None

from .base import BaseController, UndoEntry
from logging_config import get_logger

log = get_logger("app_ctrl")


class AppController(BaseController):
    """Manages desktop applications: launch, close, switch, list."""

    def __init__(self):
        self._last_result: str = ""
        self._undo_stack: list[UndoEntry] = []
        self._ocr_reader = None

    # ── BaseController ───────────────────────────────────────────

    def is_available(self) -> bool:
        return True  # always available on a desktop OS

    # ── Public API ───────────────────────────────────────────────

    def open_app(self, app_name: str) -> str:
        """Launch an application by name. Returns a status string."""
        if not app_name:
            return self._fail("open_app: empty app_name")

        app = app_name.strip()
        log.info("Opening: %s", app_name)
        try:
            launched = self._launch_windows_app(app) if os.name == "nt" else self._launch_posix_app(app)
            if not launched:
                return self._fail(f"Failed to resolve {app_name}")
            time.sleep(2)

            # Try to maximise + bring to front
            self._focus_window(app)
            self._last_result = f"SUCCESS: opened {app_name}"
            # Register undo: close the app we just opened
            _name = app_name
            self._undo_stack.append(UndoEntry(
                f"close {_name}",
                lambda: self.close_app(_name),
            ))
            return self._last_result
        except Exception as e:
            return self._fail(f"Failed to open {app_name}: {e}")

    def _launch_posix_app(self, app: str) -> bool:
        try:
            subprocess.Popen([app])
            return True
        except Exception:
            return False

    def _launch_windows_app(self, app: str) -> bool:
        try:
            if self._launch_windows_via_start_menu(app):
                return True

            return False
        except Exception as e:
            log.warning("Windows launch failed for %s: %s", app, e)
            return False

    def _resolve_windows_app(self, app: str) -> str:
        target = app.strip().lower()
        normalized_target = self._normalize_app_name(target)

        if target in {"steam", "steam app", "steam application"}:
            candidates = [
                os.path.expandvars(r"%ProgramFiles(x86)%\Steam\Steam.exe"),
                os.path.expandvars(r"%ProgramFiles%\Steam\Steam.exe"),
                os.path.expandvars(r"%LocalAppData%\Steam\Steam.exe"),
            ]
            for candidate in candidates:
                if os.path.isfile(candidate):
                    return candidate
            return "steam://open/main"

        shortcut = self._find_windows_shortcut(app)
        if shortcut:
            return shortcut

        app_path = self._find_windows_app_path(app)
        if app_path:
            return app_path

        if target.endswith(".exe") or os.path.sep in target:
            return app

        # Try PATH first, then rely on shell launch for registered app aliases.
        which = shutil.which(app)
        if which:
            return which

        if normalized_target:
            shortcut = self._find_windows_shortcut(normalized_target)
            if shortcut:
                return shortcut

        return app

    def _find_windows_shortcut(self, app: str) -> str | None:
        search_roots = [
            os.path.expandvars(r"%ProgramData%\Microsoft\Windows\Start Menu\Programs"),
            os.path.expandvars(r"%AppData%\Microsoft\Windows\Start Menu\Programs"),
        ]
        normalized_target = self._normalize_app_name(app)

        candidates: list[tuple[int, str]] = []
        for root in search_roots:
            if not os.path.isdir(root):
                continue
            for dirpath, _, filenames in os.walk(root):
                for filename in filenames:
                    if not filename.lower().endswith(".lnk"):
                        continue
                    full_path = os.path.join(dirpath, filename)
                    shortcut_name = self._normalize_app_name(os.path.splitext(filename)[0])
                    if not shortcut_name:
                        continue
                    score = self._match_score(normalized_target, shortcut_name)
                    if score > 0:
                        candidates.append((score, full_path))

        if not candidates:
            return None

        candidates.sort(key=lambda item: item[0], reverse=True)
        return candidates[0][1]

    def _find_windows_app_path(self, app: str) -> str | None:
        exe_name = self._normalize_app_name(app)
        if not exe_name:
            return None

        candidates = [
            shutil.which(exe_name),
            shutil.which(f"{exe_name}.exe"),
        ]

        if winreg is not None:
            for root in (winreg.HKEY_LOCAL_MACHINE, winreg.HKEY_CURRENT_USER):
                try:
                    with winreg.OpenKey(root, rf"Software\Microsoft\Windows\CurrentVersion\App Paths\{exe_name}.exe") as key:
                        value, _ = winreg.QueryValueEx(key, None)
                        if value:
                            candidates.append(value)
                except OSError:
                    pass

        for candidate in candidates:
            if candidate and os.path.isfile(candidate):
                return candidate

        return None

    def _launch_windows_via_start_menu(self, app: str) -> bool:
        """Open the Start menu and use OCR to click the matching result."""
        if easyocr is None or np is None:
            return False

        try:
            if self._click_ocr_match(app):
                return True

            pag.press("win")
            time.sleep(0.7)
            if self._click_ocr_match(app):
                pag.press("enter")
                time.sleep(1.5)
                return True

            pag.write(app, interval=0.03)
            time.sleep(0.8)
            if self._click_ocr_match(app):
                pag.press("enter")
                time.sleep(1.5)
                return True

            pag.press("enter")
            time.sleep(1.5)
            return self._find_windows(app) != []
        except Exception as e:
            log.warning("Start menu launch failed for %s: %s", app, e)
            return False

    def _get_ocr_reader(self):
        if easyocr is None or np is None:
            return None
        if self._ocr_reader is False:
            return None
        if self._ocr_reader is None:
            try:
                self._ocr_reader = easyocr.Reader(['en'], gpu=False)
            except Exception as e:
                log.warning("OCR reader unavailable: %s", e)
                self._ocr_reader = False
                return None
        return self._ocr_reader

    def _read_screen_text(self):
        reader = self._get_ocr_reader()
        if reader is None:
            return []

        try:
            screenshot = pag.screenshot()
            image_array = np.array(screenshot)
            return reader.readtext(image_array)
        except Exception as e:
            log.warning("OCR screen read failed: %s", e)
            return []

    def _click_ocr_match(self, app: str) -> bool:
        normalized_target = self._normalize_app_name(app)
        results = self._read_screen_text()
        if not results:
            return False

        best_match: tuple[int, list[list[float]]] | None = None
        for box, text, confidence in results:
            if confidence < 0.35:
                continue
            normalized_text = self._normalize_app_name(text)
            score = self._match_score(normalized_target, normalized_text)
            if score <= 0:
                continue
            if best_match is None or score > best_match[0]:
                best_match = (score, box)

        if best_match is None:
            return False

        box = best_match[1]
        x = int(sum(point[0] for point in box) / 4)
        y = int(sum(point[1] for point in box) / 4)
        pag.click(x, y)
        time.sleep(1)
        return True

    @staticmethod
    def _normalize_app_name(app: str) -> str:
        return re.sub(r"[^a-z0-9]+", "", app.lower())

    @staticmethod
    def _match_score(goal: str, candidate: str) -> int:
        if not goal or not candidate:
            return 0
        if goal == candidate:
            return 100
        if goal in candidate or candidate in goal:
            return 80

        goal_tokens = {token for token in re.split(r"[^a-z0-9]+", goal) if token}
        candidate_tokens = {token for token in re.split(r"[^a-z0-9]+", candidate) if token}
        if not goal_tokens or not candidate_tokens:
            return 0

        overlap = len(goal_tokens & candidate_tokens)
        if overlap == 0:
            return 0
        return 40 + overlap * 10

    def close_app(self, app_name: str) -> str:
        """Close a window whose title contains *app_name*."""
        if gw is None:
            return self._fail("pygetwindow not available")

        wins = self._find_windows(app_name)
        if not wins:
            return self._fail(f"No window matching '{app_name}'")

        try:
            wins[0].close()
            time.sleep(0.5)
            self._last_result = f"Closed '{wins[0].title}'"
            return self._last_result
        except Exception as e:
            return self._fail(f"close_app error: {e}")

    def switch_app(self, app_name: str) -> str:
        """Bring a running application to the foreground."""
        if gw is None:
            return self._fail("pygetwindow not available")

        wins = self._find_windows(app_name)
        if not wins:
            return self._fail(f"No window matching '{app_name}'")

        try:
            win = wins[0]
            if win.isMinimized:
                win.restore()
            win.activate()
            time.sleep(0.3)
            self._last_result = f"Switched to '{win.title}'"
            return self._last_result
        except Exception as e:
            return self._fail(f"switch_app error: {e}")

    def list_windows(self) -> list[str]:
        """Return titles of all visible windows."""
        if gw is None:
            return []
        return [w.title for w in gw.getAllWindows() if w.title.strip()]

    @property
    def last_result(self) -> str:
        return self._last_result

    # ── Internals ────────────────────────────────────────────────

    def _find_windows(self, name: str) -> list:
        """Case-insensitive partial-match on window titles."""
        if gw is None:
            return []
        target = name.strip().lower()
        exact = gw.getWindowsWithTitle(name)
        if exact:
            return exact
        return [w for w in gw.getAllWindows()
                if target in w.title.lower() and w.title.strip()]

    def _focus_window(self, app: str):
        """Best-effort maximise + activate."""
        if gw is None:
            pag.hotkey("win", "up")
            return
        try:
            time.sleep(1)
            wins = self._find_windows(app)
            if wins:
                wins[0].maximize()
                wins[0].activate()
        except Exception:
            pag.hotkey("win", "up")

    def _fail(self, msg: str) -> str:
        log.warning("%s", msg)
        self._last_result = f"FAILED: {msg}"
        return self._last_result

    # ── Rollback helpers ─────────────────────────────────────────

    def pop_undo(self) -> UndoEntry | None:
        """Pop the most recent undo entry."""
        return self._undo_stack.pop() if self._undo_stack else None

    def clear_undo(self) -> None:
        """Discard all undo entries."""
        self._undo_stack.clear()
