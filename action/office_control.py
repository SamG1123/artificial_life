"""OfficeController — minimal PowerPoint automation with COM and UI fallback.

Provides a small, testable interface for creating presentations and adding
slides. Uses `win32com.client` on Windows when available; falls back to a
pyautogui-based sequence when COM is not available.
"""
import os
import time
from typing import Optional

try:
    import win32com.client as win32com_client
except Exception:
    win32com_client = None

try:
    import pyautogui as pag
except Exception:
    pag = None

from .base import BaseController
from logging_config import get_logger

log = get_logger("office_ctrl")


class OfficeController(BaseController):
    """Minimal controller for PowerPoint interactions."""

    def is_available(self) -> bool:
        return os.name == "nt"

    def create_presentation(self, save_path: Optional[str] = None) -> str:
        """Create a new PowerPoint presentation.

        Returns a status string. If COM is available returns SUCCESS and the
        presentation COM object is stored on the controller as `_last_pres`.
        """
        if win32com_client is not None:
            try:
                pp = win32com_client.Dispatch("PowerPoint.Application")
                pp.Visible = True
                pres = pp.Presentations.Add()
                self._last_pres = pres
                if save_path:
                    pres.SaveAs(save_path)
                return "SUCCESS: created_presentation"
            except Exception as e:
                log.warning("COM PowerPoint create failed: %s", e)
                return f"FAILED: com_create_error: {e}"

        # Fallback to Start menu / keyboard automation
        if pag is None:
            return "FAILED: no_com_no_pyautogui"

        try:
            pag.press("win")
            time.sleep(0.5)
            pag.write("powerpnt", interval=0.02)
            time.sleep(0.5)
            pag.press("enter")
            time.sleep(2.0)
            # Create a blank presentation via hotkeys
            pag.hotkey("ctrl", "n")
            time.sleep(1.0)
            return "SUCCESS: created_presentation_ui"
        except Exception as e:
            log.warning("UI PowerPoint create failed: %s", e)
            return f"FAILED: ui_create_error: {e}"

    def add_slide(self, title: str = "", body: str = "") -> str:
        """Add a slide to the last-created presentation.

        If COM present, uses the COM API. Otherwise attempts a simple UI
        sequence. Returns a status string.
        """
        if hasattr(self, "_last_pres") and win32com_client is not None:
            try:
                pres = self._last_pres
                slides = pres.Slides
                # 1 = ppLayoutTitle
                slide = slides.Add(slides.Count + 1, 1)
                if title:
                    try:
                        slide.Shapes.Title.TextFrame.TextRange.Text = title
                    except Exception:
                        pass
                if body:
                    try:
                        # Find body placeholder (may vary by layout)
                        for shp in slide.Shapes:
                            if shp.HasTextFrame:
                                shp.TextFrame.TextRange.Text = body
                                break
                    except Exception:
                        pass
                return "SUCCESS: added_slide"
            except Exception as e:
                log.warning("COM add_slide failed: %s", e)
                return f"FAILED: com_add_slide: {e}"

        # UI fallback: press Ctrl+M to add a slide, then type title/body
        if pag is None:
            return "FAILED: no_com_no_pyautogui"

        try:
            pag.hotkey("ctrl", "m")
            time.sleep(0.6)
            if title:
                pag.write(title, interval=0.02)
                pag.press("tab")
            if body:
                pag.write(body, interval=0.02)
            time.sleep(0.4)
            return "SUCCESS: added_slide_ui"
        except Exception as e:
            log.warning("UI add_slide failed: %s", e)
            return f"FAILED: ui_add_slide: {e}"
