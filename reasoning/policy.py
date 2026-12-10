"""
PolicyModel — pluggable action-selection strategy.

The *policy* is asked one question: given the current state, which
action should the agent take next?

Two concrete implementations ship out of the box:

  ``LLMPolicy``     — wraps the existing Groq-based ReasoningModel;
                      the LLM reads the screen + history and decides.
  ``MLPolicy``      — stub for a future learned policy (e.g. a small
                      transformer trained on action traces).

Both implement the same ``select_action()`` interface so the
ReasoningEngine can swap them transparently.
"""

from __future__ import annotations

import json
from config import GROQ_TEXT_MODEL, GROQ_VISION_MODEL
import os
import time
from abc import ABC, abstractmethod
from typing import Any

from groq import Groq
from dotenv import load_dotenv
from local_fallback import LocalFallbackModel
from action.action_validator import validate_action

load_dotenv()


# ── Abstract base ────────────────────────────────────────────────

class BasePolicy(ABC):
    """Interface every policy must implement."""

    @abstractmethod
    def select_action(
        self,
        goal: str,
        elements: list[dict],
        history_context: str,
        *,
        screenshot_b64: str | None = None,
        screen_resolution: tuple[int, int] = (1920, 1080),
        plan_context: str = "",
        emotional_context: str = "",
    ) -> dict:
        """Return a single action dict (same schema as executor expects).

        Parameters
        ----------
        goal : str
            The high-level goal being pursued.
        elements : list[dict]
            Visible UI elements (OCR or DOM), each with id/type/text/center.
        history_context : str
            Formatted string of recent actions + results + environment.
        screenshot_b64 : str | None
            Base64-encoded JPEG screenshot (desktop mode).
        screen_resolution : tuple
            (width, height) pixels.
        plan_context : str
            Summary of the current plan (which step we're on, etc.).
        emotional_context : str
            The agent's current emotional / behavioral state.

        Returns
        -------
        dict
            ``{"action": "...", ...}`` — the next action to execute.
        """
        ...


# ── LLM Policy (wraps existing reasoning prompts) ───────────────

class LLMPolicy(BasePolicy):
    """Action selection via LLM reasoning — the default policy.

    Preserves full backward-compatibility with the original
    ``ReasoningModel`` prompts while adding plan + emotion awareness.
    """

    TEXT_MODEL = GROQ_TEXT_MODEL
    VISION_MODEL = GROQ_VISION_MODEL

    def __init__(self, experience_logger=None):
        self.groq_client = Groq(api_key=os.getenv("GROQ_API_KEY"))
        self.local_fallback = LocalFallbackModel()
        # Optional ExperienceLogger to record policy repair/fallback telemetry
        self.exp_logger = experience_logger

        # OS context (same as old ReasoningModel)
        self._os_info = f"Windows ({os.name})" if os.name == "nt" else os.name
        self._username = os.environ.get("USERNAME",
                                        os.environ.get("USER", "user"))
        self._home_dir = os.path.expanduser("~").replace("/", os.sep)
        self._desktop_dir = os.path.join(self._home_dir, "Desktop")
        # Prompt safety limits to avoid token exhaustion in long screens
        self.PROMPT_CHAR_LIMIT = int(os.getenv("PROMPT_CHAR_LIMIT", "12000"))
        self.MAX_ELEMENTS_IN_PROMPT = int(os.getenv("MAX_ELEMENTS_IN_PROMPT", "30"))
        self.MAX_ELEMENT_TEXT = int(os.getenv("MAX_ELEMENT_TEXT", "60"))
        # Repair attempts for malformed JSON responses
        self.REPAIR_RETRIES = int(os.getenv("REPAIR_RETRIES", "2"))
        self._repair_attempts_total = 0
        import logging
        self._logger = logging.getLogger("LLMPolicy")

    # ── Public interface ─────────────────────────────────────────

    def select_action(
        self,
        goal: str,
        elements: list[dict],
        history_context: str,
        *,
        screenshot_b64: str | None = None,
        screen_resolution: tuple[int, int] = (1920, 1080),
        plan_context: str = "",
        emotional_context: str = "",
    ) -> dict:
        if screenshot_b64:
            return self._query_vision(
                goal, elements, screenshot_b64,
                history_context, screen_resolution,
                plan_context, emotional_context,
            )
        return self._query_text(
            goal, elements, history_context,
            plan_context, emotional_context,
        )

    # ── Text-only query (browser mode) ───────────────────────────

    def _query_text(self, goal: str, elements: list[dict],
                    user_context: str, plan_context: str,
                    emotional_context: str) -> dict:
        system_prompt = self._build_text_prompt(goal, elements,
                                                plan_context, emotional_context)
        user_message = user_context or "What is the next action?"

        try:
            resp = self.groq_client.chat.completions.create(
                model=self.TEXT_MODEL,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_message},
                ],
                max_tokens=300,
                temperature=0.2,
            )
            raw = resp.choices[0].message.content
            action = self._parse(raw)

            # Validate and attempt repair if needed
            ok, errors = validate_action(action)
            if not ok:
                self._logger.warning("Invalid action from LLM: %s; errors=%s", action, errors)
                # Record a policy event for the invalid action
                try:
                    if self.exp_logger is not None:
                        self.exp_logger.log_policy_event("invalid_action", {"raw": str(raw)[:100], "errors": errors})
                except Exception:
                    pass
                repaired = self._repair_invalid_action(raw, system_prompt, user_message, vision=False)
                if repaired is not None:
                    return repaired
                # fallback to deterministic local policy
                self._logger.info("Falling back to LocalFallbackModel after failed repairs")
                # record fallback event
                try:
                    if self.exp_logger is not None:
                        self.exp_logger.log_policy_event("fallback_to_local", {"reason": "repair_failed"})
                except Exception:
                    pass
                return self.local_fallback.select_action(
                    goal,
                    elements,
                    user_context,
                    screenshot_b64=None,
                    screen_resolution=(1920, 1080),
                    plan_context=plan_context,
                    emotional_context=emotional_context,
                )
            return action
        except Exception as e:
            print(f"[LLMPolicy] Text query failed: {e}")
            return self.local_fallback.select_action(
                goal,
                elements,
                user_context,
                screenshot_b64=None,
                screen_resolution=(1920, 1080),
                plan_context=plan_context,
                emotional_context=emotional_context,
            )

    # ── Vision query (desktop mode) ──────────────────────────────

    def _query_vision(self, goal: str, elements: list[dict],
                      screenshot_b64: str, user_context: str,
                      screen_resolution: tuple[int, int],
                      plan_context: str,
                      emotional_context: str) -> dict:
        system_prompt = self._build_vision_prompt(
            goal, elements, screen_resolution,
            plan_context, emotional_context,
        )

        user_content: list[dict] = [
            {"type": "text",
             "text": user_context or "Look at the screenshot. What is the next action?"},
            {"type": "image_url",
             "image_url": {"url": f"data:image/jpeg;base64,{screenshot_b64}"}},
        ]

        try:
            resp = self.groq_client.chat.completions.create(
                model=self.VISION_MODEL,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_content},
                ],
                max_tokens=400,
                temperature=0.2,
            )
            raw = resp.choices[0].message.content
            action = self._parse(raw)

            ok, errors = validate_action(action)
            if not ok:
                self._logger.warning("Invalid action from LLM (vision): %s; errors=%s", action, errors)
                try:
                    if self.exp_logger is not None:
                        self.exp_logger.log_policy_event("invalid_action_vision", {"raw": str(raw)[:100], "errors": errors})
                except Exception:
                    pass
                repaired = self._repair_invalid_action(raw, system_prompt, user_content, vision=True, screenshot_b64=screenshot_b64)
                if repaired is not None:
                    return repaired
                self._logger.info("Falling back to LocalFallbackModel after failed repairs (vision)")
                try:
                    if self.exp_logger is not None:
                        self.exp_logger.log_policy_event("fallback_to_local", {"reason": "repair_failed_vision"})
                except Exception:
                    pass
                return self.local_fallback.select_action(
                    goal,
                    elements,
                    user_context,
                    screenshot_b64=screenshot_b64,
                    screen_resolution=screen_resolution,
                    plan_context=plan_context,
                    emotional_context=emotional_context,
                )
            return action
        except Exception as e:
            print(f"[LLMPolicy] Vision query failed: {e}, falling back to text")
            fallback = self.local_fallback.select_action(
                goal,
                elements,
                user_context,
                screenshot_b64=screenshot_b64,
                screen_resolution=screen_resolution,
                plan_context=plan_context,
                emotional_context=emotional_context,
            )
            return fallback

    def _repair_invalid_action(self, raw_output, system_prompt, user_content, *, vision: bool = False, screenshot_b64: str | None = None) -> dict | None:
        """Ask the LLM to repair a malformed JSON action. Returns repaired dict or None."""
        # Configurable repair attempts
        retries = max(1, self.REPAIR_RETRIES)
        for attempt in range(retries):
            # emit attempt event
            try:
                if self.exp_logger is not None:
                    self.exp_logger.log_policy_event("repair_attempt", {"attempt": attempt + 1, "raw_sample": str(raw_output)[:200]})
            except Exception:
                pass
            try:
                repair_msg = (
                    "The previous response contained invalid JSON for the required action schema. "
                    "Please output ONLY a single valid JSON object that matches the allowed action schema. "
                    "Fields must include 'action' and any required fields for that action. "
                    "Do NOT include extraneous commentary. Here is the previous response:\n\n" + str(raw_output)
                )
                messages = [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": repair_msg},
                ]
                if vision and screenshot_b64:
                    messages.append({"role": "user", "content": {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{screenshot_b64}"}}})

                resp = self.groq_client.chat.completions.create(
                    model=self.TEXT_MODEL if not vision else self.VISION_MODEL,
                    messages=messages,
                    max_tokens=300,
                    temperature=0.0,
                )
                repaired_raw = resp.choices[0].message.content
                repaired = self._parse(repaired_raw)
                ok, errors = validate_action(repaired)
                if ok:
                    self._repair_attempts_total += (attempt + 1)
                    self._logger.info("Repair successful on attempt %d", attempt + 1)
                    try:
                        if self.exp_logger is not None:
                            self.exp_logger.log_policy_event("repair_success", {"attempt": attempt + 1})
                    except Exception:
                        pass
                    return repaired
                raw_output = repaired_raw
            except Exception as e:
                self._logger.warning("Repair attempt %d failed: %s", attempt + 1, e)
                # small backoff before retrying
                try:
                    time.sleep(0.2 * (attempt + 1))
                except Exception:
                    pass
                continue
        # If all repair attempts fail, return None so caller can fallback
        try:
            if self.exp_logger is not None:
                self.exp_logger.log_policy_event("repair_failed", {"attempts": retries})
        except Exception:
            pass
        return None

    # ── Prompt builders ──────────────────────────────────────────

    def _build_text_prompt(self, goal: str, elements: list[dict],
                           plan_context: str,
                           emotional_context: str) -> str:
        # Compact elements to a reasonable number to avoid huge prompts
        compact = elements[: self.MAX_ELEMENTS_IN_PROMPT]
        def _short(el_text: str) -> str:
            return (el_text or "")[: self.MAX_ELEMENT_TEXT]

        element_list = "\n".join(
            f"[{e['id']}] ({e['type']}) \"{_short(e.get('text',''))}\""
            + (f"  href={e['href']}" if e.get("href") else "")
            for e in compact
        )

        sections = [self._core_rules(), f"GOAL:\n{goal}"]
        if plan_context:
            sections.insert(1, f"CURRENT PLAN:\n{plan_context}")
        if emotional_context:
            sections.insert(1, f"AGENT STATE:\n{emotional_context}")
        sections.append(f"VISIBLE ELEMENTS:\n{element_list}")
        prompt = "\n\n".join(sections)
        # Ensure the system prompt is not excessively long — trim elements if needed
        if len(prompt) > self.PROMPT_CHAR_LIMIT:
            # Remove the VISIBLE ELEMENTS section entirely if still too long
            parts = prompt.split("VISIBLE ELEMENTS:")
            if len(parts) >= 2:
                prompt = parts[0] + "VISIBLE ELEMENTS:\n(too many elements to include)"
            # hard cap
            prompt = prompt[: self.PROMPT_CHAR_LIMIT]
        return prompt

    def _build_vision_prompt(self, goal: str, elements: list[dict],
                             screen_resolution: tuple[int, int],
                             plan_context: str,
                             emotional_context: str) -> str:
        w, h = screen_resolution
        compact = elements[: self.MAX_ELEMENTS_IN_PROMPT]
        def _short(el_text: str) -> str:
            return (el_text or "")[: self.MAX_ELEMENT_TEXT]

        element_list = "\n".join(
            f"[{e['id']}] ({e['type']}) \"{_short(e.get('text',''))}\" "
            f"at pixel ({e['center'][0]},{e['center'][1]})"
            for e in compact
        )

        sections = [
            self._core_rules(vision=True, resolution=f"{w}x{h}"),
            f"GOAL: {goal}",
        ]
        if plan_context:
            sections.insert(1, f"CURRENT PLAN:\n{plan_context}")
        if emotional_context:
            sections.insert(1, f"AGENT STATE:\n{emotional_context}")
        sections.append(
            f"OCR-detected text on screen (with pixel coordinates):\n"
            f"{element_list or '(no text detected)'}"
        )
        prompt = "\n\n".join(sections)
        if len(prompt) > self.PROMPT_CHAR_LIMIT:
            # Trim the OCR block to avoid overflowing token limits
            parts = prompt.split("OCR-detected text on screen")
            if len(parts) >= 2:
                prompt = parts[0] + "OCR-detected text on screen:\n(omitted long OCR output)"
            prompt = prompt[: self.PROMPT_CHAR_LIMIT]
        return prompt

    def _core_rules(self, *, vision: bool = False,
                    resolution: str = "") -> str:
        """The main instruction block shared by both modes."""
        mode = (
            "You are an autonomous computer control agent that can SEE "
            "the screen directly through the attached screenshot."
            if vision else
            "You are an autonomous computer control agent — a general-"
            "purpose AI that can operate any application on the computer."
        )

        res_line = (f"\nThe screen resolution is {resolution}. "
                    "All coordinate-based actions use screen pixel coordinates."
                    if resolution else "")

        return f"""{mode}{res_line}

Your task is to decide the NEXT single action to achieve the goal.
Output ONLY valid JSON. No explanation.

IMPORTANT — ERROR HANDLING:
- After EVERY action, you will receive feedback (success/failure/output).
- If a command FAILED, READ the error message and FIX with a corrected command.
- Do NOT ignore errors. Do NOT move on if a required step failed.

RULES:
- This is a WINDOWS computer. Use Windows commands and paths (backslashes).
- NEVER use Unix paths like ~/Desktop. Use actual Windows paths.
- Home: {self._home_dir}. Desktop: {self._desktop_dir}. User: {self._username}.
- For run_command use Windows shell: mkdir, copy, move, del, ren, dir, etc.
- If the goal needs internet and no browser is open, first open_browser.
- If you use open_browser, search only the topic or entity terms, not the full instruction.
    For example, "write a report on AGI and save it in downloads" should search for "AGI".
- For drawing: open_app "mspaint" then draw_plan with the subject.
- For app tasks, infer the best app from the goal and surrounding context.
    Examples: presentations -> PowerPoint, documents -> Word, spreadsheets -> Excel,
    notes/text -> Notepad, browsing/searching/video -> browser, drawing -> Paint.
    Use the current screen text/title/url first, and only fall back to the goal
    if the screen does not clearly indicate the right app.
    Do not ask the user which app to use unless the goal is genuinely ambiguous.
- For system ops (shutdown, volume, folders, files), use run_command.
- Only click "button", "link", "input", or "heading" elements. NEVER "text".
- For file downloads (.pdf, .zip, .doc), prefer "download" over "click".
- If nothing useful is visible, use "scroll".
- If screen unchanged after last action, try something DIFFERENT.
- Use hotkey for keyboard shortcuts (Ctrl+S, Alt+F4, …).
- Use mouse_click_xy for UI elements not in the element list.

GOAL COMPLETION — output {{"action":"done"}} when:
- The goal is fully achieved and confirmed on screen.
- Do NOT keep acting after the goal is achieved.
- Do NOT say done prematurely before the goal is actually achieved.

If a PLAN is provided, follow the current step but adapt if the screen
shows something unexpected. Skip steps that are already done.

Allowed actions:
{{"action":"click","target_id":ID}}
{{"action":"download","target_id":ID}}
{{"action":"type","text":"TEXT"}}
{{"action":"press_key","key":"Enter"}}
{{"action":"scroll","direction":"down"|"up"}}
{{"action":"navigate","url":"URL"}}
{{"action":"go_back"}}
{{"action":"open_browser","query":"SEARCH_QUERY"}}
{{"action":"open_app","app_name":"APP_NAME"}}
{{"action":"hotkey","keys":["ctrl","s"]}}
{{"action":"mouse_click_xy","x":X,"y":Y}}
{{"action":"mouse_drag","x1":X1,"y1":Y1,"x2":X2,"y2":Y2}}
{{"action":"run_command","command":"SHELL_COMMAND"}}
{{"action":"draw_plan","subject":"DESCRIPTION"}}
{{"action":"done"}}"""

    # ── Parse LLM output ─────────────────────────────────────────

    @staticmethod
    def _parse(raw: str) -> dict:
        raw = raw.strip()
        if raw.startswith("```"):
            raw = raw.split("\n", 1)[1].rsplit("```", 1)[0].strip()
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            import re
            match = re.search(r"\{[^{}]+\}", raw)
            if match:
                try:
                    return json.loads(match.group())
                except json.JSONDecodeError:
                    pass
            print(f"[LLMPolicy] Failed to parse: {raw[:200]}")
            return {"action": "done"}


# ── ML Policy (future stub) ─────────────────────────────────────

class MLPolicy(BasePolicy):
    """Placeholder for a learned policy model.

    When implemented, this will load a small transformer (or similar)
    trained on collected action traces and predict the next action
    from an encoded state vector (screen embedding + history + goal).
    """

    def __init__(self, model_path: str | None = None):
        self._model_path = model_path
        self._model = None  # lazy-loaded

    def select_action(
        self,
        goal: str,
        elements: list[dict],
        history_context: str,
        *,
        screenshot_b64: str | None = None,
        screen_resolution: tuple[int, int] = (1920, 1080),
        plan_context: str = "",
        emotional_context: str = "",
    ) -> dict:
        if self._model is None:
            raise NotImplementedError(
                "MLPolicy is not yet trained. Use LLMPolicy for now."
            )
        # Future: encode state → model.predict → decode action
        raise NotImplementedError

    def load(self, path: str) -> None:
        """Load a trained model from disk."""
        self._model_path = path
        # Future: self._model = torch.load(path) or similar
        raise NotImplementedError

    def is_ready(self) -> bool:
        return self._model is not None
