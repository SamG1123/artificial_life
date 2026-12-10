"""DatasetBuilder — transforms logged experiences into training datasets.

Reads JSONL experience logs from ExperienceLogger and produces datasets
in formats suitable for model training:

    - action_prediction:  (state_context, action)       — predict what to do
    - outcome_prediction: (state_context, action, result) — predict success
    - plan_quality:       (goal, plan, outcome)           — rate plans

Datasets are stored as CSV or JSONL in memory_store/datasets/.
"""

import csv
import json
import os
import time
from pathlib import Path

from .experience import ExperienceLogger


class DatasetBuilder:
    """Builds structured training datasets from raw experience logs."""

    def __init__(self, experience_logger: ExperienceLogger,
                 store_dir: str = "memory_store"):
        self._logger = experience_logger
        self._dir = Path(store_dir) / "datasets"
        self._dir.mkdir(parents=True, exist_ok=True)

    # ── Public API ───────────────────────────────────────────────

    def build(self, dataset_type: str, days: int = 30) -> Path | None:
        """Generic dataset build entrypoint used by automation loops."""
        kind = (dataset_type or "").strip().lower()
        if kind in ("action_prediction", "action", "action_pred"):
            return self.build_action_dataset(days)
        if kind in ("outcome_prediction", "outcome", "outcome_pred"):
            return self.build_outcome_dataset(days)
        if kind in ("plan_quality", "plan"):
            return self.build_plan_dataset(days)
        if kind in ("reasoning", "reasoning_chain"):
            return self.build_reasoning_dataset(days)
        if kind in ("correction", "corrections", "correction_learning"):
            return self.build_correction_dataset(days)
        return None

    def build_action_dataset(self, days: int = 30) -> Path:
        """Build (context → action) pairs for action-prediction training.

        Each row: state summary + goal → chosen action + whether it worked.
        Output: CSV with columns [context, goal, action, action_args, success]
        """
        out = self._dir / f"action_pred_{time.strftime('%Y%m%d_%H%M%S')}.csv"
        rows = 0

        with open(out, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["context", "goal", "action", "action_args", "success"])

            for entry in self._logger.iter_entries(days):
                if entry.get("type") == "episode_summary":
                    continue

                context = self._state_to_text(entry.get("world_state", {}))
                goal = entry.get("goal", "")
                action_dict = entry.get("action", {})
                action_name = action_dict.get("action", "unknown")
                action_args = json.dumps(
                    {k: v for k, v in action_dict.items() if k != "action"},
                    default=str,
                )
                success = entry.get("success", False)

                writer.writerow([context, goal, action_name, action_args, success])
                rows += 1

        print(f"[DatasetBuilder] action_pred: {rows} rows → {out}")
        return out

    def build_outcome_dataset(self, days: int = 30) -> Path:
        """Build (context + action → outcome) pairs for outcome prediction.

        Each row: state + goal + action → result + success.
        Output: CSV with columns [context, goal, action, result, success]
        """
        out = self._dir / f"outcome_pred_{time.strftime('%Y%m%d_%H%M%S')}.csv"
        rows = 0

        with open(out, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["context", "goal", "action", "result", "success"])

            for entry in self._logger.iter_entries(days):
                if entry.get("type") == "episode_summary":
                    continue

                context = self._state_to_text(entry.get("world_state", {}))
                goal = entry.get("goal", "")
                action_dict = entry.get("action", {})
                action_name = action_dict.get("action", "unknown")
                result = entry.get("result", "")
                success = entry.get("success", False)

                writer.writerow([context, goal, action_name, result, success])
                rows += 1

        print(f"[DatasetBuilder] outcome_pred: {rows} rows → {out}")
        return out

    def build_plan_dataset(self, days: int = 30) -> Path:
        """Build (goal → plan quality) pairs from episode summaries.

        Each row: goal, total steps taken, success, action sequence.
        Output: CSV with [goal, steps, success, action_sequence]
        """
        out = self._dir / f"plan_quality_{time.strftime('%Y%m%d_%H%M%S')}.csv"
        rows = 0

        with open(out, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["goal", "steps", "success", "action_sequence"])

            for entry in self._logger.iter_entries(days):
                if entry.get("type") != "episode_summary":
                    continue

                goal = entry.get("goal", "")
                steps = entry.get("total_steps", 0)
                success = entry.get("success", False)
                seq = ",".join(entry.get("action_types", []))

                writer.writerow([goal, steps, success, seq])
                rows += 1

        print(f"[DatasetBuilder] plan_quality: {rows} rows → {out}")
        return out

    def build_reasoning_dataset(self, days: int = 30) -> Path:
        """Build (goal + state → action chain) JSONL for reasoning model fine-tuning.

        Groups entries by goal into episodes, producing one JSONL row per episode
        with the full chain of (state, action, result) tuples.
        """
        out = self._dir / f"reasoning_{time.strftime('%Y%m%d_%H%M%S')}.jsonl"
        episodes: dict[str, list] = {}

        for entry in self._logger.iter_entries(days):
            if entry.get("type") == "episode_summary":
                continue
            goal = entry.get("goal", "")
            if not goal:
                continue
            episodes.setdefault(goal, []).append({
                "step": entry.get("step", 0),
                "context": self._state_to_text(entry.get("world_state", {})),
                "action": entry.get("action", {}),
                "result": entry.get("result", ""),
                "success": entry.get("success", False),
            })

        rows = 0
        with open(out, "w", encoding="utf-8") as f:
            for goal, steps in episodes.items():
                steps.sort(key=lambda s: s["step"])
                row = {"goal": goal, "chain": steps}
                f.write(json.dumps(row, default=str) + "\n")
                rows += 1

        print(f"[DatasetBuilder] reasoning: {rows} episodes → {out}")
        return out

    def build_correction_dataset(self, days: int = 30) -> Path:
        """Build user-correction examples for intent/correction learning.

        Output CSV columns:
            [input_text, previous_intent, corrected_intent]
        """
        out = self._dir / f"correction_{time.strftime('%Y%m%d_%H%M%S')}.csv"
        rows = 0

        with open(out, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["input_text", "previous_intent", "corrected_intent"])

            for entry in self._logger.iter_entries(days):
                if entry.get("type") != "user_correction":
                    continue
                writer.writerow([
                    entry.get("input_text", ""),
                    entry.get("previous_intent", ""),
                    entry.get("corrected_intent", ""),
                ])
                rows += 1

        print(f"[DatasetBuilder] correction: {rows} rows → {out}")
        return out

    def list_datasets(self) -> list[dict]:
        """Return metadata for all built datasets."""
        result = []
        for p in sorted(self._dir.iterdir()):
            if p.is_file():
                result.append({
                    "name": p.name,
                    "path": str(p),
                    "size_kb": round(p.stat().st_size / 1024, 1),
                    "modified": time.ctime(p.stat().st_mtime),
                })
        return result

    # ── Internals ────────────────────────────────────────────────

    @staticmethod
    def _state_to_text(state: dict) -> str:
        """Convert a compact world-state dict to a short text string."""
        parts = []
        if state.get("screen_summary"):
            parts.append(f"screen: {state['screen_summary']}")
        if state.get("camera_summary"):
            parts.append(f"camera: {state['camera_summary']}")
        if state.get("system_summary"):
            parts.append(f"system: {state['system_summary']}")
        if state.get("emotion"):
            emo = state["emotion"]
            if isinstance(emo, dict):
                parts.append(f"mood: {emo.get('mood', '?')}")
        if state.get("summary"):
            parts.append(state["summary"])
        return " | ".join(parts) if parts else "(no state)"
