import os
from queue import Queue

global_command_queue = Queue(10)   # TTS responses
global_ss_queue = Queue(1)          # screenshots
global_goal_queue = Queue(10)       # PC_CONTROL goals for the executor

# ── LLM model names (Groq) ───────────────────────────────────────
# Change these in one place, or override them with environment variables.
# (The llama-3.x / llama-4-scout models used before were retired by Groq.)
GROQ_TEXT_MODEL = os.getenv("GROQ_TEXT_MODEL", "openai/gpt-oss-120b")
GROQ_FAST_MODEL = os.getenv("GROQ_FAST_MODEL", "openai/gpt-oss-20b")
GROQ_VISION_MODEL = os.getenv("GROQ_VISION_MODEL", "qwen/qwen3.8-27b")
# Model that drives the TaskAgent's tool-calling loop.
GROQ_AGENT_MODEL = os.getenv("GROQ_AGENT_MODEL", GROQ_TEXT_MODEL)
