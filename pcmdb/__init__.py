"""PCMDB: Probabilistic Cognitive Memory Database.

The research core is PCGM (Probabilistic Cue Graph Memory, ``pcgm.py``).
PCMDB adds cue extraction, persistence, consolidation, reconstruction and
MQL around it. Neither layer uses an LLM. See DESIGN.md.
"""

from .db import PCMDB
from .embed import HashEmbedder
from .extract import CueExtractor
from .lock import PCMDBLocked, PCMDBReadOnly
from .mql import MQLError, execute as mql
from .pcgm import CueGraph, PCGMParams
from .types import Cue, Hit, RecallResult, Trace

__all__ = [
    "PCMDB", "CueGraph", "PCGMParams", "CueExtractor",
    "HashEmbedder", "Cue", "Trace", "Hit", "RecallResult", "MQLError", "mql",
    "PCMDBLocked", "PCMDBReadOnly",
]
