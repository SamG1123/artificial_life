"""PCMDB: Probabilistic Cognitive Memory Database.

The research core is PCGM (Probabilistic Cue Graph Memory). It runs in the
engine (``engine/``, Rust), which also has its own storage; ``pcgm.py`` is a
readable version of the same maths that the tests compare it with. PCMDB adds
cue extraction, reconstruction and MQL. Neither layer uses an LLM. See DESIGN.md.
"""

from .db import PCMDB
from pcmdb_engine import PCMDBLocked, PCMDBReadOnly
from .embed import HashEmbedder
from .extract import CueExtractor
from .mql import MQLError, execute as mql
from .pcgm import CueGraph, PCGMParams
from .types import Cue, Hit, RecallResult, Trace

__all__ = [
    "PCMDB", "CueGraph", "PCGMParams", "CueExtractor",
    "HashEmbedder", "Cue", "Trace", "Hit", "RecallResult", "MQLError", "mql",
    "PCMDBLocked", "PCMDBReadOnly",
]
