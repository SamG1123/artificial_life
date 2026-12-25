"""Cue embedders.

PCMDB accepts any object with ``encode(text) -> np.ndarray`` (unit length).
The agent passes its sentence-transformers embedder when that is installed,
which lets cues match by meaning ("car" ~ "vehicle"). Without it, this
character-trigram embedder still matches typos and word forms
("pythn" ~ "python", "meetings" ~ "meeting"), fully offline.
"""

from __future__ import annotations

import hashlib

import numpy as np


class HashEmbedder:
    backend = "hash-trigram"
    cheap = True        # quicker to recompute than to store

    def __init__(self, dim: int = 512):
        self.dim = dim

    def _bucket(self, gram: str) -> tuple[int, float]:
        digest = hashlib.blake2b(gram.encode("utf-8"), digest_size=8).digest()
        idx = int.from_bytes(digest[:4], "little") % self.dim
        sign = 1.0 if digest[4] & 1 else -1.0
        return idx, sign

    def encode(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float32)
        text = (text or "").lower().strip()
        if not text:
            return vec
        for word in text.split():
            padded = f"#{word}#"
            for i in range(len(padded) - 2):
                idx, sign = self._bucket(padded[i:i + 3])
                # Typos rarely touch the first letters, so the opening
                # trigram counts double: "priyaa"~"priya" but not "river"~"driver".
                vec[idx] += sign * (2.0 if i == 0 else 1.0)
        norm = float(np.linalg.norm(vec))
        if norm > 0:
            vec /= norm
        return vec


def default_threshold(embedder) -> float:
    """Minimum cosine similarity for a fuzzy cue match with this embedder."""
    backend = str(getattr(embedder, "backend", "")).lower()
    if "sentence" in backend:
        return 0.62
    return 0.70
