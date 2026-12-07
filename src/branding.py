"""Paths and inline image URLs for the supplied portfolio branding."""

from base64 import b64encode
from functools import lru_cache
from pathlib import Path

from src.config import ROOT

MARK = ROOT / "assets" / "great-learning-mark.png"
WORDMARK = ROOT / "assets" / "great-learning-wordmark.png"


@lru_cache(maxsize=2)
def image_url(path: Path) -> str:
    return "data:image/png;base64," + b64encode(path.read_bytes()).decode("ascii")
