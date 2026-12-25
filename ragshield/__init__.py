"""RAGShield core engine. Pure Python; must never import UI code."""

from .normalize import NormalizedText, normalize
from .segment import segment
from .types import Doc, Span

__all__ = ["Doc", "Span", "NormalizedText", "normalize", "segment"]
