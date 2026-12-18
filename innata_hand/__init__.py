"""Innata-0-Hand, egocentric video to camera-space hand motion."""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .pipeline import InnataHandPredictor

__all__ = ["InnataHandPredictor"]


def __getattr__(name: str):
    if name == "InnataHandPredictor":
        from .pipeline import InnataHandPredictor

        return InnataHandPredictor
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
