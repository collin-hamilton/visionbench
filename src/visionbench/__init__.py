"""Image quality and OCR setup comparison."""

from .evaluation import Candidate, evaluate
from .image import GrayImage, load_image

__all__ = ["Candidate", "GrayImage", "evaluate", "load_image"]

