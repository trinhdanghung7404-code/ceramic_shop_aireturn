"""
Preprocessing module for V3 Ceramic Inspection System.
Minimal standardized preprocessing with clean background preservation.
"""

from .normalizer import CanvasNormalizer, canvas_bbox_to_raw, raw_bbox_to_canvas

__all__ = ["CanvasNormalizer", "canvas_bbox_to_raw", "raw_bbox_to_canvas"]
