"""
Alignment module for V3 Ceramic Inspection System.
Includes Coarse SIFT RANSAC Aligner and Alignment Quality Assessor State Machine.
"""

from .coarse_aligner import CoarseAffineAligner
from .quality_gate import AlignmentQualityAssessor, AlignmentStatus

__all__ = ["CoarseAffineAligner", "AlignmentQualityAssessor", "AlignmentStatus"]
