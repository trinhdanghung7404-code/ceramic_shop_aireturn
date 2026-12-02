"""
V3 Multimodal Ceramic Inspection Package.
Adheres strictly to CERAMIC_V3_ARCHITECTURE_DESIGN(6).md.
"""

from .pipeline_v3_b import ReferencePipelineV3B
from .pipeline_v3 import ReferencePipelineV3

__all__ = ["ReferencePipelineV3B", "ReferencePipelineV3"]
