"""
Proposal module for V3 Ceramic Inspection System.
Includes Unified Anomaly Energy Field, Multi-Cue Anomaly Proposer, and Nested Quota Manager.
"""

from .energy_field import UnifiedAnomalyField
from .proposer import MultiCueAnomalyProposer
from .quota_manager import NestedQuotaManager

__all__ = ["UnifiedAnomalyField", "MultiCueAnomalyProposer", "NestedQuotaManager"]
