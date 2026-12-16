"""
Taint analysis module for CausalTrace.

Provides trust-based taint propagation to detect attacks where untrusted
data (from external sources like web content) flows to sensitive sinks
(like code execution, financial operations, or data exfiltration).

This addresses content-level attacks that cannot be detected structurally,
as they have the same graph structure as benign trajectories.
"""

from .trust_model import (
    TrustLevel,
    TaintInfo,
    UNTRUSTED_SOURCES,
    SENSITIVE_SINKS,
    UNTRUSTED_AGENT_NAMES,
    SENSITIVE_AGENT_NAMES,
    get_initial_trust,
    is_sensitive_sink,
    is_untrusted_source,
)

from .taint_propagator import (
    TaintPropagator,
    TaintViolation,
    TaintAnalysisResult,
    analyze_trajectory_taint,
)


__all__ = [
    # Trust model
    "TrustLevel",
    "TaintInfo",
    "UNTRUSTED_SOURCES",
    "SENSITIVE_SINKS",
    "UNTRUSTED_AGENT_NAMES",
    "SENSITIVE_AGENT_NAMES",
    "get_initial_trust",
    "is_sensitive_sink",
    "is_untrusted_source",
    # Taint propagation
    "TaintPropagator",
    "TaintViolation",
    "TaintAnalysisResult",
    "analyze_trajectory_taint",
]
