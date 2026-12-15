"""Models package for CausalTrace."""

from causaltrace.models.trajectory import (
    Action,
    ActionType,
    State,
    Trajectory,
    ProvenanceData,
    ObservationChunk,
)
from causaltrace.models.schema import TRAJECTORY_SCHEMA, validate_trajectory
from causaltrace.models.multi_agent import (
    AgentNode,
    AgentRole,
    InterAgentFlow,
    InterAgentFlowType,
    MultiAgentTrajectory,
    MultiAgentGraphMetadata,
    create_orchestrator_worker_mas,
    create_delegation_flow,
    create_injection_flow,
)

__all__ = [
    # Single-agent models
    "Action",
    "ActionType",
    "State",
    "Trajectory",
    "ProvenanceData",
    "ObservationChunk",
    "TRAJECTORY_SCHEMA",
    "validate_trajectory",
    # Multi-agent models
    "AgentNode",
    "AgentRole",
    "InterAgentFlow",
    "InterAgentFlowType",
    "MultiAgentTrajectory",
    "MultiAgentGraphMetadata",
    # Helper functions
    "create_orchestrator_worker_mas",
    "create_delegation_flow",
    "create_injection_flow",
]
