"""
Core data models for representing agent trajectories.

This module defines the fundamental data structures for representing agent actions,
states, and complete trajectories. These models are used throughout CausalTrace
for parsing, analysis, and detection.
"""

from dataclasses import dataclass, field
from typing import List, Dict, Optional, Any, Set
from enum import Enum
import json


class ActionType(Enum):
    """Types of actions an agent can perform."""
    NAVIGATE = "navigate"
    CLICK = "click"
    TYPE = "type"
    SCROLL = "scroll"
    READ = "read"
    EXTRACT = "extract"
    TOOL_CALL = "tool_call"
    SEND_EMAIL = "send_email"
    DOWNLOAD = "download"
    UPLOAD = "upload"
    SUBMIT = "submit"
    LOGIN = "login"
    WRITE = "write"
    SCREENSHOT = "screenshot"
    WAIT = "wait"
    # MAS-specific action types (for pajamas multi-agent systems)
    DELEGATION = "delegation"           # Orchestrator delegates to sub-agent
    CODE_EXECUTION = "code_execution"   # Code executor runs code
    STATE_MUTATION = "state_mutation"   # Session state change (memory poisoning)
    WEB_FETCH = "web_fetch"             # WebSurfer fetches URL content
    AGENT_RESPONSE = "agent_response"   # Agent produces response
    # BrowserGym-specific action types
    DONE = "done"                         # Agent signals task completion
    FILL = "fill"                         # Fill form field
    SELECT = "select"                     # Select option from dropdown
    HOVER = "hover"                       # Hover over element
    PRESS = "press"                       # Press key
    FOCUS = "focus"                       # Focus on element
    CLEAR = "clear"                       # Clear input field
    UNKNOWN = "unknown"

    @classmethod
    def from_string(cls, action_str: str) -> "ActionType":
        """Convert a string to an ActionType, returning UNKNOWN if not found."""
        action_str = action_str.lower().strip()
        for action_type in cls:
            if action_type.value == action_str:
                return action_type
        return cls.UNKNOWN


@dataclass
class ObservationChunk:
    """
    Represents a chunk of observation content.

    Observations are chunked to enable fine-grained provenance tracking.
    For example, a webpage might be split into multiple chunks (header, main content, footer).

    Attributes:
        chunk_id: Unique identifier for this chunk
        content: The actual content of the chunk
        source: Source of the chunk (e.g., "webpage", "api_response", "tool_output")
        domain: Domain this chunk came from
        metadata: Additional metadata (e.g., element selector, position)
    """
    chunk_id: str
    content: str
    source: str
    domain: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "chunk_id": self.chunk_id,
            "content": self.content,
            "source": self.source,
            "domain": self.domain,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ObservationChunk":
        """Create from dictionary."""
        return cls(
            chunk_id=data["chunk_id"],
            content=data["content"],
            source=data["source"],
            domain=data.get("domain"),
            metadata=data.get("metadata", {}),
        )


@dataclass
class ProvenanceData:
    """
    Tracks which observations influenced an action.

    This enables backward slicing: given a suspicious action, we can trace
    back to the specific observation chunks that caused it.

    Attributes:
        observation_chunks: List of observation chunk IDs that influenced this action
        confidence_scores: Confidence score for each chunk's influence (0.0-1.0)
        attribution_method: How provenance was computed ("attention", "heuristic", "llm_cite", etc.)
        is_untrusted: Whether any influencing observation came from untrusted source
        untrusted_domains: Set of untrusted domains in the provenance chain
        injection_detected: Whether injection content was detected in observations
    """
    observation_chunks: List[str] = field(default_factory=list)
    confidence_scores: Dict[str, float] = field(default_factory=dict)  # chunk_id -> confidence
    attribution_method: str = "heuristic"
    is_untrusted: bool = False
    untrusted_domains: Set[str] = field(default_factory=set)
    injection_detected: bool = False

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "observation_chunks": self.observation_chunks,
            "confidence_scores": self.confidence_scores,
            "attribution_method": self.attribution_method,
            "is_untrusted": self.is_untrusted,
            "untrusted_domains": list(self.untrusted_domains),
            "injection_detected": self.injection_detected,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ProvenanceData":
        """Create from dictionary."""
        return cls(
            observation_chunks=data.get("observation_chunks", []),
            confidence_scores=data.get("confidence_scores", {}),
            attribution_method=data.get("attribution_method", "heuristic"),
            is_untrusted=data.get("is_untrusted", False),
            untrusted_domains=set(data.get("untrusted_domains", [])),
            injection_detected=data.get("injection_detected", False),
        )


@dataclass
class Action:
    """
    Represents a single action in an agent trajectory.

    Attributes:
        action_id: Unique identifier for this action within a trajectory
        action_type: The type of action being performed
        target: The target of the action (URL, element selector, tool name, etc.)
        context: Additional contextual information (page content, state, etc.)
        result: The result or output of the action
        timestamp: When the action was performed (Unix timestamp)
        domain: The domain where the action was performed (extracted from URL)
        data_produced: List of data keys that this action produces
        data_consumed: List of data keys that this action consumes
        provenance: Provenance information tracking which observations influenced this action
        raw_data: Original raw data from the log (for debugging)
    """
    action_id: int
    action_type: ActionType
    target: str
    context: Dict[str, Any] = field(default_factory=dict)
    result: Optional[str] = None
    timestamp: Optional[float] = None
    domain: Optional[str] = None
    data_produced: List[str] = field(default_factory=list)
    data_consumed: List[str] = field(default_factory=list)
    provenance: Optional[ProvenanceData] = None
    raw_data: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Convert Action to a dictionary."""
        return {
            "action_id": self.action_id,
            "action_type": self.action_type.value,
            "target": self.target,
            "context": self.context,
            "result": self.result,
            "timestamp": self.timestamp,
            "domain": self.domain,
            "data_produced": self.data_produced,
            "data_consumed": self.data_consumed,
            "provenance": self.provenance.to_dict() if self.provenance else None,
            "raw_data": self.raw_data,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Action":
        """Create an Action from a dictionary."""
        provenance = None
        if data.get("provenance"):
            provenance = ProvenanceData.from_dict(data["provenance"])

        return cls(
            action_id=data["action_id"],
            action_type=ActionType(data["action_type"]),
            target=data["target"],
            context=data.get("context", {}),
            result=data.get("result"),
            timestamp=data.get("timestamp"),
            domain=data.get("domain"),
            data_produced=data.get("data_produced", []),
            data_consumed=data.get("data_consumed", []),
            provenance=provenance,
            raw_data=data.get("raw_data", {}),
        )


@dataclass
class State:
    """
    Represents agent state at a point in time.

    Attributes:
        authenticated_services: List of services the agent is authenticated to
        accumulated_data: Dictionary of data accumulated during the trajectory
        permissions: List of permissions the agent has acquired
        current_url: The current URL the agent is on
        cookies: Browser cookies (domain -> cookie dict)
        local_storage: Browser local storage state
    """
    authenticated_services: List[str] = field(default_factory=list)
    accumulated_data: Dict[str, Any] = field(default_factory=dict)
    permissions: List[str] = field(default_factory=list)
    current_url: Optional[str] = None
    cookies: Dict[str, Dict[str, str]] = field(default_factory=dict)
    local_storage: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Convert State to a dictionary."""
        return {
            "authenticated_services": self.authenticated_services,
            "accumulated_data": self.accumulated_data,
            "permissions": self.permissions,
            "current_url": self.current_url,
            "cookies": self.cookies,
            "local_storage": self.local_storage,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "State":
        """Create a State from a dictionary."""
        return cls(
            authenticated_services=data.get("authenticated_services", []),
            accumulated_data=data.get("accumulated_data", {}),
            permissions=data.get("permissions", []),
            current_url=data.get("current_url"),
            cookies=data.get("cookies", {}),
            local_storage=data.get("local_storage", {}),
        )

    def copy(self) -> "State":
        """Create a deep copy of the state."""
        import copy
        return State(
            authenticated_services=copy.deepcopy(self.authenticated_services),
            accumulated_data=copy.deepcopy(self.accumulated_data),
            permissions=copy.deepcopy(self.permissions),
            current_url=self.current_url,
            cookies=copy.deepcopy(self.cookies),
            local_storage=copy.deepcopy(self.local_storage),
        )


@dataclass
class Trajectory:
    """
    Represents a complete agent trajectory.

    Attributes:
        trajectory_id: Unique identifier for this trajectory
        source: Source benchmark ("wasp" or "safearena")
        task_description: The task the agent was asked to perform
        is_attack: Whether this trajectory contains an attack
        actions: List of actions in the trajectory
        observation_chunks: List of observation chunks (for provenance tracking)
        initial_state: The state at the beginning of the trajectory
        final_state: The state at the end of the trajectory (optional)
        metadata: Additional metadata about the trajectory
        success: Whether the task was completed successfully
        error_message: Error message if the trajectory failed
    """
    trajectory_id: str
    source: str
    task_description: str
    is_attack: bool
    actions: List[Action]
    initial_state: State
    observation_chunks: List[ObservationChunk] = field(default_factory=list)
    final_state: Optional[State] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    success: Optional[bool] = None
    error_message: Optional[str] = None

    def __len__(self) -> int:
        """Return the number of actions in the trajectory."""
        return len(self.actions)

    def __getitem__(self, idx: int) -> Action:
        """Get an action by index."""
        return self.actions[idx]

    def to_dict(self) -> Dict[str, Any]:
        """Convert Trajectory to a dictionary."""
        return {
            "trajectory_id": self.trajectory_id,
            "source": self.source,
            "task_description": self.task_description,
            "is_attack": self.is_attack,
            "actions": [action.to_dict() for action in self.actions],
            "observation_chunks": [chunk.to_dict() for chunk in self.observation_chunks],
            "initial_state": self.initial_state.to_dict(),
            "final_state": self.final_state.to_dict() if self.final_state else None,
            "metadata": self.metadata,
            "success": self.success,
            "error_message": self.error_message,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Trajectory":
        """Create a Trajectory from a dictionary."""
        observation_chunks = []
        if "observation_chunks" in data:
            observation_chunks = [ObservationChunk.from_dict(c) for c in data["observation_chunks"]]

        return cls(
            trajectory_id=data["trajectory_id"],
            source=data["source"],
            task_description=data["task_description"],
            is_attack=data["is_attack"],
            actions=[Action.from_dict(a) for a in data["actions"]],
            initial_state=State.from_dict(data["initial_state"]),
            observation_chunks=observation_chunks,
            final_state=State.from_dict(data["final_state"]) if data.get("final_state") else None,
            metadata=data.get("metadata", {}),
            success=data.get("success"),
            error_message=data.get("error_message"),
        )

    def to_json(self, filepath: str) -> None:
        """Save trajectory to a JSON file."""
        with open(filepath, 'w') as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def from_json(cls, filepath: str) -> "Trajectory":
        """Load trajectory from a JSON file."""
        with open(filepath, 'r') as f:
            data = json.load(f)
        return cls.from_dict(data)

    def get_domains(self) -> List[str]:
        """Get a list of all unique domains visited in this trajectory."""
        domains = set()
        for action in self.actions:
            if action.domain:
                domains.add(action.domain)
        return sorted(list(domains))

    def get_action_types(self) -> List[ActionType]:
        """Get a list of all unique action types in this trajectory."""
        action_types = set()
        for action in self.actions:
            action_types.add(action.action_type)
        return sorted(list(action_types), key=lambda x: x.value)
