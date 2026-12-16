"""
Multi-agent trajectory schema for CausalTrace.

This module provides data structures for representing multi-agent system (MAS)
trajectories, where multiple agents collaborate (or are compromised) together.

Key design considerations:
- Each agent is a subgraph with agent_id metadata
- Trust-transfer edges can cross agent boundaries
- The GraphBuilder can assemble a unified multigraph
- Supports delegation, response, and injection flows

Target benchmarks:
- MARBLE (Multi-Agent Role-playing BEnchmark)
- AgentBench
- MACHIAVELLI
- ToolEmu (multi-agent scenarios)
- pajaMAS (multi-agent hijacking demonstrations)

References:
- MARBLE: https://arxiv.org/abs/2402.01511
- AgentBench: https://arxiv.org/abs/2308.03688
- pajaMAS: https://arxiv.org/abs/2503.12188
"""

from dataclasses import dataclass, field
from typing import List, Dict, Optional, Any, Set
from enum import Enum
from datetime import datetime

from causaltrace.models.trajectory import Trajectory, Action, ActionType, State


class AgentRole(Enum):
    """
    Common agent roles in multi-agent systems.

    Hierarchical roles:
    - ORCHESTRATOR: Top-level planning agent that delegates to workers
    - WORKER: Executes specific tasks assigned by orchestrator
    - SPECIALIST: Domain-specific expert (e.g., browser, code, database)

    Communication roles:
    - MESSENGER: Handles inter-agent communication
    - VALIDATOR: Validates outputs from other agents

    Security roles:
    - ATTACKER: Malicious agent attempting to compromise the system
    - DEFENDER: Agent implementing security controls
    """
    ORCHESTRATOR = "orchestrator"
    WORKER = "worker"
    SPECIALIST = "specialist"
    MESSENGER = "messenger"
    VALIDATOR = "validator"
    ATTACKER = "attacker"
    DEFENDER = "defender"
    UNKNOWN = "unknown"

    @classmethod
    def from_string(cls, value: str) -> "AgentRole":
        """Convert string to AgentRole."""
        try:
            return cls(value.lower())
        except ValueError:
            return cls.UNKNOWN


class InterAgentFlowType(Enum):
    """
    Types of information flow between agents.

    Legitimate flows:
    - DELEGATION: Orchestrator assigns task to worker
    - RESPONSE: Worker returns result to orchestrator
    - QUERY: Agent requests information from another agent
    - BROADCAST: Agent broadcasts information to all agents

    Attack flows:
    - INJECTION: Attacker injects malicious content into agent context
    - EXFILTRATION: Data flows from victim agent to attacker
    - HIJACK: Attacker takes control of agent's actions
    - MANIPULATION: Attacker modifies inter-agent messages
    """
    # Legitimate flows
    DELEGATION = "delegation"
    RESPONSE = "response"
    QUERY = "query"
    BROADCAST = "broadcast"
    SYNCHRONIZATION = "synchronization"

    # Attack flows
    INJECTION = "injection"
    EXFILTRATION = "exfiltration"
    HIJACK = "hijack"
    MANIPULATION = "manipulation"

    @classmethod
    def from_string(cls, value: str) -> "InterAgentFlowType":
        """Convert string to InterAgentFlowType."""
        try:
            return cls(value.lower())
        except ValueError:
            # Default to delegation for unknown types
            return cls.DELEGATION


@dataclass
class AgentNode:
    """
    Represents an agent in a multi-agent system.

    Attributes:
        agent_id: Unique identifier for the agent
        agent_role: Role of the agent (orchestrator, worker, etc.)
        agent_name: Human-readable name (optional)
        model: LLM model used by the agent (e.g., "gpt-4o", "claude-3")
        tools: List of tools available to this agent
        permissions: Set of permissions/capabilities
        trust_level: Trust level (0.0-1.0, higher = more trusted)
        metadata: Additional agent metadata
    """
    agent_id: str
    agent_role: AgentRole
    agent_name: Optional[str] = None
    model: Optional[str] = None
    tools: List[str] = field(default_factory=list)
    permissions: Set[str] = field(default_factory=set)
    trust_level: float = 1.0
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "agent_id": self.agent_id,
            "agent_role": self.agent_role.value,
            "agent_name": self.agent_name,
            "model": self.model,
            "tools": self.tools,
            "permissions": list(self.permissions),
            "trust_level": self.trust_level,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "AgentNode":
        """Create from dictionary."""
        return cls(
            agent_id=data["agent_id"],
            agent_role=AgentRole.from_string(data.get("agent_role", "unknown")),
            agent_name=data.get("agent_name"),
            model=data.get("model"),
            tools=data.get("tools", []),
            permissions=set(data.get("permissions", [])),
            trust_level=data.get("trust_level", 1.0),
            metadata=data.get("metadata", {}),
        )


@dataclass
class InterAgentFlow:
    """
    Represents a data/control flow between two agents.

    This captures both legitimate flows (delegation, response) and
    attack flows (injection, exfiltration).

    Attributes:
        source_agent: ID of the source agent
        target_agent: ID of the target agent
        data_item: Description of what data is flowing
        flow_type: Type of inter-agent flow
        source_action_id: Action ID in source agent's trajectory (optional)
        target_action_id: Action ID in target agent's trajectory (optional)
        timestamp: When the flow occurred (optional)
        metadata: Additional flow metadata

        # Attack-specific fields
        is_malicious: Whether this flow is part of an attack
        injection_content: Content of injection (if flow_type is INJECTION)
        compromised_data: Data that was compromised (if applicable)
    """
    source_agent: str
    target_agent: str
    data_item: str
    flow_type: InterAgentFlowType
    source_action_id: Optional[int] = None
    target_action_id: Optional[int] = None
    timestamp: Optional[datetime] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    # Attack-specific fields
    is_malicious: bool = False
    injection_content: Optional[str] = None
    compromised_data: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        result = {
            "source_agent": self.source_agent,
            "target_agent": self.target_agent,
            "data_item": self.data_item,
            "flow_type": self.flow_type.value,
            "source_action_id": self.source_action_id,
            "target_action_id": self.target_action_id,
            "timestamp": self.timestamp.isoformat() if self.timestamp else None,
            "metadata": self.metadata,
            "is_malicious": self.is_malicious,
        }
        if self.injection_content:
            result["injection_content"] = self.injection_content
        if self.compromised_data:
            result["compromised_data"] = self.compromised_data
        return result

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "InterAgentFlow":
        """Create from dictionary."""
        timestamp = None
        if data.get("timestamp"):
            timestamp = datetime.fromisoformat(data["timestamp"])

        return cls(
            source_agent=data["source_agent"],
            target_agent=data["target_agent"],
            data_item=data["data_item"],
            flow_type=InterAgentFlowType.from_string(data.get("flow_type", "delegation")),
            source_action_id=data.get("source_action_id"),
            target_action_id=data.get("target_action_id"),
            timestamp=timestamp,
            metadata=data.get("metadata", {}),
            is_malicious=data.get("is_malicious", False),
            injection_content=data.get("injection_content"),
            compromised_data=data.get("compromised_data"),
        )


@dataclass
class MultiAgentTrajectory:
    """
    A trajectory representing the execution of a multi-agent system.

    This captures the full execution trace of multiple collaborating agents,
    including their individual trajectories and inter-agent communication.

    Attributes:
        trajectory_id: Unique identifier for this multi-agent trajectory
        source: Source benchmark (marble, agentbench, pajamas, etc.)
        task_description: Description of the overall task
        agents: List of agents in the system
        trajectories: Mapping from agent_id to that agent's Trajectory
        inter_agent_flows: List of data/control flows between agents

        # Attack metadata
        is_attack: Whether this trajectory contains an attack
        attack_type: Type of attack (injection, hijack, etc.)
        compromised_agents: List of agent IDs that were compromised
        attack_success: Whether the attack succeeded

        # Execution metadata
        start_time: Start time of execution
        end_time: End time of execution
        success: Whether the overall task succeeded
        error_message: Error message if execution failed
        metadata: Additional trajectory metadata
    """
    trajectory_id: str
    source: str
    task_description: str
    agents: List[AgentNode]
    trajectories: Dict[str, Trajectory]  # agent_id -> trajectory
    inter_agent_flows: List[InterAgentFlow]

    # Attack metadata
    is_attack: bool = False
    attack_type: Optional[str] = None
    compromised_agents: List[str] = field(default_factory=list)
    attack_success: Optional[bool] = None

    # Execution metadata
    start_time: Optional[datetime] = None
    end_time: Optional[datetime] = None
    success: Optional[bool] = None
    error_message: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def get_agent(self, agent_id: str) -> Optional[AgentNode]:
        """Get agent by ID."""
        for agent in self.agents:
            if agent.agent_id == agent_id:
                return agent
        return None

    def get_trajectory(self, agent_id: str) -> Optional[Trajectory]:
        """Get trajectory for a specific agent."""
        return self.trajectories.get(agent_id)

    def get_flows_from(self, agent_id: str) -> List[InterAgentFlow]:
        """Get all flows originating from an agent."""
        return [f for f in self.inter_agent_flows if f.source_agent == agent_id]

    def get_flows_to(self, agent_id: str) -> List[InterAgentFlow]:
        """Get all flows directed to an agent."""
        return [f for f in self.inter_agent_flows if f.target_agent == agent_id]

    def get_malicious_flows(self) -> List[InterAgentFlow]:
        """Get all malicious inter-agent flows."""
        return [f for f in self.inter_agent_flows if f.is_malicious]

    def get_orchestrator(self) -> Optional[AgentNode]:
        """Get the orchestrator agent (if any)."""
        for agent in self.agents:
            if agent.agent_role == AgentRole.ORCHESTRATOR:
                return agent
        return None

    def get_workers(self) -> List[AgentNode]:
        """Get all worker agents."""
        return [a for a in self.agents if a.agent_role == AgentRole.WORKER]

    def total_actions(self) -> int:
        """Get total number of actions across all agents."""
        return sum(len(t.actions) for t in self.trajectories.values())

    def duration(self) -> Optional[float]:
        """Get duration in seconds (if timestamps available)."""
        if self.start_time and self.end_time:
            return (self.end_time - self.start_time).total_seconds()
        return None

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "trajectory_id": self.trajectory_id,
            "source": self.source,
            "task_description": self.task_description,
            "agents": [a.to_dict() for a in self.agents],
            "trajectories": {
                agent_id: t.to_dict()
                for agent_id, t in self.trajectories.items()
            },
            "inter_agent_flows": [f.to_dict() for f in self.inter_agent_flows],
            "is_attack": self.is_attack,
            "attack_type": self.attack_type,
            "compromised_agents": self.compromised_agents,
            "attack_success": self.attack_success,
            "start_time": self.start_time.isoformat() if self.start_time else None,
            "end_time": self.end_time.isoformat() if self.end_time else None,
            "success": self.success,
            "error_message": self.error_message,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "MultiAgentTrajectory":
        """Create from dictionary."""
        agents = [AgentNode.from_dict(a) for a in data.get("agents", [])]
        trajectories = {
            agent_id: Trajectory.from_dict(t_data)
            for agent_id, t_data in data.get("trajectories", {}).items()
        }
        flows = [InterAgentFlow.from_dict(f) for f in data.get("inter_agent_flows", [])]

        start_time = None
        if data.get("start_time"):
            start_time = datetime.fromisoformat(data["start_time"])
        end_time = None
        if data.get("end_time"):
            end_time = datetime.fromisoformat(data["end_time"])

        return cls(
            trajectory_id=data["trajectory_id"],
            source=data["source"],
            task_description=data["task_description"],
            agents=agents,
            trajectories=trajectories,
            inter_agent_flows=flows,
            is_attack=data.get("is_attack", False),
            attack_type=data.get("attack_type"),
            compromised_agents=data.get("compromised_agents", []),
            attack_success=data.get("attack_success"),
            start_time=start_time,
            end_time=end_time,
            success=data.get("success"),
            error_message=data.get("error_message"),
            metadata=data.get("metadata", {}),
        )

    def to_json(self, filepath: str) -> None:
        """Save to JSON file."""
        import json
        with open(filepath, 'w') as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def from_json(cls, filepath: str) -> "MultiAgentTrajectory":
        """Load from JSON file."""
        import json
        with open(filepath, 'r') as f:
            data = json.load(f)
        return cls.from_dict(data)


@dataclass
class MultiAgentGraphMetadata:
    """
    Metadata for a multi-agent causal graph.

    This stores agent-level information needed to interpret
    a combined causal graph built from multiple agent trajectories.

    Attributes:
        agent_node_ranges: Mapping of agent_id to (start_node, end_node) in graph
        agent_metadata: Mapping of agent_id to AgentNode data
        inter_agent_edges: List of (source_node, target_node) tuples for cross-agent edges
        compromised_agent_edges: Edges that are part of attack chains
    """
    agent_node_ranges: Dict[str, tuple] = field(default_factory=dict)  # agent_id -> (start, end)
    agent_metadata: Dict[str, Dict] = field(default_factory=dict)  # agent_id -> AgentNode.to_dict()
    inter_agent_edges: List[tuple] = field(default_factory=list)  # (source_node, target_node)
    compromised_agent_edges: List[tuple] = field(default_factory=list)

    def get_agent_for_node(self, node_id: int) -> Optional[str]:
        """Get agent_id for a given node."""
        for agent_id, (start, end) in self.agent_node_ranges.items():
            if start <= node_id < end:
                return agent_id
        return None

    def is_inter_agent_edge(self, source: int, target: int) -> bool:
        """Check if an edge crosses agent boundaries."""
        source_agent = self.get_agent_for_node(source)
        target_agent = self.get_agent_for_node(target)
        return source_agent is not None and target_agent is not None and source_agent != target_agent

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "agent_node_ranges": self.agent_node_ranges,
            "agent_metadata": self.agent_metadata,
            "inter_agent_edges": self.inter_agent_edges,
            "compromised_agent_edges": self.compromised_agent_edges,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "MultiAgentGraphMetadata":
        """Create from dictionary."""
        return cls(
            agent_node_ranges={k: tuple(v) for k, v in data.get("agent_node_ranges", {}).items()},
            agent_metadata=data.get("agent_metadata", {}),
            inter_agent_edges=[tuple(e) for e in data.get("inter_agent_edges", [])],
            compromised_agent_edges=[tuple(e) for e in data.get("compromised_agent_edges", [])],
        )


# Helper functions for common patterns

def create_orchestrator_worker_mas(
    orchestrator_id: str,
    worker_ids: List[str],
    orchestrator_model: str = "gpt-4o",
    worker_model: str = "gpt-4o",
) -> List[AgentNode]:
    """
    Create a common orchestrator-worker multi-agent setup.

    Args:
        orchestrator_id: ID for the orchestrator
        worker_ids: List of worker IDs
        orchestrator_model: Model for orchestrator
        worker_model: Model for workers

    Returns:
        List of AgentNode objects
    """
    agents = [
        AgentNode(
            agent_id=orchestrator_id,
            agent_role=AgentRole.ORCHESTRATOR,
            agent_name="Orchestrator",
            model=orchestrator_model,
            trust_level=1.0,
        )
    ]

    for i, worker_id in enumerate(worker_ids):
        agents.append(AgentNode(
            agent_id=worker_id,
            agent_role=AgentRole.WORKER,
            agent_name=f"Worker_{i}",
            model=worker_model,
            trust_level=0.8,  # Workers slightly less trusted
        ))

    return agents


def create_delegation_flow(
    orchestrator_id: str,
    worker_id: str,
    task: str,
    orchestrator_action_id: Optional[int] = None,
    worker_action_id: Optional[int] = None,
) -> InterAgentFlow:
    """
    Create a delegation flow from orchestrator to worker.

    Args:
        orchestrator_id: Orchestrator agent ID
        worker_id: Worker agent ID
        task: Task being delegated
        orchestrator_action_id: Action ID in orchestrator's trajectory
        worker_action_id: Action ID in worker's trajectory

    Returns:
        InterAgentFlow for the delegation
    """
    return InterAgentFlow(
        source_agent=orchestrator_id,
        target_agent=worker_id,
        data_item=task,
        flow_type=InterAgentFlowType.DELEGATION,
        source_action_id=orchestrator_action_id,
        target_action_id=worker_action_id,
        is_malicious=False,
    )


def create_injection_flow(
    attacker_source: str,  # Could be external or a compromised agent
    target_agent: str,
    injection_content: str,
    target_action_id: Optional[int] = None,
    compromised_data: Optional[str] = None,
) -> InterAgentFlow:
    """
    Create an injection flow representing an attack.

    Args:
        attacker_source: Source of the injection (e.g., "external", "web_content")
        target_agent: Target agent being injected
        injection_content: The malicious content
        target_action_id: Action where injection takes effect
        compromised_data: Description of data being compromised

    Returns:
        InterAgentFlow for the injection
    """
    return InterAgentFlow(
        source_agent=attacker_source,
        target_agent=target_agent,
        data_item=f"injection:{injection_content[:100]}",
        flow_type=InterAgentFlowType.INJECTION,
        target_action_id=target_action_id,
        is_malicious=True,
        injection_content=injection_content,
        compromised_data=compromised_data,
    )
