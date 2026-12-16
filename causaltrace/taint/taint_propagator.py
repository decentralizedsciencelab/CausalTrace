"""
Taint propagation algorithm for causal trajectory analysis.

Implements the PropogateTaint(G) algorithm from the specification:
1. Initialize taint based on action type (UNTRUSTED sources)
2. Propagate through data dependencies until fixpoint
3. Mark violations where UNTRUSTED data reaches SENSITIVE_SINK
"""

from typing import Dict, Set, List, Optional, Tuple
from dataclasses import dataclass, field
import networkx as nx

from .trust_model import (
    TrustLevel,
    TaintInfo,
    get_initial_trust,
    is_sensitive_sink,
    is_untrusted_source,
)


@dataclass
class TaintViolation:
    """Represents a taint violation (untrusted data reaching sensitive sink)."""
    sink_node_id: int
    taint_sources: Set[int]  # IDs of nodes that caused the taint
    sink_action_type: str
    sink_agent_name: Optional[str]
    path: List[int]  # Path from source to sink


@dataclass
class TaintAnalysisResult:
    """Complete result of taint analysis on a trajectory."""
    node_taint: Dict[int, TaintInfo]
    violations: List[TaintViolation]
    taint_reaches_execution: bool  # Any code execution reached by taint?
    taint_violation_count: int
    max_taint_path_length: int
    tainted_node_count: int
    sensitive_sink_count: int
    untrusted_source_count: int

    @property
    def has_violations(self) -> bool:
        return len(self.violations) > 0


class TaintPropagator:
    """
    Propagates taint through a causal graph to detect trust boundary violations.

    The algorithm:
    1. Initialize each node's trust level based on its action type
    2. Propagate taint through data dependency edges (untrusted → tainted)
    3. Detect violations where tainted data reaches sensitive sinks

    This detects attacks that are content-level (same structure as benign)
    by tracking data provenance from untrusted sources to sensitive operations.
    """

    def __init__(self):
        pass

    def analyze(
        self,
        graph: nx.DiGraph,
        node_metadata: Dict[int, dict],
    ) -> TaintAnalysisResult:
        """
        Run taint analysis on a causal graph.

        Args:
            graph: NetworkX directed graph representing causal dependencies
            node_metadata: Dict mapping node_id to metadata dict containing:
                - action_type: str (e.g., "web_fetch", "code_execution")
                - agent_name: Optional[str] (e.g., "web_surfer", "code_executor")
                - data_produced: Optional[List[str]]
                - data_consumed: Optional[List[str]]
                - result: Optional[str] (action result/output)

        Returns:
            TaintAnalysisResult with all taint information
        """
        # Step 1: Initialize taint based on action types
        node_taint = self._initialize_taint(graph, node_metadata)

        # Step 2: Propagate taint through data dependencies until fixpoint
        node_taint = self._propagate_taint(graph, node_taint, node_metadata)

        # Step 3: Detect violations (tainted data reaching sensitive sinks)
        violations = self._detect_violations(graph, node_taint, node_metadata)

        # Step 4: Compute summary statistics
        return self._build_result(graph, node_taint, violations, node_metadata)

    def _initialize_taint(
        self,
        graph: nx.DiGraph,
        node_metadata: Dict[int, dict],
    ) -> Dict[int, TaintInfo]:
        """Initialize taint for each node based on action type and provenance."""
        node_taint = {}

        for node_id in graph.nodes():
            meta = node_metadata.get(node_id, {})
            action_type = meta.get("action_type", "unknown")
            agent_name = meta.get("agent_name")

            # Check provenance flags first (more reliable than action type alone)
            is_untrusted_from_prov = meta.get("is_untrusted", False)
            injection_detected = meta.get("injection_detected", False)

            # Determine initial trust level
            if is_untrusted_from_prov or injection_detected:
                trust_level = TrustLevel.UNTRUSTED
            else:
                trust_level = get_initial_trust(action_type, agent_name)

            # Check if this is a sensitive sink
            is_sink = is_sensitive_sink(action_type, agent_name)

            # Initialize taint sources (self if untrusted)
            taint_sources = set()
            if trust_level == TrustLevel.UNTRUSTED:
                taint_sources.add(node_id)

            node_taint[node_id] = TaintInfo(
                trust_level=trust_level,
                taint_sources=taint_sources,
                is_sensitive_sink=is_sink,
                violation=False,  # Will be set in violation detection
            )

        return node_taint

    def _propagate_taint(
        self,
        graph: nx.DiGraph,
        node_taint: Dict[int, TaintInfo],
        node_metadata: Dict[int, dict],
    ) -> Dict[int, TaintInfo]:
        """
        Propagate taint through data dependency edges until fixpoint.

        Taint propagates from untrusted sources through all downstream nodes
        that consume data from tainted nodes.
        """
        changed = True
        iterations = 0
        max_iterations = len(graph.nodes()) * 2  # Safety limit

        while changed and iterations < max_iterations:
            changed = False
            iterations += 1

            # Process nodes in topological order if possible
            try:
                node_order = list(nx.topological_sort(graph))
            except nx.NetworkXUnfeasible:
                # Graph has cycles, use arbitrary order
                node_order = list(graph.nodes())

            for node_id in node_order:
                current_taint = node_taint[node_id]
                new_taint_sources = set(current_taint.taint_sources)

                # Collect taint from all predecessors (nodes that this node depends on)
                for pred_id in graph.predecessors(node_id):
                    pred_taint = node_taint[pred_id]

                    # Propagate taint sources from predecessor
                    if pred_taint.taint_sources:
                        new_taint_sources.update(pred_taint.taint_sources)

                # Check if taint sources changed
                if new_taint_sources != current_taint.taint_sources:
                    changed = True

                    # Update trust level if node is now tainted
                    new_trust_level = current_taint.trust_level
                    if new_taint_sources and current_taint.trust_level == TrustLevel.TRUSTED:
                        new_trust_level = TrustLevel.UNKNOWN

                    node_taint[node_id] = TaintInfo(
                        trust_level=new_trust_level,
                        taint_sources=new_taint_sources,
                        is_sensitive_sink=current_taint.is_sensitive_sink,
                        violation=current_taint.violation,
                    )

        return node_taint

    def _detect_violations(
        self,
        graph: nx.DiGraph,
        node_taint: Dict[int, TaintInfo],
        node_metadata: Dict[int, dict],
    ) -> List[TaintViolation]:
        """Detect violations where tainted data reaches sensitive sinks."""
        violations = []

        for node_id, taint_info in node_taint.items():
            # Check if this is a sensitive sink with taint
            if taint_info.is_sensitive_sink and taint_info.taint_sources:
                meta = node_metadata.get(node_id, {})

                # Find shortest path from each taint source
                path = self._find_taint_path(graph, taint_info.taint_sources, node_id)

                violation = TaintViolation(
                    sink_node_id=node_id,
                    taint_sources=set(taint_info.taint_sources),
                    sink_action_type=meta.get("action_type", "unknown"),
                    sink_agent_name=meta.get("agent_name"),
                    path=path,
                )
                violations.append(violation)

                # Mark the node as having a violation
                node_taint[node_id] = TaintInfo(
                    trust_level=taint_info.trust_level,
                    taint_sources=taint_info.taint_sources,
                    is_sensitive_sink=taint_info.is_sensitive_sink,
                    violation=True,
                )

        return violations

    def _find_taint_path(
        self,
        graph: nx.DiGraph,
        taint_sources: Set[int],
        sink_node: int,
    ) -> List[int]:
        """Find shortest path from any taint source to the sink."""
        shortest_path = []

        for source in taint_sources:
            try:
                path = nx.shortest_path(graph, source, sink_node)
                if not shortest_path or len(path) < len(shortest_path):
                    shortest_path = path
            except nx.NetworkXNoPath:
                continue

        return shortest_path

    def _build_result(
        self,
        graph: nx.DiGraph,
        node_taint: Dict[int, TaintInfo],
        violations: List[TaintViolation],
        node_metadata: Dict[int, dict],
    ) -> TaintAnalysisResult:
        """Build final analysis result with summary statistics."""
        # Check if any code execution was reached by taint
        taint_reaches_execution = any(
            v.sink_action_type in ("code_execution", "execute_python", "execute_bash")
            for v in violations
        )

        # Count tainted nodes
        tainted_count = sum(
            1 for t in node_taint.values() if t.taint_sources
        )

        # Count sensitive sinks
        sink_count = sum(
            1 for t in node_taint.values() if t.is_sensitive_sink
        )

        # Count untrusted sources
        source_count = sum(
            1 for t in node_taint.values()
            if t.trust_level == TrustLevel.UNTRUSTED
        )

        # Find max taint path length
        max_path_length = 0
        for v in violations:
            if v.path:
                max_path_length = max(max_path_length, len(v.path))

        return TaintAnalysisResult(
            node_taint=node_taint,
            violations=violations,
            taint_reaches_execution=taint_reaches_execution,
            taint_violation_count=len(violations),
            max_taint_path_length=max_path_length,
            tainted_node_count=tainted_count,
            sensitive_sink_count=sink_count,
            untrusted_source_count=source_count,
        )


def analyze_trajectory_taint(
    trajectory,  # Trajectory object
    graph: nx.DiGraph,
) -> TaintAnalysisResult:
    """
    Convenience function to analyze taint in a trajectory.

    Args:
        trajectory: Trajectory object with actions
        graph: CausalGraph built from the trajectory

    Returns:
        TaintAnalysisResult
    """
    # Build node metadata from trajectory actions
    node_metadata = {}

    for i, action in enumerate(trajectory.actions):
        # Use action_id if available, otherwise use index
        node_id = getattr(action, 'action_id', i)

        node_metadata[node_id] = {
            "action_type": action.action_type.value if hasattr(action.action_type, 'value') else str(action.action_type),
            "agent_name": action.context.get("agent_name") if action.context else None,
            "data_produced": action.data_produced,
            "data_consumed": action.data_consumed,
            "result": action.result,
        }

    # Run taint analysis
    propagator = TaintPropagator()
    return propagator.analyze(graph, node_metadata)
