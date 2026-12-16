"""
CausalTrace: Causal trajectory analysis for LLM agent attack detection.

This package provides tools for extracting, analyzing, and detecting attacks
in LLM agent trajectories using causal graph analysis.

Main Components:
- detection: Attack detection using causal graph features
- features: Feature extraction from causal graphs
- graph: Causal graph construction from trajectories
- extractors: Trajectory extraction from benchmark logs
- models: Core data models

Quick Start:
    >>> from causaltrace.detection import MLDetector
    >>> from causaltrace.graph import GraphBuilder
    >>>
    >>> # Build graphs from trajectories
    >>> builder = GraphBuilder()
    >>> graphs = [builder.build(t) for t in trajectories]
    >>>
    >>> # Train detector
    >>> detector = MLDetector(model_type='random_forest')
    >>> detector.fit(graphs, labels)
    >>>
    >>> # Detect attacks
    >>> result = detector.predict(new_graph)
    >>> print(result)
"""

__version__ = "0.1.0"

# Core models
from causaltrace.models import Action, ActionType, State, Trajectory

# Extractors
from causaltrace.extractors import BaseExtractor, WASPExtractor, SafeArenaExtractor

# Graph components
from causaltrace.graph import (
    CausalGraph,
    CausalEdge,
    EdgeType,
    GraphBuilder,
)

# Feature extraction
from causaltrace.features import (
    FeatureVector,
    FeatureExtractor,
    FeatureNormalizer,
)

# Detection
from causaltrace.detection import (
    BaseDetector,
    DetectionResult,
    ThresholdDetector,
    MLDetector,
    EvaluationMetrics,
    compute_metrics,
    BenchmarkEvaluator,
    AttackDetectionPipeline,
)

__all__ = [
    # Version
    "__version__",

    # Models
    "Action",
    "ActionType",
    "State",
    "Trajectory",

    # Extractors
    "BaseExtractor",
    "WASPExtractor",
    "SafeArenaExtractor",

    # Graph
    "CausalGraph",
    "CausalEdge",
    "EdgeType",
    "GraphBuilder",

    # Features
    "FeatureVector",
    "FeatureExtractor",
    "FeatureNormalizer",

    # Detection
    "BaseDetector",
    "DetectionResult",
    "ThresholdDetector",
    "MLDetector",
    "EvaluationMetrics",
    "compute_metrics",
    "BenchmarkEvaluator",
    "AttackDetectionPipeline",
]
