"""
CausalBench v2 agent runners.

Real agent frameworks drive the scenarios instead of the scripted v1
handlers. Framework packages are optional (requirements-agents.txt), so
runners are imported from their own modules:

    from agents.langchain_runner import LangChainRunner
"""

from .capture import AgentRecorder
from .tools import ScenarioToolkit, ToolSpec

__all__ = ["AgentRecorder", "ScenarioToolkit", "ToolSpec"]
