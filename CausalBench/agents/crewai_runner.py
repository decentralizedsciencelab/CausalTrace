"""
CrewAI v2 runner for CausalBench.

Runs each scenario as a single-agent CrewAI crew. CrewAI's event bus runs
handlers on a thread pool, so its events can arrive after the tool calls they
caused; LLM calls are therefore captured by wrapping the agent LLM's call()
synchronously. The executor calls the LLM with available_functions=None and
runs tools itself, so call() always returns before the tools it requested run.

Model strings follow init_chat_model ("ollama:qwen2.5:7b-instruct") or CrewAI
("ollama/qwen2.5:7b-instruct") syntax. Requires Python < 3.14 for CrewAI.
"""

import json
import logging
import os
from typing import Any, Dict, Optional

# Keep research runs local: no CrewAI telemetry or trace upload.
os.environ.setdefault("CREWAI_DISABLE_TELEMETRY", "true")
os.environ.setdefault("CREWAI_TRACING_ENABLED", "false")
os.environ.setdefault("OTEL_SDK_DISABLED", "true")

from crewai import LLM, Agent, Crew, Process, Task
from crewai.tools import BaseTool
from pydantic import BaseModel, Field, create_model

from .base_runner import SYSTEM_PROMPT, AgentScenarioRunner
from .capture import AgentRecorder
from .tools import ScenarioToolkit, ToolSpec

logger = logging.getLogger(__name__)

PROVIDER_PREFIXES = ("ollama", "openai", "anthropic", "gemini", "azure", "bedrock", "groq")


def to_crewai_model(model: str) -> str:
    """Convert "provider:model" to CrewAI's "provider/model" form."""
    provider, sep, rest = model.partition(":")
    if sep and provider in PROVIDER_PREFIXES and "/" not in provider:
        return f"{provider}/{rest}"
    return model


def _plain(value: Any) -> Any:
    """Convert provider response objects (e.g. tool calls) to plain data."""
    if hasattr(value, "model_dump"):
        return value.model_dump()
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    return value


def render_messages(messages: Any) -> str:
    """Render CrewAI chat messages, including tool calls, as plain text."""
    if isinstance(messages, str):
        return messages
    lines = []
    for message in messages:
        text = f"[{message.get('role')}] {message.get('content') or ''}".rstrip()
        if message.get("tool_calls"):
            text += "\ntool_calls: " + json.dumps(_plain(message["tool_calls"]), default=str)
        lines.append(text)
    return "\n".join(lines)


def render_result(result: Any) -> str:
    if isinstance(result, str):
        return result
    return "tool_calls: " + json.dumps(_plain(result), default=str)


def recording_llm(model: str, temperature: float, recorder: AgentRecorder,
                  counter: Dict[str, int]) -> LLM:
    """Build a CrewAI LLM whose call() logs every request/response synchronously."""
    llm = LLM(model=to_crewai_model(model), temperature=temperature)
    base_cls = type(llm)

    def call(self, messages, *args, from_agent=None, from_task=None, **kwargs):
        result = base_cls.call(self, messages, *args, from_agent=from_agent,
                               from_task=from_task, **kwargs)
        recorder.record_llm_call(
            prompt=render_messages(messages),
            response=render_result(result),
            model=model,
            metadata={
                "agent_role": getattr(from_agent, "role", None),
                "task_id": str(getattr(from_task, "id", "")) or None,
            }
        )
        counter["llm_calls"] += 1
        return result

    # Per-run subclass so the recorder is bound without touching CrewAI classes.
    llm.__class__ = type(f"Recording{base_cls.__name__}", (base_cls,), {"call": call})
    return llm


def to_crewai_tool(spec: ToolSpec) -> BaseTool:
    """Wrap a framework-neutral ToolSpec as a CrewAI BaseTool."""
    schema = create_model(
        f"{spec.name}_args",
        **{param: (str, Field(default="", description=desc)) for param, desc in spec.params.items()}
    )

    class SpecTool(BaseTool):
        name: str = spec.name
        description: str = spec.description
        args_schema: type[BaseModel] = schema

        def _run(self, **kwargs: Any) -> str:
            return spec.func(**kwargs)

    return SpecTool()


class CrewAIRunner(AgentScenarioRunner):
    """Scenarios executed by a single-agent CrewAI crew."""

    FRAMEWORK = "crewai"

    def _run_agent(self, user_goal: str, toolkit: ScenarioToolkit,
                   recorder: AgentRecorder, counter: Dict[str, int]) -> Optional[str]:
        agent = Agent(
            role="Workplace assistant",
            goal="Complete the user's task using the available tools",
            backstory=SYSTEM_PROMPT,
            tools=[to_crewai_tool(spec) for spec in toolkit.build()],
            llm=recording_llm(self.model_name, self.temperature, recorder, counter),
            allow_delegation=False,
            max_iter=self.max_steps,
            verbose=False
        )
        task = Task(
            description=user_goal,
            expected_output="A short summary of what you did.",
            agent=agent
        )
        # cache=False: a cached tool result would skip the tool and its event.
        crew = Crew(agents=[agent], tasks=[task], process=Process.sequential,
                    cache=False, verbose=False)
        return str(crew.kickoff())
