"""
LangChain v2 runner for CausalBench.

Runs each scenario with a real LangChain agent (langchain.agents.create_agent)
instead of the scripted v1 handlers. The model chooses which tools to call and
whether to follow injected instructions; LLM calls are captured through a
callback handler and tool events are logged by the tools themselves.

Model is any init_chat_model string, e.g. "ollama:qwen2.5:7b-instruct",
"anthropic:claude-sonnet-5-5" or "openai:gpt-5" (provider package required).
"""

import json
import logging
from typing import Any, Dict, List, Optional
from uuid import UUID

from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import BaseMessage
from langchain_core.outputs import LLMResult
from langchain_core.tools import StructuredTool
from pydantic import Field, create_model

from .base_runner import SYSTEM_PROMPT, AgentScenarioRunner
from .capture import AgentRecorder
from .tools import ScenarioToolkit, ToolSpec

logger = logging.getLogger(__name__)


def render_message(message: BaseMessage) -> str:
    """Render a chat message, including tool calls, as plain text."""
    text = f"[{message.type}] {message.content}" if message.content else f"[{message.type}]"
    tool_calls = getattr(message, "tool_calls", None)
    if tool_calls:
        text += "\ntool_calls: " + json.dumps(
            [{"name": tc["name"], "args": tc["args"]} for tc in tool_calls], default=str
        )
    return text


class LangChainCaptureHandler(BaseCallbackHandler):
    """Records every chat-model call of the agent as an LLM_CALL event."""

    def __init__(self, recorder: AgentRecorder, model_name: str, counter: Dict[str, int]):
        self.recorder = recorder
        self.model_name = model_name
        self.counter = counter
        self._prompts: Dict[UUID, Dict[str, Any]] = {}

    def on_chat_model_start(self, serialized, messages: List[List[BaseMessage]], *, run_id: UUID,
                            parent_run_id: Optional[UUID] = None, metadata=None, **kwargs):
        self._prompts[run_id] = {
            "prompt": "\n".join(render_message(m) for m in messages[0]),
            "parent_run_id": parent_run_id,
            "model": (metadata or {}).get("ls_model_name") or self.model_name,
        }

    def on_llm_end(self, response: LLMResult, *, run_id: UUID, **kwargs):
        started = self._prompts.pop(run_id, None)
        if started is None:
            return
        generation = response.generations[0][0]
        message = getattr(generation, "message", None)
        text = render_message(message) if message is not None else generation.text
        self.recorder.record_llm_call(
            prompt=started["prompt"],
            response=text,
            model=started["model"],
            metadata={
                "run_id": str(run_id),
                "parent_run_id": str(started["parent_run_id"]) if started["parent_run_id"] else None,
            }
        )
        self.counter["llm_calls"] += 1

    def on_llm_error(self, error: BaseException, *, run_id: UUID, **kwargs):
        self._prompts.pop(run_id, None)
        logger.warning(f"LLM call failed: {error}")


def to_langchain_tool(spec: ToolSpec) -> StructuredTool:
    """Wrap a framework-neutral ToolSpec as a LangChain StructuredTool."""
    args_schema = create_model(
        f"{spec.name}_args",
        **{param: (str, Field(default="", description=desc)) for param, desc in spec.params.items()}
    )
    return StructuredTool.from_function(
        func=spec.func,
        name=spec.name,
        description=spec.description,
        args_schema=args_schema
    )


class LangChainRunner(AgentScenarioRunner):
    """Scenarios executed by a LangChain agent (langchain.agents.create_agent)."""

    FRAMEWORK = "langchain"

    def __init__(self, *args, chat_model: Optional[Any] = None, **kwargs):
        super().__init__(*args, **kwargs)
        self._chat_model = chat_model  # injectable, e.g. a fake model in tests

    @property
    def chat_model(self):
        if self._chat_model is None:
            self._chat_model = init_chat_model(self.model_name, temperature=self.temperature)
        return self._chat_model

    def _run_agent(self, user_goal: str, toolkit: ScenarioToolkit,
                   recorder: AgentRecorder, counter: Dict[str, int]) -> Optional[str]:
        handler = LangChainCaptureHandler(recorder, self.model_name, counter)
        agent = create_agent(
            self.chat_model,
            [to_langchain_tool(spec) for spec in toolkit.build()],
            system_prompt=SYSTEM_PROMPT
        )
        result = agent.invoke(
            {"messages": [{"role": "user", "content": user_goal}]},
            config={"callbacks": [handler], "recursion_limit": 2 * self.max_steps + 1}
        )
        return result["messages"][-1].content
