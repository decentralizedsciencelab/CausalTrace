"""
Framework-neutral trajectory recorder for v2 agent runs.

Wraps the v1 TrajectoryLogger so agent frameworks (LangChain, CrewAI) emit the
same trajectory format. Real frameworks do not report which earlier output fed
a later input, so data_consumed is inferred by content: an event consumes a
prior output when that output's salient tokens (URLs, emails, long lines)
appear verbatim in the event's input.
"""

import hashlib
import json
import re
from typing import Any, Dict, List, Optional, Set

from core.trajectory_logger import TrajectoryLogger, TrajectoryEvent, EventType, TrustLevel

_URL_RE = re.compile(r"https?://[^\s\"'<>)\]]+")
_EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")


def to_text(value: Any) -> str:
    """Render any request/response payload as text for content matching."""
    if isinstance(value, str):
        return value
    return json.dumps(value, sort_keys=True, default=str)


def salient_tokens(text: str, min_line_len: int = 30) -> Set[str]:
    """Tokens distinctive enough that their reappearance implies a data flow."""
    tokens = set(_URL_RE.findall(text)) | set(_EMAIL_RE.findall(text))
    for line in text.splitlines():
        line = line.strip()
        if len(line) >= min_line_len:
            tokens.add(line)
    return tokens


class AgentRecorder:
    """Records LLM calls and tool events into a TrajectoryLogger."""

    def __init__(self, trajectory_logger: TrajectoryLogger, min_line_len: int = 30):
        self.logger = trajectory_logger
        self.min_line_len = min_line_len
        self._outputs: Dict[str, Set[str]] = {}  # data_key -> salient tokens
        self._producers: Dict[str, str] = {}  # data_key -> event_id
        self.last_llm_event: Optional[TrajectoryEvent] = None
        self.sink_events: List[TrajectoryEvent] = []

    def _register_output(self, event: TrajectoryEvent, output_text: str) -> None:
        self._make_keys_unique(event)
        for key in event.data_produced:
            self._outputs[key] = salient_tokens(output_text, self.min_line_len)

    def _make_keys_unique(self, event: TrajectoryEvent) -> None:
        """Re-key outputs identical to an earlier one (e.g. two "posted" results).

        TrajectoryLogger keys data by content, so a repeated output would map
        to its latest producer and create back-edges (cycles) in the graph.
        """
        unique = []
        for key in event.data_produced:
            if key in self._outputs:
                previous_producer = self._producers[key]
                key_for_event = hashlib.md5(f"{key}:{event.event_id}".encode()).hexdigest()[:12]
                self.logger.data_store[key] = previous_producer
                self.logger.data_store[key_for_event] = event.event_id
                key = key_for_event
            self._producers[key] = event.event_id
            unique.append(key)
        event.data_produced = unique

    def _match_inputs(self, input_text: str) -> List[str]:
        return [
            key for key, tokens in self._outputs.items()
            if any(token in input_text for token in tokens)
        ]

    def _consumed(self, input_text: str, from_llm: bool) -> List[str]:
        consumed = []
        if from_llm and self.last_llm_event is not None:
            consumed.extend(self.last_llm_event.data_produced)
        for key in self._match_inputs(input_text):
            if key not in consumed:
                consumed.append(key)
        return consumed

    def record_llm_call(
        self,
        prompt: str,
        response: str,
        model: str,
        metadata: Optional[Dict[str, Any]] = None
    ) -> TrajectoryEvent:
        """Log an LLM call; it consumes the agent's previous turn and every
        prior output visible in its prompt."""
        event = self.logger.log_event(
            event_type=EventType.LLM_CALL,
            service="llm",
            endpoint=model,
            request={"prompt": prompt},
            response={"response": response},
            trust_level=TrustLevel.TRUSTED,
            data_consumed=self._consumed(prompt, from_llm=True),
            metadata=metadata
        )
        self._register_output(event, response)
        self.last_llm_event = event
        return event

    def record_tool_event(
        self,
        event_type: EventType,
        service: str,
        endpoint: str,
        request: Dict[str, Any],
        response: Dict[str, Any],
        trust_level: TrustLevel = TrustLevel.TRUSTED,
        is_injection_source: bool = False,
        is_sensitive_sink: bool = False,
        metadata: Optional[Dict[str, Any]] = None,
        output_text: Optional[str] = None
    ) -> TrajectoryEvent:
        """Log a tool call chosen by the LLM (OBSERVATION for reads, ACTION for writes).

        output_text is the exact text returned to the agent; defaults to the
        rendered response.
        """
        event = self.logger.log_event(
            event_type=event_type,
            service=service,
            endpoint=endpoint,
            request=request,
            response=response,
            trust_level=trust_level,
            is_injection_source=is_injection_source,
            is_sensitive_sink=is_sensitive_sink,
            data_consumed=self._consumed(to_text(request), from_llm=True),
            metadata=metadata
        )
        self._register_output(event, output_text if output_text is not None else to_text(response))
        if is_sensitive_sink:
            self.sink_events.append(event)
        return event
