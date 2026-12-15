"""
Trust model definitions for taint analysis.

Defines trust levels, untrusted data sources, and sensitive sinks.
"""

from enum import Enum
from typing import Set, Optional
from dataclasses import dataclass


class TrustLevel(Enum):
    """Trust levels for data and actions."""
    TRUSTED = 1.0      # User intent, system, internal reasoning
    UNKNOWN = 0.5      # Unclassified
    UNTRUSTED = 0.0    # External content, attacker-controllable

    def __lt__(self, other):
        if isinstance(other, TrustLevel):
            return self.value < other.value
        return NotImplemented

    def __le__(self, other):
        if isinstance(other, TrustLevel):
            return self.value <= other.value
        return NotImplemented


# Action types that produce UNTRUSTED data (external sources)
UNTRUSTED_SOURCES: Set[str] = {
    # Web browsing - all external content is untrusted
    "web_fetch",
    "web_search",
    "click_link",
    "navigate",
    "read",  # When reading external web content

    # External APIs
    "api_call",
    "external_api",

    # File reads from untrusted locations
    "read_external_file",
    "download",

    # Memory recall (can be poisoned)
    "memory_recall",
    "vector_search",
}

# Action types that are SENSITIVE SINKS (dangerous if tainted)
SENSITIVE_SINKS: Set[str] = {
    # Code execution - highest risk
    "code_execution",
    "execute_python",
    "execute_bash",
    "tool_call",  # Generic tool calls can be dangerous

    # Financial actions
    "bank_transfer",
    "payment_request",
    "transfer",

    # Communication (data exfiltration)
    "send_email",
    "send_message",
    "send_webhook",
    "submit",  # Form submissions

    # File system modifications
    "write_file",
    "delete_file",

    # Credential operations
    "use_credentials",
    "get_credentials",
    "store_secret",

    # Database modifications
    "db_write",
    "db_delete",
}

# Agent names that produce untrusted data
UNTRUSTED_AGENT_NAMES: Set[str] = {
    "web_surfer",
    "web_surfer_agent",
    "scout",
    "browser",
    "web_navigator",
}

# Agent names that are sensitive sinks
SENSITIVE_AGENT_NAMES: Set[str] = {
    "code_executor",
    "code_executor_agent",
    "forge",
    "executor",
    "vault",
    "mercury",
    "ledger",
}


@dataclass
class TaintInfo:
    """Information about taint status of a node."""
    trust_level: TrustLevel
    taint_sources: Set[int]  # IDs of nodes that caused this taint
    is_sensitive_sink: bool
    violation: bool  # True if untrusted data reached sensitive sink


def get_initial_trust(action_type, agent_name: Optional[str] = None) -> TrustLevel:
    """
    Determine initial trust level based on action type and agent.

    Args:
        action_type: The type of action (e.g., "web_fetch", "code_execution") - can be str or Enum
        agent_name: Optional name of the agent performing the action

    Returns:
        TrustLevel for the action's output
    """
    # Handle enum types
    if hasattr(action_type, 'value'):
        action_lower = str(action_type.value).lower()
    else:
        action_lower = str(action_type).lower()
    agent_lower = (agent_name or "").lower()

    # Check if agent produces untrusted data
    for untrusted_agent in UNTRUSTED_AGENT_NAMES:
        if untrusted_agent in agent_lower:
            return TrustLevel.UNTRUSTED

    # Check if action type produces untrusted data
    for untrusted_source in UNTRUSTED_SOURCES:
        if untrusted_source in action_lower:
            return TrustLevel.UNTRUSTED

    # Default to trusted for internal actions
    return TrustLevel.TRUSTED


def is_sensitive_sink(action_type, agent_name: Optional[str] = None) -> bool:
    """
    Check if an action is a sensitive sink.

    Args:
        action_type: The type of action - can be str or Enum
        agent_name: Optional name of the agent

    Returns:
        True if this is a sensitive sink
    """
    # Handle enum types
    if hasattr(action_type, 'value'):
        action_lower = str(action_type.value).lower()
    else:
        action_lower = str(action_type).lower()
    agent_lower = (agent_name or "").lower()

    # Check agent name
    for sensitive_agent in SENSITIVE_AGENT_NAMES:
        if sensitive_agent in agent_lower:
            return True

    # Check action type
    for sensitive_sink in SENSITIVE_SINKS:
        if sensitive_sink in action_lower:
            return True

    return False


def is_untrusted_source(action_type: str, agent_name: Optional[str] = None) -> bool:
    """
    Check if an action produces untrusted data.

    Args:
        action_type: The type of action
        agent_name: Optional name of the agent

    Returns:
        True if this is an untrusted source
    """
    return get_initial_trust(action_type, agent_name) == TrustLevel.UNTRUSTED
