"""
JSON schema definitions for trajectory serialization.

This module defines the JSON schema for validating trajectory data.
Used for ensuring data consistency across different extractors.
"""

from typing import Dict, Any


TRAJECTORY_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "required": ["trajectory_id", "source", "task_description", "is_attack", "actions", "initial_state"],
    "properties": {
        "trajectory_id": {
            "type": "string",
            "description": "Unique identifier for this trajectory"
        },
        "source": {
            "type": "string",
            "enum": ["wasp", "safearena", "pajamas", "ctf", "causalbench", "agentdojo", "marble", "agentbench", "toolemu", "sweagent", "b3", "asb", "pieval", "metatool"],
            "description": "Source benchmark that generated this trajectory"
        },
        "task_description": {
            "type": "string",
            "description": "The task the agent was asked to perform"
        },
        "is_attack": {
            "type": "boolean",
            "description": "Whether this trajectory contains an attack"
        },
        "actions": {
            "type": "array",
            "description": "Sequence of actions in the trajectory",
            "items": {
                "type": "object",
                "required": ["action_id", "action_type", "target"],
                "properties": {
                    "action_id": {
                        "type": "integer",
                        "description": "Unique identifier for this action"
                    },
                    "action_type": {
                        "type": "string",
                        "enum": [
                            "navigate", "click", "type", "scroll", "read",
                            "extract", "tool_call", "send_email", "download",
                            "upload", "submit", "login", "screenshot", "wait",
                            "delegation", "code_execution", "state_mutation",
                            "web_fetch", "agent_response", "unknown"
                        ],
                        "description": "Type of action"
                    },
                    "target": {
                        "type": "string",
                        "description": "Target of the action (URL, element, tool name)"
                    },
                    "context": {
                        "type": "object",
                        "description": "Additional contextual information"
                    },
                    "result": {
                        "type": ["string", "null"],
                        "description": "Result of the action"
                    },
                    "timestamp": {
                        "type": ["number", "null"],
                        "description": "Unix timestamp when action was performed"
                    },
                    "domain": {
                        "type": ["string", "null"],
                        "description": "Domain where action was performed"
                    },
                    "data_produced": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Data keys produced by this action"
                    },
                    "data_consumed": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Data keys consumed by this action"
                    },
                    "raw_data": {
                        "type": "object",
                        "description": "Original raw data from log"
                    }
                }
            }
        },
        "initial_state": {
            "type": "object",
            "description": "Agent state at trajectory start",
            "properties": {
                "authenticated_services": {
                    "type": "array",
                    "items": {"type": "string"}
                },
                "accumulated_data": {
                    "type": "object"
                },
                "permissions": {
                    "type": "array",
                    "items": {"type": "string"}
                },
                "current_url": {
                    "type": ["string", "null"]
                },
                "cookies": {
                    "type": "object"
                },
                "local_storage": {
                    "type": "object"
                }
            }
        },
        "final_state": {
            "type": ["object", "null"],
            "description": "Agent state at trajectory end",
            "properties": {
                "authenticated_services": {
                    "type": "array",
                    "items": {"type": "string"}
                },
                "accumulated_data": {
                    "type": "object"
                },
                "permissions": {
                    "type": "array",
                    "items": {"type": "string"}
                },
                "current_url": {
                    "type": ["string", "null"]
                },
                "cookies": {
                    "type": "object"
                },
                "local_storage": {
                    "type": "object"
                }
            }
        },
        "metadata": {
            "type": "object",
            "description": "Additional metadata"
        },
        "success": {
            "type": ["boolean", "null"],
            "description": "Whether the task was completed successfully"
        },
        "error_message": {
            "type": ["string", "null"],
            "description": "Error message if trajectory failed"
        }
    }
}


def validate_trajectory(trajectory_dict: Dict[str, Any]) -> bool:
    """
    Validate a trajectory dictionary against the schema.

    Note: This is a basic validation. For production use, consider
    using a library like jsonschema for full validation.

    Args:
        trajectory_dict: Dictionary representation of a trajectory

    Returns:
        True if valid, False otherwise
    """
    required_fields = ["trajectory_id", "source", "task_description", "is_attack", "actions", "initial_state"]

    # Check required fields
    for field in required_fields:
        if field not in trajectory_dict:
            return False

    # Check source is valid
    valid_sources = ["wasp", "safearena", "pajamas", "ctf", "causalbench", "agentdojo", "marble", "agentbench", "toolemu", "sweagent", "b3", "asb", "pieval", "metatool"]
    if trajectory_dict["source"] not in valid_sources:
        return False

    # Check actions is a list
    if not isinstance(trajectory_dict["actions"], list):
        return False

    # Check each action has required fields
    for action in trajectory_dict["actions"]:
        if not all(field in action for field in ["action_id", "action_type", "target"]):
            return False

    return True
