"""
File I/O utilities for CausalTrace.

This module provides utilities for reading and writing trajectory data.
"""

import json
import os
from pathlib import Path
from typing import List, Dict, Any, Optional


def read_json(filepath: str) -> Dict[str, Any]:
    """
    Read a JSON file.

    Args:
        filepath: Path to the JSON file

    Returns:
        Dictionary containing the JSON data

    Raises:
        FileNotFoundError: If the file doesn't exist
        json.JSONDecodeError: If the file is not valid JSON
    """
    with open(filepath, 'r') as f:
        return json.load(f)


def write_json(data: Dict[str, Any], filepath: str, indent: int = 2) -> None:
    """
    Write data to a JSON file.

    Args:
        data: Dictionary to write
        filepath: Path to write to
        indent: Number of spaces for indentation (default: 2)
    """
    # Create parent directory if it doesn't exist
    Path(filepath).parent.mkdir(parents=True, exist_ok=True)

    with open(filepath, 'w') as f:
        json.dump(data, f, indent=indent)


def find_files(directory: str, pattern: str = "*.json", recursive: bool = True) -> List[str]:
    """
    Find files matching a pattern in a directory.

    Args:
        directory: Directory to search
        pattern: Glob pattern to match (default: "*.json")
        recursive: Whether to search recursively (default: True)

    Returns:
        List of file paths matching the pattern
    """
    path = Path(directory)
    if not path.exists():
        return []

    if recursive:
        return [str(p) for p in path.rglob(pattern)]
    else:
        return [str(p) for p in path.glob(pattern)]


# Re-export from url module for backwards compatibility
from causaltrace.utils.url import extract_domain


def ensure_directory(filepath: str) -> None:
    """
    Ensure the parent directory of a file exists.

    Args:
        filepath: Path to a file
    """
    Path(filepath).parent.mkdir(parents=True, exist_ok=True)


def read_lines(filepath: str, max_lines: Optional[int] = None) -> List[str]:
    """
    Read lines from a file.

    Args:
        filepath: Path to the file
        max_lines: Maximum number of lines to read (default: None = all lines)

    Returns:
        List of lines (without newline characters)
    """
    with open(filepath, 'r') as f:
        if max_lines is None:
            return [line.rstrip('\n') for line in f]
        else:
            return [next(f).rstrip('\n') for _ in range(max_lines)]


def file_exists(filepath: str) -> bool:
    """Check if a file exists."""
    return Path(filepath).exists()


def get_file_size(filepath: str) -> int:
    """Get file size in bytes."""
    return Path(filepath).stat().st_size if file_exists(filepath) else 0
