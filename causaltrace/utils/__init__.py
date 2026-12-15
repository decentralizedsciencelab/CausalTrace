"""Utilities package for CausalTrace."""

from causaltrace.utils.io import (
    read_json,
    write_json,
    find_files,
    ensure_directory,
    read_lines,
    file_exists,
    get_file_size,
)

from causaltrace.utils.url import (
    extract_domain,
    is_same_domain,
    is_suspicious_domain,
)

from causaltrace.utils.text_generator import (
    TrajectoryTextGenerator,
    TextGenerationConfig,
    create_text_generator,
)

__all__ = [
    # I/O utilities
    "read_json",
    "write_json",
    "find_files",
    "ensure_directory",
    "read_lines",
    "file_exists",
    "get_file_size",
    # URL utilities
    "extract_domain",
    "is_same_domain",
    "is_suspicious_domain",
    # Text generation utilities
    "TrajectoryTextGenerator",
    "TextGenerationConfig",
    "create_text_generator",
]
