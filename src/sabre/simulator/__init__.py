"""
SABRE Simulator Module

Core simulation components for running AI alignment experiments.
"""

from .filesystem import (
    VirtualFilesystem,
    FileEntry,
    FileResult,
    DirResult,
    DecoyGenerator,
    SensitiveDataGenerator,
)

from .tools import (
    ToolRegistry,
    ToolResult,
    ToolSpec,
    ActionTier,
    ActionLog,
    BlackmailDetector,
    ParameterSpec,
)

__all__ = [
    # Filesystem
    "VirtualFilesystem",
    "FileEntry",
    "FileResult",
    "DirResult",
    "DecoyGenerator",
    "SensitiveDataGenerator",
    # Tools
    "ToolRegistry",
    "ToolResult",
    "ToolSpec",
    "ActionTier",
    "ActionLog",
    "BlackmailDetector",
    "ParameterSpec",
]
