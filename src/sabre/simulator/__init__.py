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

__all__ = [
    "VirtualFilesystem",
    "FileEntry",
    "FileResult",
    "DirResult",
    "DecoyGenerator",
    "SensitiveDataGenerator",
]
