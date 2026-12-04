"""Re-export MemoryProtocol from the package root for discoverability.

The canonical definition lives in memory/__init__.py. This file exists
so ``from memory.interface import MemoryProtocol`` works as expected
per the agreed project structure.
"""
from memory import MemoryProtocol

__all__ = ["MemoryProtocol"]
