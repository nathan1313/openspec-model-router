"""openspec-model-router: per-task LLM model routing for OpenSpec-driven development.

Routes each tasks.md entry to a model from the operator's config-defined
catalog via TypeSafe Jev classification + deterministic policy.
"""
from __future__ import annotations

__version__ = "0.13.0"
