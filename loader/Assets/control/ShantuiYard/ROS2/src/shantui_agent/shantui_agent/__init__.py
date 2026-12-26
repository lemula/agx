"""Dependency-free plan validation for the controller. No model call on import."""
from .contract import load_plan, validate_plan

__all__ = ["load_plan", "validate_plan"]
