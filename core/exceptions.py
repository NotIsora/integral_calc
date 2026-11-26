"""Custom exception hierarchy for the Solid of Revolution Volume Calculator."""

from __future__ import annotations


class CalculatorError(Exception):
    """Base class for all calculator domain errors."""


class LatexParseError(CalculatorError):
    """Raised when a LaTeX expression, bound, or axis cannot be parsed or validated."""


class BoundResolutionError(CalculatorError):
    """Raised when integration bounds cannot be resolved or are invalid."""


class InsufficientIntersectionsError(BoundResolutionError):
    """Raised when auto-detection finds fewer than two real intersections."""


class DomainError(CalculatorError):
    """Raised when functions are undefined or non-real over the integration interval."""
