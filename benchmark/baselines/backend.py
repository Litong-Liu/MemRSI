"""Public error types shared by the answer backends."""

from __future__ import annotations


class BackendError(RuntimeError):
    """Base class for backend-level validation failures."""


class MissingDependencyError(BackendError):
    """Raised when an optional runtime dependency is not installed."""


class ContextLengthError(BackendError):
    """Raised before generation when the requested context cannot fit."""


class MalformedModelResponse(BackendError):
    """Raised when a provider returns no usable final answer."""


class HiddenReasoningError(MalformedModelResponse):
    """Raised when final text cannot be separated safely from reasoning."""
