"""Provider-independent message and generation schemas."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, TypeAlias


Role: TypeAlias = Literal["system", "user", "assistant"]


@dataclass(frozen=True, slots=True)
class TextContent:
    """A UTF-8 text content block."""

    text: str

    def __post_init__(self) -> None:
        if not isinstance(self.text, str):
            raise TypeError("TextContent.text must be a string")
        if not self.text:
            raise ValueError("TextContent.text must not be empty")


@dataclass(frozen=True, slots=True)
class LocalImageContent:
    """An image referenced by a local filesystem path.

    The path is not opened during schema construction.  A backend opens it at
    request time, converts it through Pillow to RGB JPEG, and enforces its
    configured pixel limit.
    """

    path: Path

    def __init__(self, path: str | Path) -> None:
        if not str(path):
            raise ValueError("LocalImageContent.path must not be empty")
        object.__setattr__(self, "path", Path(path).expanduser())


Content: TypeAlias = TextContent | LocalImageContent


@dataclass(frozen=True, slots=True)
class Message:
    """One chat turn made of ordered text and/or local-image blocks."""

    role: Role
    content: tuple[Content, ...]

    def __init__(self, role: Role, content: Content | tuple[Content, ...] | list[Content]):
        if role not in {"system", "user", "assistant"}:
            raise ValueError(f"unsupported message role: {role!r}")
        blocks = (content,) if isinstance(content, (TextContent, LocalImageContent)) else tuple(content)
        if not blocks:
            raise ValueError("Message.content must contain at least one block")
        if any(not isinstance(block, (TextContent, LocalImageContent)) for block in blocks):
            raise TypeError("Message.content accepts only TextContent and LocalImageContent")
        object.__setattr__(self, "role", role)
        object.__setattr__(self, "content", blocks)

    @classmethod
    def text(cls, role: Role, text: str) -> "Message":
        return cls(role, TextContent(text))


@dataclass(frozen=True, slots=True)
class GenerationOptions:
    """Common generation controls.

    ``greedy`` and ``seed`` are implemented by the local Qwen backend.  Bedrock
    rejects ``seed`` because Converse has no equivalent.  GPT-family Bedrock
    requests always omit temperature, even if a value is supplied here.
    """

    max_output_tokens: int = 512
    temperature: float | None = None
    top_p: float | None = None
    stop_sequences: tuple[str, ...] = ()
    greedy: bool = True
    seed: int | None = None
    thinking: bool = False
    reasoning_effort: Literal["low", "medium", "high", "xhigh"] = "medium"

    def __post_init__(self) -> None:
        if type(self.max_output_tokens) is not int or self.max_output_tokens <= 0:
            raise ValueError("max_output_tokens must be a positive integer")
        if self.temperature is not None and (
            isinstance(self.temperature, bool) or self.temperature < 0
        ):
            raise ValueError("temperature must be non-negative")
        if self.top_p is not None and (
            isinstance(self.top_p, bool) or not 0 < self.top_p <= 1
        ):
            raise ValueError("top_p must be in (0, 1]")
        if any(not isinstance(item, str) or not item for item in self.stop_sequences):
            raise ValueError("stop_sequences must contain non-empty strings")
        if self.seed is not None and (type(self.seed) is not int or self.seed < 0):
            raise ValueError("seed must be a non-negative integer")
        if not isinstance(self.greedy, bool) or not isinstance(self.thinking, bool):
            raise TypeError("greedy and thinking must be booleans")
        if self.reasoning_effort not in {"low", "medium", "high", "xhigh"}:
            raise ValueError("unsupported reasoning_effort")


@dataclass(frozen=True, slots=True)
class GenerationResult:
    """Persistable public output from a generation call.

    Hidden reasoning is deliberately absent from this schema.  ``usage`` uses
    the normalized keys ``input_tokens``, ``output_tokens``, and
    ``total_tokens`` when the provider reports them.  Empty public text is a
    valid transport result; phase-specific protocols decide whether it is an
    eligible manager attempt or a hard-invalid answer.
    """

    text: str
    usage: dict[str, int] = field(default_factory=dict)
    stop_reason: str | None = None
    resolved_model_id: str = ""
    latency: float = 0.0
    attempts: int = 1

    def __post_init__(self) -> None:
        if not isinstance(self.text, str):
            raise TypeError("GenerationResult.text must be a string")
        if any(not isinstance(key, str) for key in self.usage):
            raise TypeError("usage keys must be strings")
        if any(type(value) is not int or value < 0 for value in self.usage.values()):
            raise ValueError("usage values must be non-negative integers")
        if not self.resolved_model_id:
            raise ValueError("resolved_model_id must not be empty")
        if isinstance(self.latency, bool) or self.latency < 0:
            raise ValueError("latency must be non-negative")
        if type(self.attempts) is not int or self.attempts < 1:
            raise ValueError("attempts must be at least one")

    @property
    def latency_seconds(self) -> float:
        """Backward-readable unit alias; the canonical field is ``latency``."""

        return self.latency


def validate_messages(messages: list[Message] | tuple[Message, ...]) -> tuple[Message, ...]:
    """Validate the portable subset accepted by both provider backends."""

    turns = tuple(messages)
    if not turns:
        raise ValueError("at least one message is required")
    for index, message in enumerate(turns):
        if not isinstance(message, Message):
            raise TypeError("messages must contain Message instances")
        if message.role == "system" and index != 0:
            raise ValueError("a system message is only allowed as the first message")
        for block in message.content:
            if isinstance(block, LocalImageContent) and message.role != "user":
                raise ValueError("local images are only allowed in user messages")
    if turns[-1].role != "user":
        raise ValueError("the final message must have role='user'")
    return turns
