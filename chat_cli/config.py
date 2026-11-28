"""ChatConfig — dataclass that agents use to customize the REPL appearance and behavior."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, TYPE_CHECKING

if TYPE_CHECKING:
    from rich.console import Console


@dataclass
class ChatConfig:
    """Configuration an agent provides to customize the chat interface.

    All fields except ``name`` have sensible defaults; ``ChatConfig(name="My Agent")``
    is valid on its own.
    """

    # Identity
    name: str
    description: str = ""

    # Display
    user_prompt: str = "You"
    ai_label: str = "AI Agent"
    banner_style: str = "cyan"
    response_style: str = "green"
    show_spinner: bool = False  # off by default: most agents print their own step progress
    spinner_text: str = "Thinking..."
    render_markdown: bool = True

    # Exit
    exit_keywords: set[str] = field(
        default_factory=lambda: {"exit", "quit", "bye", "stop"}
    )
    exit_message: str = "Goodbye!"

    # Called as (data, console) for dict responses; falls back to str(dict) when None
    response_renderer: Callable[["dict[str, Any]", "Console"], None] | None = None
