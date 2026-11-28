"""Rich rendering helpers for chat_cli."""

from __future__ import annotations

from typing import TYPE_CHECKING
from rich.panel import Panel
from rich.markdown import Markdown
from rich import box

if TYPE_CHECKING:
    from rich.console import Console
    from chat_cli.config import ChatConfig


def render_banner(config: ChatConfig, console: Console) -> None:
    """Render welcome banner displaying agent name, description, and exit keywords."""
    keywords_str = ", ".join(f"'{k}'" for k in sorted(config.exit_keywords))
    lines = [f"[bold {config.banner_style}]{config.name}[/bold {config.banner_style}]"]
    if config.description:
        lines.append(f"[dim]{config.description}[/dim]")
    lines.append("")
    lines.append(f"- Type your message to interact.")
    lines.append(f"- Type [bold yellow]{keywords_str}[/bold yellow] to exit.")

    banner_panel = Panel(
        "\n".join(lines),
        title=f"[bold]{config.name}[/bold]",
        subtitle="[dim]chat_cli[/dim]",
        box=box.ROUNDED,
        border_style=config.banner_style,
        expand=False,
    )
    console.print(banner_panel)


def render_user_prompt(config: ChatConfig) -> str:
    """Return the styled prompt string for user input."""
    return f"\n[bold green]{config.user_prompt} > [/bold green]"


def render_response(text: str, config: ChatConfig, console: Console) -> None:
    """Render a text response inside a styled Rich panel."""
    content = Markdown(text) if config.render_markdown else text
    panel = Panel(
        content,
        title=f"[bold]{config.ai_label}[/bold]",
        box=box.ROUNDED,
        border_style=config.response_style,
    )
    console.print(panel)


def render_error(error: Exception, console: Console) -> None:
    """Render an error panel when an exception occurs in the handler."""
    panel = Panel(
        f"[bold red]{type(error).__name__}:[/bold red] {error}",
        title="[bold red]Error[/bold red]",
        box=box.ROUNDED,
        border_style="red",
    )
    console.print(panel)


def render_exit(config: ChatConfig, console: Console) -> None:
    """Render termination/exit message."""
    console.print(f"\n[bold yellow]{config.exit_message}[/bold yellow]")
