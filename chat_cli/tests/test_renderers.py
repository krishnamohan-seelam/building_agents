"""Unit tests for chat_cli.renderers."""

from io import StringIO
from rich.console import Console

from chat_cli.config import ChatConfig
from chat_cli.renderers import (
    render_banner,
    render_user_prompt,
    render_response,
    render_error,
    render_exit,
)


def test_render_banner():
    output = StringIO()
    console = Console(file=output, color_system=None, width=80)
    config = ChatConfig(name="BannerAgent", description="Test description")

    render_banner(config, console)
    rendered = output.getvalue()
    assert "BannerAgent" in rendered
    assert "Test description" in rendered
    assert "chat_cli" in rendered
    assert "exit" in rendered


def test_render_user_prompt():
    config = ChatConfig(name="Agent", user_prompt="User123")
    prompt = render_user_prompt(config)
    assert "User123" in prompt


def test_render_response_markdown():
    output = StringIO()
    console = Console(file=output, color_system=None, width=80)
    config = ChatConfig(name="Agent", ai_label="AIAssistant", render_markdown=True)

    render_response("# Header\n* Bullet", config, console)
    rendered = output.getvalue()
    assert "AIAssistant" in rendered
    assert "Header" in rendered


def test_render_response_plain():
    output = StringIO()
    console = Console(file=output, color_system=None, width=80)
    config = ChatConfig(name="Agent", render_markdown=False)

    render_response("Simple plain text", config, console)
    rendered = output.getvalue()
    assert "Simple plain text" in rendered


def test_render_error():
    output = StringIO()
    console = Console(file=output, color_system=None, width=80)

    render_error(ValueError("Invalid argument supplied"), console)
    rendered = output.getvalue()
    assert "Error" in rendered
    assert "ValueError" in rendered
    assert "Invalid argument supplied" in rendered


def test_render_exit():
    output = StringIO()
    console = Console(file=output, color_system=None, width=80)
    config = ChatConfig(name="Agent", exit_message="Farewell friend!")

    render_exit(config, console)
    rendered = output.getvalue()
    assert "Farewell friend!" in rendered
