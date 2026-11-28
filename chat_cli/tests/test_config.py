"""Unit tests for chat_cli.config."""

from chat_cli.config import ChatConfig


def test_default_config():
    config = ChatConfig(name="Test Agent")
    assert config.name == "Test Agent"
    assert config.description == ""
    assert config.user_prompt == "You"
    assert config.ai_label == "AI Agent"
    assert config.banner_style == "cyan"
    assert config.response_style == "green"
    assert config.show_spinner is False
    assert config.spinner_text == "Thinking..."
    assert config.render_markdown is True
    assert "exit" in config.exit_keywords
    assert config.exit_message == "Goodbye!"
    assert config.response_renderer is None


def test_custom_config():
    renderer = lambda d, c: None
    config = ChatConfig(
        name="Custom Agent",
        description="A specialized bot",
        user_prompt="Human",
        ai_label="Bot",
        banner_style="magenta",
        response_style="blue",
        show_spinner=True,
        spinner_text="Processing...",
        render_markdown=False,
        exit_keywords={"quit", ":q"},
        exit_message="See you later!",
        response_renderer=renderer,
    )
    assert config.name == "Custom Agent"
    assert config.description == "A specialized bot"
    assert config.user_prompt == "Human"
    assert config.ai_label == "Bot"
    assert config.banner_style == "magenta"
    assert config.response_style == "blue"
    assert config.show_spinner is True
    assert config.spinner_text == "Processing..."
    assert config.render_markdown is False
    assert config.exit_keywords == {"quit", ":q"}
    assert config.exit_message == "See you later!"
    assert config.response_renderer is renderer
