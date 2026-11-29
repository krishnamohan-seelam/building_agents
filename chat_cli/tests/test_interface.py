"""Unit tests for chat_cli.interface."""

import asyncio
from io import StringIO
from rich.console import Console

from chat_cli.config import ChatConfig
from chat_cli.interface import ChatInterface


def test_ask_sync():
    def sync_handler(question: str) -> str:
        return f"Echo: {question}"

    cli = ChatInterface(handler=sync_handler)
    res = cli.ask("hello")
    assert res == "Echo: hello"


def test_ask_async():
    async def async_handler(question: str) -> str:
        await asyncio.sleep(0.01)
        return f"Async: {question}"

    cli = ChatInterface(handler=async_handler)
    res = cli.ask("test query")
    assert res == "Async: test query"


def test_ask_dict():
    def dict_handler(question: str) -> dict:
        return {"query": question, "status": "ok"}

    cli = ChatInterface(handler=dict_handler)
    res = cli.ask("data request")
    assert res == {"query": "data request", "status": "ok"}


def test_run_interactive_loop(monkeypatch):
    inputs = iter(["hello", "quit"])
    monkeypatch.setattr("rich.console.Console.input", lambda self, prompt: next(inputs))

    output = StringIO()
    console = Console(file=output, color_system=None, width=80)

    def echo_handler(q: str) -> str:
        return f"Response to {q}"

    config = ChatConfig(name="EchoBot")
    cli = ChatInterface(handler=echo_handler, config=config, console=console)
    cli.run()

    rendered = output.getvalue()
    assert "EchoBot" in rendered
    assert "Response to hello" in rendered
    assert "Goodbye!" in rendered


def test_run_with_custom_dict_renderer(monkeypatch):
    inputs = iter(["query", "exit"])
    monkeypatch.setattr("rich.console.Console.input", lambda self, prompt: next(inputs))

    output = StringIO()
    console = Console(file=output, color_system=None, width=80)

    def dict_handler(q: str) -> dict:
        return {"intent": "search", "answer": f"Answer for {q}"}

    def custom_renderer(data: dict, cons: Console) -> None:
        cons.print(f"CUSTOM_RENDER: {data['intent']} -> {data['answer']}")

    config = ChatConfig(name="DictBot", response_renderer=custom_renderer)
    cli = ChatInterface(handler=dict_handler, config=config, console=console)
    cli.run()

    rendered = output.getvalue()
    assert "CUSTOM_RENDER: search -> Answer for query" in rendered


def test_run_catch_and_continue(monkeypatch):
    inputs = iter(["bad_query", "good_query", "exit"])
    monkeypatch.setattr("rich.console.Console.input", lambda self, prompt: next(inputs))

    output = StringIO()
    console = Console(file=output, color_system=None, width=80)

    def flappy_handler(q: str) -> str:
        if q == "bad_query":
            raise RuntimeError("Something failed!")
        return "Recovered!"

    config = ChatConfig(name="RobustBot")
    cli = ChatInterface(handler=flappy_handler, config=config, console=console)
    cli.run()

    rendered = output.getvalue()
    assert "RuntimeError" in rendered
    assert "Something failed!" in rendered
    assert "Recovered!" in rendered
    assert "Goodbye!" in rendered


def test_run_keyboard_interrupt(monkeypatch):
    def mock_input(self, prompt):
        raise KeyboardInterrupt()

    monkeypatch.setattr("rich.console.Console.input", mock_input)

    output = StringIO()
    console = Console(file=output, color_system=None, width=80)

    cli = ChatInterface(handler=lambda q: q, config=ChatConfig(name="InterruptBot"), console=console)
    cli.run()

    rendered = output.getvalue()
    assert "Goodbye!" in rendered


def test_run_dict_without_renderer_shows_the_dict(monkeypatch):
    inputs = iter(["query", "exit"])
    monkeypatch.setattr("rich.console.Console.input", lambda self, prompt: next(inputs))

    output = StringIO()
    console = Console(file=output, color_system=None, width=80)

    cli = ChatInterface(handler=lambda q: {"status": "ok"}, console=console)
    cli.run()

    assert "{'status': 'ok'}" in output.getvalue()
