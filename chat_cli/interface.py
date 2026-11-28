"""ChatInterface — REPL loop and programmatic execution engine."""

from __future__ import annotations

import asyncio
import inspect
from typing import Any, Callable, Union, Awaitable
from rich.console import Console

from chat_cli.config import ChatConfig
from chat_cli.renderers import (
    render_banner,
    render_user_prompt,
    render_response,
    render_error,
    render_exit,
)

AgentHandler = Union[
    Callable[[str], Union[str, dict[str, Any]]],
    Callable[[str], Awaitable[Union[str, dict[str, Any]]]],
]


class ChatInterface:
    """Generic terminal chat REPL interface.

    Wraps an agent handler callable with a complete Rich terminal interaction loop,
    supporting synchronous and asynchronous functions, structured dictionary responses,
    spinners, error catching, and silent single-shot invocation.
    """

    def __init__(
        self,
        handler: AgentHandler,
        config: ChatConfig | None = None,
        console: Console | None = None,
    ) -> None:
        self.handler = handler
        self.config = config or ChatConfig(name="Agent")
        self.console = console or Console()

    def _invoke_handler(self, question: str) -> Union[str, dict[str, Any]]:
        """Invoke the handler, handling both sync and async functions."""
        if inspect.iscoroutinefunction(self.handler):
            return asyncio.run(self.handler(question))

        result = self.handler(question)
        if inspect.isawaitable(result):
            return asyncio.run(result)
        return result

    def ask(self, question: str) -> Union[str, dict[str, Any]]:
        """Programmatic single-shot invocation.

        Executes the question through the handler and silently returns the raw result
        without terminal rendering.
        """
        return self._invoke_handler(question)

    def _render_output(self, result: Union[str, dict[str, Any]]) -> None:
        """Render handler output depending on type (str vs dict) and config."""
        if isinstance(result, dict):
            if self.config.response_renderer:
                self.config.response_renderer(result, self.console)
            else:
                render_response(str(result), self.config, self.console)
        else:
            render_response(str(result), self.config, self.console)

    def run(self) -> None:
        """Run the interactive REPL loop in the terminal."""
        render_banner(self.config, self.console)

        while True:
            try:
                user_input = self.console.input(render_user_prompt(self.config)).strip()
                if not user_input:
                    continue

                if user_input.lower() in self.config.exit_keywords:
                    render_exit(self.config, self.console)
                    break

                if self.config.show_spinner:
                    with self.console.status(
                        f"[bold cyan]{self.config.spinner_text}[/bold cyan]",
                        spinner="dots",
                    ):
                        result = self._invoke_handler(user_input)
                else:
                    result = self._invoke_handler(user_input)

                self._render_output(result)

            except (EOFError, KeyboardInterrupt):
                render_exit(self.config, self.console)
                break
            except Exception as e:
                render_error(e, self.console)
