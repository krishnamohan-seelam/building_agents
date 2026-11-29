"""CLI: python -m askharry.chat [--config PATH] [--question "..."]"""

import argparse
import sys
from typing import cast

from dotenv import load_dotenv
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.text import Text

from askharry.chat.container import StoreNotReadyError, build_app
from askharry.chat.generation import source_label
from askharry.core.certificates import use_system_certificates
from askharry.core.config import DEFAULT_CONFIG, load_config
from askharry.core.metadata import PageMetadata
from chat_cli import ChatConfig, ChatInterface


def render_result(result: dict, console: Console) -> None:
    console.print(Panel(Markdown(result["answer"]), title="askharry", border_style="green"))
    sources = dict.fromkeys(
        source_label(cast(PageMetadata, d.metadata)) for d in result.get("context", [])
    )
    if sources:
        # Text, not str: Rich would read the [..] labels as markup and hide them.
        console.print(Text("Retrieved from:\n" + "\n".join(sources), style="dim"))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m askharry.chat")
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--question", help="answer one question and exit")
    args = parser.parse_args(argv)

    load_dotenv()
    try:
        app = build_app(load_config(args.config))
    except StoreNotReadyError as error:
        print(error)
        return 1

    console = Console()
    chat = ChatInterface(
        handler=lambda question: app.invoke({"question": question}),
        config=ChatConfig(
            name="askharry",
            description="Ask about the Harry Potter novels.",
            ai_label="askharry",
            show_spinner=True,
            response_renderer=render_result,
        ),
        console=console,
    )
    if args.question:
        render_result(chat.ask(args.question), console)
    else:
        chat.run()
    return 0


if __name__ == "__main__":
    use_system_certificates()
    sys.exit(main())
