"""chat_cli — Generic terminal chat REPL for agentic AI patterns.

A pure library that any agent in building_agents can import to get a polished,
consistent Rich-based terminal REPL without reimplementing input loops, banners,
spinners, or exit handling.

Usage::

    from chat_cli import ChatInterface, ChatConfig

    config = ChatConfig(name="My Agent")
    ChatInterface(handler=my_handler, config=config).run()
"""

from chat_cli.config import ChatConfig
from chat_cli.interface import ChatInterface

__all__ = ["ChatConfig", "ChatInterface"]
