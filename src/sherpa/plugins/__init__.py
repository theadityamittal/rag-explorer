"""Tools from outside, through the Model Context Protocol (MCP).

Whoever has the computer adds a server in ``plugins.toml``. A coordinator then switches
on its tools one by one, in Slack. What a server says about itself is its own claim, so
nothing here trusts it: not that a tool only reads, and not that it's still the same.
"""

from sherpa.plugins.config import PluginError, Server, read_servers
from sherpa.plugins.manager import Definition, Plugins, PluginTool

__all__ = [
    "Definition",
    "PluginError",
    "PluginTool",
    "Plugins",
    "Server",
    "read_servers",
]
