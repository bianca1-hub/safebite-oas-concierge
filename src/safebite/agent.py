"""Standard ADK entrypoint exporting SafeBite's ``app`` and ``root_agent``.

Constructs the multi-agent hierarchy lazily from local synthetic fixtures and
environment configuration without making network calls or creating database
files at import time.
"""

from __future__ import annotations

from safebite.agents.orchestration import create_safebite_app

app = create_safebite_app(app_name="safebite")
root_agent = app.root_agent

__all__ = ["app", "root_agent"]
