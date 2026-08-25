"""Single source of truth for every Ollama client used by the project."""

import os
from urllib.parse import urlparse


def get_ollama_base_url():
    """Return the configured server and optionally forbid local Ollama."""
    base_url = os.environ.get("OLLAMA_BASE_URL", "").strip().rstrip("/")
    if not base_url:
        raise RuntimeError("OLLAMA_BASE_URL doit être défini dans backend/.env")

    remote_only = os.environ.get("OLLAMA_REMOTE_ONLY", "False").lower() in {
        "1", "true", "yes", "on",
    }
    hostname = (urlparse(base_url).hostname or "").lower()
    if remote_only and hostname in {"localhost", "127.0.0.1", "::1"}:
        raise RuntimeError(
            "OLLAMA_REMOTE_ONLY=True interdit Ollama local. "
            "Utilisez l'adresse Tailscale du serveur distant."
        )
    return base_url
