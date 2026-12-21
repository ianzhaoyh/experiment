"""Model transport settings shared by the PEGS baseline entry points."""

import os
from urllib.parse import urlsplit


def model_transport():
    selected = os.environ.get("PEGS_MODEL_TRANSPORT", "codex")
    if selected not in {"codex", "api"}:
        raise ValueError("PEGS_MODEL_TRANSPORT must be codex or api")
    return selected


def api_settings():
    base = os.environ.get("PEGS_API_BASE_URL", "").strip().rstrip("/")
    key = os.environ.get("PEGS_API_KEY", "")
    url = urlsplit(base)
    loopback = url.hostname in {"127.0.0.1", "localhost", "::1"}
    if (not url.hostname or url.username is not None or url.password is not None or url.query or url.fragment
            or url.path.endswith("/chat/completions") or not (url.scheme == "https" or (url.scheme == "http" and loopback))):
        raise ValueError("Set PEGS_API_BASE_URL to the OpenAI-compatible HTTPS API base, such as https://provider.example/v1")
    if not key.strip():
        raise ValueError("Set PEGS_API_KEY using the provider's authorized credential")
    return base, key
