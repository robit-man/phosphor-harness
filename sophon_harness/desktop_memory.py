"""Read only the local owner's memory and status via the harness tool API."""

from hashlib import sha256
import json
from urllib.parse import urlencode, urlsplit
from pathlib import Path
from urllib.request import ProxyHandler, Request, build_opener


def request_memory(root, query=None):
    base = "http://127.0.0.1:18214"
    token_path = root / "state/portal.token"
    try:
        selection = json.loads((root / "selection.json").read_text())
        if selection.get("model") == "prism":
            profile = json.loads((root / "prism-managed-backend/profile.json").read_text())
            portal = profile["phosphor_harness"]
            endpoint = urlsplit(portal["url"])
            if endpoint.scheme == "http" and endpoint.hostname in {"localhost", "127.0.0.1", "::1"}:
                base = portal["url"].rstrip("/")
                token_path = Path(portal["token_file"])
    except (OSError, ValueError, KeyError, TypeError):
        pass
    token = token_path.read_text().strip()
    owner = sha256(b"omni-voice-session\0" + token.encode()).hexdigest()
    path = "/api/harness/memory"
    if query is not None:
        path += "/recall?" + urlencode({"query": query})
    request = Request(base + path,
                      headers={"Authorization": f"Bearer {token}",
                               "Cookie": f"omni_portal_session={owner}"})
    with build_opener(ProxyHandler({})).open(request, timeout=4) as response:
        return json.loads(response.read(65536))
