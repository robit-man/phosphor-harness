"""Read only the local owner's memory and status via the harness tool API."""

from hashlib import sha256
import json
from urllib.parse import urlencode
from urllib.request import ProxyHandler, Request, build_opener


def request_memory(root, query=None):
    token = (root / "state/portal.token").read_text().strip()
    owner = sha256(b"omni-voice-session\0" + token.encode()).hexdigest()
    path = "/api/harness/memory"
    if query is not None:
        path += "/recall?" + urlencode({"query": query})
    request = Request("http://127.0.0.1:18214" + path,
                      headers={"Authorization": f"Bearer {token}",
                               "Cookie": f"omni_portal_session={owner}"})
    with build_opener(ProxyHandler({})).open(request, timeout=4) as response:
        return json.loads(response.read(65536))
