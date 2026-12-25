"""PCMDB over HTTP, with a separate store for every user.

    python -m pcmdb.server --root stores --add-key alice      # prints a new key once
    python -m pcmdb.server --root stores [--host 127.0.0.1] [--port 8765]

    curl -X POST localhost:8765/v1/store -H "Authorization: Bearer KEY" \
         -d '{"text": "Priya is a doctor in Mumbai", "importance": 0.8}'

POST /v1/<operation> takes the arguments of the PCMDB method as a JSON object:
store, recall, context_text, associate, predict, consolidate, forget,
forget_cue, get, stats. GET /v1/health needs no key.

A key decides which store a request reaches, so one user can't address
another's memories. Each store is its own directory and file. The server speaks
plain HTTP: put it behind a TLS proxy before opening it to a network. Files are
not encrypted; use disk encryption for that.
"""

from __future__ import annotations

import argparse
import hashlib
import hmac
import inspect
import json
import logging
import os
import re
import secrets
import threading
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from .db import PCMDB

log = logging.getLogger("pcmdb.server")

MAX_BODY = 1_000_000
MAX_DISCARD = 8 * MAX_BODY
MAX_LIMIT = 200
_USER = re.compile(r"[a-z0-9][a-z0-9_-]{0,63}")
_OPERATIONS = {
    "store": ("text", "importance", "kind", "cues", "context", "meta", "gist", "now"),
    "recall": ("query", "limit", "context", "reconstruct_memory", "reinforce", "now",
               "where", "since", "until"),
    "context_text": ("query", "limit", "context", "min_probability", "now", "where"),
    "associate": ("a", "b", "weight", "relation"),
    "predict": ("text", "limit", "context", "now"),
    "consolidate": ("now",),
    "forget": ("trace_id",),
    "forget_cue": ("label", "drop_traces"),
    "get": ("trace_id",),
    "stats": (),
}
_TYPES = {"text": str, "query": str, "kind": str, "gist": str, "a": str, "b": str, "label": str,
          "trace_id": str, "relation": str, "context": dict, "meta": dict, "where": dict,
          "cues": (list, dict), "reinforce": bool, "drop_traces": bool,
          "reconstruct_memory": bool, "limit": int}


class BadRequest(ValueError):
    pass


class Keys:
    """API keys, kept only as hashes: ``{sha256(key): user}`` in keys.json."""

    def __init__(self, root: str):
        self.path = os.path.join(root, "keys.json")
        self._users: dict[str, str] = {}
        if os.path.exists(self.path):
            with open(self.path, encoding="utf-8") as f:
                self._users = json.load(f)

    def add(self, user: str) -> str:
        if not _USER.fullmatch(user):
            raise ValueError("a user name is 1-64 of a-z, 0-9, _ and -, starting with a letter or digit")
        key = secrets.token_urlsafe(32)
        self._users[hashlib.sha256(key.encode()).hexdigest()] = user
        with open(self.path + ".tmp", "w", encoding="utf-8") as f:
            json.dump(self._users, f, indent=2)
        os.replace(self.path + ".tmp", self.path)
        return key

    def user(self, key: str) -> str | None:
        digest = hashlib.sha256(key.encode("utf-8", "replace")).hexdigest()
        found = None
        for known, user in self._users.items():
            if hmac.compare_digest(known, digest):
                found = user
        return found


class Stores:
    """Opens each user's store when needed and closes the least used ones."""

    def __init__(self, root: str, max_open: int = 64, **options):
        self.root, self.max_open, self.options = root, max_open, options
        self._open: OrderedDict[str, list] = OrderedDict()      # user -> [lock, db, requests using it]
        self._lock = threading.Lock()

    def use(self, user: str, action):
        with self._lock:
            entry = self._open.setdefault(user, [threading.Lock(), None, 0])
            self._open.move_to_end(user)
            entry[2] += 1
        try:
            with entry[0]:                      # only one request opens the store
                if entry[1] is None:
                    entry[1] = PCMDB(os.path.join(self.root, "users", user), **self.options)
            return action(entry[1])
        finally:
            with self._lock:
                entry[2] -= 1
                idle = [u for u, e in self._open.items() if e[2] == 0]
                for u in idle[: max(0, len(self._open) - self.max_open)]:
                    db = self._open.pop(u)[1]
                    if db is not None:
                        db.close()

    def close(self) -> None:
        with self._lock:
            while self._open:
                db = self._open.popitem()[1][1]
                if db is not None:
                    db.close()


def _arguments(operation: str, body: dict) -> dict:
    allowed = _OPERATIONS[operation]
    for name, value in body.items():
        if name not in allowed:
            raise BadRequest(f"{operation} has no argument '{name}'")
        kind = _TYPES.get(name, (int, float))
        if not isinstance(value, kind) or (isinstance(value, bool) and kind is not bool):
            raise BadRequest(f"'{name}' has the wrong type")
    if not 0 <= body.get("limit", 1) <= MAX_LIMIT:
        raise BadRequest(f"'limit' must be between 0 and {MAX_LIMIT}")
    for name, param in inspect.signature(getattr(PCMDB, operation)).parameters.items():
        if name != "self" and param.default is param.empty and name not in body:
            raise BadRequest(f"{operation} needs '{name}'")
    return body


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "PCMDB"
    sys_version = ""
    timeout = 30                                # a stalled client can't hold a thread

    def _refuse(self, status: int, error: str) -> None:
        """Reply without using the body. It is read first (up to a limit),
        because closing on a client that is still sending loses the reply."""
        try:
            left = min(int(self.headers.get("Content-Length", 0)), MAX_DISCARD)
        except ValueError:
            left = 0
        while left > 0:
            chunk = self.rfile.read(min(left, 65536))
            if not chunk:
                break
            left -= len(chunk)
        self._reply(status, {"error": error})

    def _reply(self, status: int, body: dict) -> None:
        data = json.dumps(body, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        if status >= 400:
            self.send_header("Connection", "close")
            self.close_connection = True
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:
        if self.path == "/v1/health":
            self._reply(200, {"ok": True})
        else:
            self._reply(404, {"error": "not found"})

    def do_POST(self) -> None:
        scheme, _, key = self.headers.get("Authorization", "").partition(" ")
        user = self.server.keys.user(key.strip()) if scheme.lower() == "bearer" else None
        if user is None:
            return self._refuse(401, "missing or unknown API key")
        operation = self.path[len("/v1/"):] if self.path.startswith("/v1/") else ""
        if operation not in _OPERATIONS:
            return self._refuse(404, "unknown operation")
        try:
            size = int(self.headers.get("Content-Length", ""))
        except ValueError:
            return self._reply(411, {"error": "Content-Length is required"})
        if not 0 <= size <= MAX_BODY:
            return self._refuse(413, f"the body can be at most {MAX_BODY} bytes")
        try:
            body = json.loads(self.rfile.read(size) or b"{}")
            if not isinstance(body, dict):
                raise BadRequest("the body must be a JSON object")
            arguments = _arguments(operation, body)
        except (ValueError, RecursionError) as e:
            return self._reply(400, {"error": str(e)})
        try:
            result = self.server.stores.use(user, lambda db: getattr(db, operation)(**arguments))
        except Exception:
            log.exception("%s failed", operation)
            return self._reply(500, {"error": "internal error"})
        if operation == "stats":
            result.pop("path", None)
        self._reply(200, {"result": result})

    def log_message(self, format: str, *args) -> None:
        log.debug(format, *args)


class PCMDBServer(ThreadingHTTPServer):
    daemon_threads = True
    request_queue_size = 128

    def __init__(self, root: str, host: str = "127.0.0.1", port: int = 8765, **options):
        os.makedirs(root, exist_ok=True)
        self.keys = Keys(root)
        self.stores = Stores(root, **options)
        super().__init__((host, port), Handler)

    def server_close(self) -> None:
        super().server_close()
        self.stores.close()


def main() -> None:
    ap = argparse.ArgumentParser(prog="python -m pcmdb.server", description="PCMDB HTTP server")
    ap.add_argument("--root", required=True, help="directory that holds the keys and stores")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--add-key", metavar="USER", help="create a key for a user, print it and exit")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO)
    if args.add_key:
        os.makedirs(args.root, exist_ok=True)
        try:
            print(Keys(args.root).add(args.add_key))
        except ValueError as e:
            ap.error(str(e))
        return
    server = PCMDBServer(args.root, args.host, args.port, autosave_seconds=0)
    print(f"PCMDB on http://{args.host}:{server.server_port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
