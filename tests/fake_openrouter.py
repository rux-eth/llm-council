"""In-process fake of the OpenRouter HTTP API: the only transport tests use.

It implements the client's transport contract,
`send(method, url, headers, body, timeout)`, returning an object with
`status`, `headers` (lower-case names) and `body` (bytes), or raising the
exception a real connection would raise.

- Scripted per model and per successive call: `script_chat(model, *replies)`
  queues replies; each chat call for that model takes the next one. A reply
  may be a function of the parsed request body (see `echo_last_message`),
  which keeps answers tied to their request when one model id is called
  several times at once.
- Records every request (`requests`) and counts calls by kind
  (`count("chat")`, `count("models")`, `calls_by_kind()`).
- Serves a canned model list (`serve_model_list`) or scripted model-list
  replies (`script_model_list`).
- Reply builders: chat success with canned `usage`, OpenRouter error bodies,
  raw bytes (malformed JSON, non-JSON error bodies), redirects, timeouts and
  other connection errors; a searched reply (sources as `url_citation`
  annotations, the search count in `usage.server_tool_use_details`) and a
  reply that refuses a request carrying `tools` (`RefuseTools`).

The URLs are written out here independently of `backend/openrouter.py`, so a
wrong URL in the client is caught as an unknown request.

Fixtures are synthetic: invented model ids, no real conversations or keys.
Standard library only. Runs on Python 3.9 and later.
"""

import collections
import json
import socket
import threading
import urllib.error

import netguard  # noqa: F401  (installs the suite-wide network guard)

CHAT_URL = "https://openrouter.ai/api/v1/chat/completions"
MODELS_URL = "https://openrouter.ai/api/v1/models"

FakeResponse = collections.namedtuple("FakeResponse", ["status", "headers", "body"])

RecordedRequest = collections.namedtuple(
    "RecordedRequest", ["kind", "method", "url", "headers", "body", "json", "timeout"]
)

# A synthetic model list in the shape of the public endpoint:
# {"data": [{"id", "pricing", "supported_parameters", ...}, ...]}.
CANNED_MODEL_LIST = [
    {
        "id": "example-lab/alpha-1",
        "name": "Example Lab: Alpha 1",
        "pricing": {"prompt": "0.000001", "completion": "0.000004"},
        "supported_parameters": ["max_tokens", "response_format"],
    },
    {
        "id": "example-lab/beta-2",
        "name": "Example Lab: Beta 2",
        "pricing": {"prompt": "0.000002", "completion": "0.00001"},
        "supported_parameters": ["max_tokens"],
    },
    {
        "id": "sample-ai/gamma-mini",
        "name": "Sample AI: Gamma Mini",
        "pricing": {"prompt": "0.0000001", "completion": "0.0000004"},
        "supported_parameters": ["max_tokens", "response_format"],
    },
]


class Raise(object):
    """A scripted reply that raises instead of answering."""

    def __init__(self, exc):
        self.exc = exc

    def __repr__(self):
        return "Raise(%r)" % (self.exc,)


def _headers(headers):
    return {str(k).lower(): str(v) for k, v in (headers or {}).items()}


def json_reply(obj, status=200, headers=None):
    """Any JSON body with any status."""
    return FakeResponse(status, _headers(headers), json.dumps(obj).encode("utf-8"))


def raw_reply(status, body, headers=None):
    """Raw bytes with any status (malformed JSON, HTML error pages)."""
    return FakeResponse(status, _headers(headers), body)


def chat_body(content, finish_reason="stop", usage=None, choice_error=None,
              reasoning_details=None, model="example-lab/alpha-1"):
    """A chat-completion response body. `usage=None` omits the usage block.
    `model` is the id the response reports it was served by."""
    message = {"role": "assistant", "content": content}
    if reasoning_details is not None:
        message["reasoning_details"] = reasoning_details
    choice = {"index": 0, "finish_reason": finish_reason, "message": message}
    if choice_error is not None:
        choice["error"] = choice_error
    body = {
        "id": "gen-fake-0001",
        "object": "chat.completion",
        "created": 1700000000,
        "model": model,
        "choices": [choice],
    }
    if usage is not None:
        body["usage"] = usage
    return body


def chat_reply(content, finish_reason="stop", usage=None, choice_error=None,
               reasoning_details=None, headers=None, model="example-lab/alpha-1"):
    """A 200 chat-completion reply."""
    return json_reply(
        chat_body(content, finish_reason, usage, choice_error, reasoning_details, model),
        200,
        headers,
    )


# -- Web search ---------------------------------------------------------------
# The shape of a reply to a request that carried the web search tool, as real
# replies showed it: the sources are annotations on the message, each a
# "url_citation" holding the address, the title, the result text, two
# offsets and whether the answer cited it; the number of searches is in
# usage.server_tool_use_details. A reply made without the tool has neither.

def url_citation(url, title="A synthetic page", content="Synthetic result text.",
                 start_index=0, end_index=0, uncited=False):
    """One annotation of type url_citation."""
    return {"type": "url_citation", "url_citation": {
        "url": url, "title": title, "content": content, "start_index": start_index,
        "end_index": end_index, "uncited": uncited}}


def searched_body(content, annotations, searches, usage=None, model="example-lab/alpha-1"):
    """A chat body as a searched reply carries it. `searches` goes into
    usage.server_tool_use_details as given (any value, for malformed cases);
    `annotations` likewise into the message."""
    body = chat_body(content, usage=dict(usage or {}), model=model)
    body["choices"][0]["message"]["annotations"] = annotations
    body["usage"]["server_tool_use_details"] = {
        "web_search_requests": searches, "tool_calls_requested": searches,
        "tool_calls_executed": searches}
    return body


def searched_reply(content, annotations, searches, usage=None, model="example-lab/alpha-1"):
    """A 200 reply to a request that carried the web search tool."""
    return json_reply(searched_body(content, annotations, searches, usage, model))


class RefuseTools(object):
    """A reply that depends on whether the request carries `tools`: `refusal`
    when it does, `otherwise` when it does not. Either may be a function of
    the parsed request body."""

    def __init__(self, refusal, otherwise):
        self.refusal = refusal
        self.otherwise = otherwise

    def __call__(self, request_json):
        reply = self.refusal if isinstance(request_json, dict) and "tools" in request_json \
            else self.otherwise
        return reply(request_json) if callable(reply) else reply


def error_reply(status, message, metadata=None, headers=None, code=None):
    """An OpenRouter error body: {"error": {"code", "message", "metadata"?}}."""
    error = {"code": status if code is None else code, "message": message}
    if metadata is not None:
        error["metadata"] = metadata
    return json_reply({"error": error}, status, headers)


def redirect_reply(location, status=302):
    return FakeResponse(status, {"location": location}, b"")


def model_list_reply(entries):
    return json_reply({"data": entries})


def echo_last_message(request_json):
    """A reply that repeats the request's last message, to pair answers with calls."""
    return chat_reply("echo: " + request_json["messages"][-1]["content"])


def timeout():
    """A read or connect timeout, raised as `socket.timeout`."""
    return Raise(socket.timeout("timed out"))


def url_error(reason):
    """A connection-level failure as urllib raises it."""
    return Raise(urllib.error.URLError(reason))


class FakeOpenRouter(object):
    """The fake transport. Thread-safe; parallel calls share one instance."""

    def __init__(self):
        self._lock = threading.Lock()
        self._chat = {}
        self._model_list_queue = collections.deque()
        self._model_list = None
        self._barrier = None
        self._chat_fallback = None
        self.requests = []

    # Scripting -----------------------------------------------------------

    def script_chat(self, model, *replies):
        with self._lock:
            self._chat.setdefault(model, collections.deque()).extend(replies)
        return self

    def respond_to_every_chat(self, reply):
        """Answer every chat call whose model has no scripted reply left with
        `reply` (usually a function of the parsed request body). Unset, such
        a call fails as before."""
        with self._lock:
            self._chat_fallback = reply
        return self

    def script_model_list(self, *replies):
        with self._lock:
            self._model_list_queue.extend(replies)
        return self

    def serve_model_list(self, entries=None):
        """Serve this list on every model-list call (default: the canned list)."""
        with self._lock:
            self._model_list = list(CANNED_MODEL_LIST if entries is None else entries)
        return self

    def require_concurrency(self, parties, wait_seconds):
        """Make each chat call wait until `parties` calls are in flight.

        Sequential calls then fail with `threading.BrokenBarrierError`, which
        proves that parallel calls really overlap.
        """
        self._barrier = threading.Barrier(parties, timeout=wait_seconds)
        return self

    # Inspection ----------------------------------------------------------

    def count(self, kind=None):
        with self._lock:
            if kind is None:
                return len(self.requests)
            return sum(1 for r in self.requests if r.kind == kind)

    def calls_by_kind(self):
        with self._lock:
            counts = {"chat": 0, "models": 0}
            for r in self.requests:
                counts[r.kind] = counts.get(r.kind, 0) + 1
            return counts

    def requests_of(self, kind):
        with self._lock:
            return [r for r in self.requests if r.kind == kind]

    # Transport contract --------------------------------------------------

    def send(self, method, url, headers, body, timeout):
        if body is not None and not isinstance(body, bytes):
            raise AssertionError("transport body must be bytes or None, got %r" % type(body))
        kind = {CHAT_URL: "chat", MODELS_URL: "models"}.get(url, "unknown")
        parsed = None
        if body is not None:
            parsed = json.loads(body.decode("utf-8"))
        with self._lock:
            self.requests.append(
                RecordedRequest(kind, method, url, dict(headers), body, parsed, timeout)
            )
            if kind == "unknown":
                raise AssertionError("request to an unexpected URL: %s" % url)
            if kind == "chat":
                model = parsed.get("model") if isinstance(parsed, dict) else None
                queue = self._chat.get(model)
                if queue:
                    reply = queue.popleft()
                elif self._chat_fallback is not None:
                    reply = self._chat_fallback
                else:
                    raise AssertionError("no scripted chat reply left for model %r" % model)
            elif self._model_list_queue:
                reply = self._model_list_queue.popleft()
            elif self._model_list is not None:
                reply = model_list_reply(self._model_list)
            else:
                raise AssertionError("no model list scripted")
            barrier = self._barrier if kind == "chat" else None
        if barrier is not None:
            barrier.wait()
        if callable(reply):
            reply = reply(parsed)
        if isinstance(reply, Raise):
            raise reply.exc
        return reply
