"""OpenRouter client on the Python standard library.

Plain functions: one chat completion; a batch of chat completions run in
parallel over a thread pool, each call with its own model and messages
(`chat_completions_batch`), plus a shared-messages convenience form
(`chat_completions_parallel`); and a GET of the public model list.
There is one retry only: a call sent with the web search tool that
OpenRouter refuses with HTTP 400, 404 or 422 (and not for credit, a limit or
a budget) is sent once more without the tool, and its result says search was
dropped and why. Every other failed call is one request.

Web search. With `web_search` (a WebSearch), the request carries OpenRouter's
web search server tool, pinned to one engine and bounded by the most
searches, results per search and characters per result. The reply's sources
(`message.annotations` of type `url_citation`) are kept as address, title and
whether the answer cited them, never the result text, each address and title
cut to a fixed length and at most `max_sources` of them; the number of
searches is `usage.server_tool_use_details.web_search_requests`, or None
when it is not a whole number of 0 or more. A malformed annotation is
dropped and never fails the call.

Every failure comes back as a structured result (`Failure`) instead of an
exception or `None`. `usage`, `cost` and `finish_reason` are kept whenever a
response carries them, failures included, because a failed call can still be
billed. A missing cost is `None` (unknown), never 0.

The API key, the per-call timeout and the output cap are arguments. This
module reads no settings and no environment variables, and it does not import
`backend.config`. The transport is an argument too: `UrllibTransport` is the
real one, and tests pass the fake in `tests/fake_openrouter.py`.

The real transport ignores proxy variables, loads its trust store from the
path compiled into the ssl module (so `SSL_CERT_FILE` and `SSL_CERT_DIR` have
no effect), speaks HTTPS only, never follows a redirect (urllib would forward
the `Authorization` header to the new host), and talks only to openrouter.ai.

Each call has one deadline (`timeout` seconds from its start, checked
between body reads) and a response size cap (`MAX_RESPONSE_BYTES`). The TLS
context refuses versions below TLS 1.2. In a batch, an unexpected exception
inside one call becomes that call's `internal_error` failure; the other
calls' results are returned unchanged.

The API key never appears in a result, a failure reason, a log line or
stderr: every string in a result is scrubbed of it before it is returned.
Nothing is printed and nothing is logged.
"""

import collections
import collections.abc
import concurrent.futures
import dataclasses
import http.client
import json
import math
import os
import re
import socket
import ssl
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

# -- Fixed endpoints -------------------------------------------------------
# Constants on purpose, not settings: the key must not be redirectable by an
# environment variable or a setting.
CHAT_COMPLETIONS_URL = "https://openrouter.ai/api/v1/chat/completions"
MODELS_URL = "https://openrouter.ai/api/v1/models"
ALLOWED_HOST = "openrouter.ai"
ALLOWED_SCHEME = "https"

# -- Request ---------------------------------------------------------------
METHOD_POST = "POST"
METHOD_GET = "GET"
MODEL_FIELD = "model"
MESSAGES_FIELD = "messages"
# Name of the output-cap field. Best guess: it is the only cap name that every
# model the council uses by default lists in `supported_parameters` on the
# public model list; OpenRouter's API reference marks it deprecated in favour
# of `max_completion_tokens`.
CAP_FIELD = "max_tokens"
# The only request fields `extra_body` may add. Everything else in the request
# body is set by this module: `stream` would produce a body this client cannot
# parse, and a second cap field such as `max_completion_tokens` could override
# `max_output_tokens`.
EXTRA_BODY_ALLOWED_FIELDS = frozenset({"response_format"})
# The reasoning effort is sent as {"reasoning": {"effort": <level>}}, set by
# this module only; `extra_body` may not set it.
REASONING_FIELD = "reasoning"
REASONING_EFFORT_FIELD = "effort"
# Web search is sent as {"tools": [{"type": "openrouter:web_search",
# "parameters": {...}}]}, set by this module only; `extra_body` may not set it.
# OpenRouter's own names, from its documentation of the server tool.
TOOLS_FIELD = "tools"
WEB_SEARCH_TOOL_TYPE = "openrouter:web_search"
TOOL_TYPE_FIELD = "type"
TOOL_PARAMETERS_FIELD = "parameters"
SEARCH_ENGINE_PARAMETER = "engine"
SEARCH_MAX_USES_PARAMETER = "max_uses"
SEARCH_MAX_RESULTS_PARAMETER = "max_results"
SEARCH_MAX_CHARACTERS_PARAMETER = "max_characters"
# Where a response reports the model that served it, and its reasoning tokens.
SERVED_MODEL_FIELD = "model"
COMPLETION_DETAILS_FIELD = "completion_tokens_details"
REASONING_TOKENS_FIELD = "reasoning_tokens"
# Where a searched reply reports its sources and its number of searches.
ANNOTATIONS_FIELD = "annotations"
ANNOTATION_TYPE_FIELD = "type"
URL_CITATION = "url_citation"
CITATION_URL_FIELD = "url"
CITATION_TITLE_FIELD = "title"
CITATION_UNCITED_FIELD = "uncited"
SERVER_TOOL_USE_FIELD = "server_tool_use_details"
WEB_SEARCH_REQUESTS_FIELD = "web_search_requests"
# The keys of one kept source.
SOURCE_URL = "url"
SOURCE_TITLE = "title"
SOURCE_CITED = "cited"
# A kept address must start with one of these.
WEB_ADDRESS_PREFIXES = ("http://", "https://")
# The longest address and title kept for one source, in characters. Fixed
# bounds on untrusted text, not settings; an address longer than any a
# browser keeps in practice is of no use to the reader.
SOURCE_URL_MAX_CHARS = 1000
SOURCE_TITLE_MAX_CHARS = 300
# The refusals of a call sent with the tool that are retried once without
# it: a request OpenRouter or the model's provider could not take (bad
# request, not found, not processable). The tool is in beta.
SEARCH_RETRY_STATUSES = frozenset({400, 404, 422})
AUTHORIZATION_HEADER = "Authorization"
BEARER_PREFIX = "Bearer "
CONTENT_TYPE_HEADER = "Content-Type"
ACCEPT_HEADER = "Accept"
JSON_MEDIA_TYPE = "application/json"
BODY_ENCODING = "utf-8"

# -- Response --------------------------------------------------------------
HTTP_OK = 200
REDIRECT_STATUSES = range(300, 400)
RETRY_AFTER_HEADER = "retry-after"
FINISH_REASON_ERROR = "error"
# Longest excerpt of a response body kept in a failure (characters).
BODY_EXCERPT_CHARS = 500
# Bytes decoded per excerpt character: a UTF-8 character is at most 4 bytes.
EXCERPT_BYTES_PER_CHAR = 4
# Largest response body the client reads, in bytes. A longer body, or a
# Content-Length above it, is a `response_too_large` failure. A fixed safety
# bound the project owner consented to, not a setting. Basis: the public
# model list response was 910,197 bytes when measured, and a 128,000-token
# answer is about 3 MB.
MAX_RESPONSE_BYTES = 16 * 1024 * 1024
# Bytes asked for per body read call. A buffer size with no effect on
# results; fixed with the project owner's consent.
READ_CHUNK_BYTES = 64 * 1024
# Response headers the body checks read (lower-cased, as stored).
CONTENT_LENGTH_HEADER = "content-length"
CONTENT_ENCODING_HEADER = "content-encoding"
TRANSFER_ENCODING_HEADER = "transfer-encoding"
IDENTITY_ENCODING = "identity"

# -- TLS -------------------------------------------------------------------
# Lowest TLS version accepted. A protocol floor, not a setting: TLS 1.0 and
# 1.1 are deprecated (RFC 8996), and some Python builds still allow them by
# default.
TLS_MINIMUM_VERSION = ssl.TLSVersion.TLSv1_2
# What the API key is replaced with wherever it would appear in a result.
REDACTION = "[redacted]"
# OpenRouter's error texts can carry a link to the key's settings page, whose
# last part is the key's identifier: 64 hex characters after "/keys/". The
# hex is replaced with REDACTION wherever text is kept or returned; an
# ordinary URL and hex text not after "/keys/" are left as they are.
KEY_IDENTIFIER_PATTERN = re.compile(r"(/keys/)[0-9A-Fa-f]{64}(?![0-9A-Fa-f])")
# Characters an identifier can add after a cut point: "/keys/" and the hex.
KEY_IDENTIFIER_CHARS = len("/keys/") + 64

# -- Refusals for credit or a spent limit ------------------------------------
# OpenRouter's own vocabulary (status codes and `error.metadata.limit_source`
# values from its documentation), not configurable behaviour. A refusal is
# identified by its HTTP status and `limit_source` only, never by its text.
LIMIT_SOURCE_FIELD = "limit_source"
CAUSE_CREDITS = "credits"
CAUSE_KEY_LIMIT = "key_limit"
CAUSE_BUDGET = "budget"
# The refusals that stop a run: another call cannot be paid for either.
LIMIT_REFUSALS = {
    (402, "openrouter_credits"): CAUSE_CREDITS,
    (402, "openrouter_key_limit"): CAUSE_KEY_LIMIT,
    (403, "openrouter_key_limit"): CAUSE_KEY_LIMIT,
    (403, "openrouter_guardrail_budget"): CAUSE_BUDGET,
    (403, "openrouter_workspace_budget"): CAUSE_BUDGET,
}
# The refusals made before a request reaches a model, so they cost nothing:
# the five above and the temporary in-flight refusal, which does not stop a run.
UNPAID_REFUSALS = frozenset(LIMIT_REFUSALS) | {(402, "openrouter_in_flight_budget")}

# -- Failure kinds ---------------------------------------------------------
KIND_HTTP_STATUS = "http_status"
KIND_REDIRECT_REFUSED = "redirect_refused"
KIND_TIMEOUT = "timeout"
KIND_NETWORK = "network"
KIND_TLS = "tls"
KIND_TRUST_STORE = "trust_store_unavailable"
KIND_HOST_NOT_ALLOWED = "host_not_allowed"
KIND_MALFORMED_JSON = "malformed_json"
# HTTP 200 whose body is only white space: OpenRouter keeps a slow request
# alive with blank padding, and a body of nothing else means no answer came.
KIND_BLANK_BODY = "blank_body"
KIND_MALFORMED_RESPONSE = "malformed_response"
KIND_MISSING_CHOICES = "missing_choices"
KIND_ERROR_IN_BODY = "error_in_body"
KIND_ERROR_ON_CHOICE = "error_on_choice"
KIND_ERROR_FINISH_REASON = "error_finish_reason"
KIND_EMPTY_CONTENT = "empty_content"
KIND_RESPONSE_TOO_LARGE = "response_too_large"
KIND_INTERNAL_ERROR = "internal_error"


# -- Results ---------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class Failure:
    """Why a call failed. `message` is a full sentence for the reader."""

    kind: str
    message: str
    http_status: Optional[int] = None
    error_code: Any = None
    error_message: Optional[str] = None
    error_metadata: Optional[Dict[str, Any]] = None
    retry_after: Optional[str] = None
    body_excerpt: Optional[str] = None


@dataclasses.dataclass(frozen=True)
class ChatResult:
    """One chat completion. `ok` is True only with non-empty text content.

    `cost` is OpenRouter's `usage.cost` (credits) or None when unknown.
    `model` is the id requested. `served_model` is the id the response says
    served the call (text from outside), or None. `reasoning_tokens` is
    `usage.completion_tokens_details.reasoning_tokens`, or None when unknown.
    """

    model: str
    ok: bool
    content: Optional[str]
    finish_reason: Optional[str]
    usage: Optional[Dict[str, Any]]
    cost: Optional[float]
    reasoning_details: Any
    failure: Optional[Failure]
    served_model: Optional[str] = None
    reasoning_tokens: Optional[int] = None
    # Web search: whether the call was sent with the tool; the number of
    # searches (None when unknown, never 0 by default); the sources kept, as
    # {"url", "title", "cited"}; and whether the tool was dropped for a
    # retry, with the refusal's sentence.
    web_search: bool = False
    web_searches: Optional[int] = None
    web_sources: Tuple[Dict[str, Any], ...] = ()
    web_search_dropped: bool = False
    web_search_dropped_reason: Optional[str] = None

    @property
    def cost_known(self):
        return self.cost is not None

    def as_dict(self):
        return _rebuild(self, None, dataclass_as_dict=True)


@dataclasses.dataclass(frozen=True)
class WebSearch:
    """The web search tool's settings for one call: the engine, the most
    searches, results per search and characters per result (all sent), and
    the most sources kept from the reply (not sent)."""

    engine: str
    max_uses: int
    max_results: int
    max_characters: int
    max_sources: int


@dataclasses.dataclass(frozen=True)
class ModelListResult:
    """The public model list: `models` is the `data` array, or None on failure."""

    ok: bool
    models: Optional[List[Dict[str, Any]]]
    failure: Optional[Failure]

    def as_dict(self):
        return _rebuild(self, None, dataclass_as_dict=True)


# -- Transport -------------------------------------------------------------

TransportResponse = collections.namedtuple("TransportResponse", ["status", "headers", "body"])


class TrustStoreError(Exception):
    """The compiled-in CA file is missing or unusable, or the TLS floor
    cannot be set; no request is sent."""


class ResponseTooLargeError(Exception):
    """A response body is longer than MAX_RESPONSE_BYTES; reading stopped."""


def _pin_tls_floor(context):
    """Refuse TLS versions below TLS_MINIMUM_VERSION, or raise TrustStoreError.

    Uses `minimum_version` where the ssl module can set it, and otherwise the
    `OP_NO_TLSv1` and `OP_NO_TLSv1_1` options. If neither takes effect, no
    context is returned.
    """
    try:
        context.minimum_version = TLS_MINIMUM_VERSION
        if context.minimum_version == TLS_MINIMUM_VERSION:
            return
    except (AttributeError, ValueError, ssl.SSLError):
        pass
    try:
        context.options |= ssl.OP_NO_TLSv1 | ssl.OP_NO_TLSv1_1
        if context.options & ssl.OP_NO_TLSv1 and context.options & ssl.OP_NO_TLSv1_1:
            return
    except (AttributeError, ValueError, ssl.SSLError):
        pass
    raise TrustStoreError(
        "The TLS context could not be limited to TLS 1.2 or newer, so no HTTPS "
        "request was sent."
    )


def build_tls_context():
    """A TLS context trusting only the CA file compiled into the ssl module.

    `ssl.get_default_verify_paths().openssl_cafile` is the build's own path;
    unlike `create_default_context()`, `load_default_certs()` and the
    `.cafile` field, it does not follow `SSL_CERT_FILE` or `SSL_CERT_DIR`.
    """
    cafile = ssl.get_default_verify_paths().openssl_cafile
    if not cafile or not os.path.isfile(cafile):
        raise TrustStoreError(
            "The trust store compiled into Python's ssl module (%s) does not exist, "
            "so no HTTPS request was sent." % (cafile,)
        )
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    context.verify_mode = ssl.CERT_REQUIRED
    context.check_hostname = True
    _pin_tls_floor(context)
    try:
        context.load_verify_locations(cafile=cafile)
    except (ssl.SSLError, OSError) as exc:
        raise TrustStoreError(
            "The trust store compiled into Python's ssl module (%s) could not be "
            "loaded (%s: %s), so no HTTPS request was sent." % (cafile, type(exc).__name__, exc)
        )
    return context


def build_opener():
    """The real opener: HTTPS only, no proxy, no redirect handling.

    Built from an empty `OpenerDirector` rather than `urllib.request.build_opener`,
    which would add a `ProxyHandler` reading proxy variables and the system
    proxy settings, and an `HTTPRedirectHandler` that forwards headers.
    A 3xx therefore reaches the default error handler and comes back as an
    `HTTPError`; an `http://` URL is refused by `UnknownHandler`.
    """
    context = build_tls_context()
    opener = urllib.request.OpenerDirector()
    for handler in (
        urllib.request.UnknownHandler(),
        urllib.request.HTTPSHandler(context=context),
        urllib.request.HTTPDefaultErrorHandler(),
        urllib.request.HTTPErrorProcessor(),
    ):
        opener.add_handler(handler)
    return opener


def _lower_headers(headers):
    if headers is None:
        return {}
    return {str(name).lower(): str(value) for name, value in headers.items()}


def _declared_length(headers):
    """The body length a response's Content-Length declares, or None.

    None when there is no usable Content-Length, or when the response also
    has a Transfer-Encoding, which overrides Content-Length in HTTP/1.1.
    """
    if TRANSFER_ENCODING_HEADER in headers:
        return None
    value = headers.get(CONTENT_LENGTH_HEADER)
    if value is None:
        return None
    value = value.strip()
    if not (value.isascii() and value.isdigit()):
        return None
    return int(value)


def _content_encoded(headers):
    encoding = headers.get(CONTENT_ENCODING_HEADER, "").strip().lower()
    return encoding not in ("", IDENTITY_ENCODING)


class UrllibTransport(object):
    """The real transport over the hardened opener (built on first use).

    Timing. Each call has one deadline, `timeout` seconds after `send`
    starts, measured with `clock`. The deadline is checked before each body
    read call; a body still arriving after it is a timeout. One read call
    asks for at most READ_CHUNK_BYTES but can involve many socket reads (a
    chunked body, for example), each bounded by `timeout` as the socket
    timeout, so a single read call can last longer than `timeout`.
    Connecting, the TLS handshake and the status line and headers are each
    bounded per socket operation by `timeout`, with no bound on their total;
    the deadline is not checked during them, but time spent there counts
    against it. This module does not provide a hard wall-clock limit on a
    call.

    Size. A Content-Length above MAX_RESPONSE_BYTES is refused before the
    body is read, and reading stops once a body passes MAX_RESPONSE_BYTES.
    A body shorter than its Content-Length, when the response is not
    content-encoded, is an incomplete read, not a response.
    """

    def __init__(self, opener=None, clock=time.monotonic):
        self._opener = opener
        self._clock = clock
        self._lock = threading.Lock()

    def _get_opener(self):
        with self._lock:
            if self._opener is None:
                self._opener = build_opener()
            return self._opener

    def send(self, method, url, headers, body, timeout):
        started = self._clock()
        opener = self._get_opener()
        request = urllib.request.Request(url, data=body, headers=dict(headers), method=method)
        try:
            response = opener.open(request, timeout=timeout)
        except urllib.error.HTTPError as exc:
            try:
                received = _lower_headers(exc.headers)
                return TransportResponse(
                    exc.code, received, self._read_body(exc, received, started, timeout)
                )
            finally:
                exc.close()
        try:
            received = _lower_headers(response.headers)
            return TransportResponse(
                response.status, received, self._read_body(response, received, started, timeout)
            )
        finally:
            response.close()

    def _read_body(self, stream, headers, started, timeout):
        declared = _declared_length(headers)
        if declared is not None and declared > MAX_RESPONSE_BYTES:
            raise ResponseTooLargeError(
                "the response declares %d bytes, more than %d" % (declared, MAX_RESPONSE_BYTES)
            )
        # read1 returns what is available; read(n) would wait for all n bytes.
        read = getattr(stream, "read1", None) or stream.read
        chunks = []
        size = 0
        while True:
            if self._clock() - started > timeout:
                raise TimeoutError(
                    "the response was still arriving %s seconds after the call started" % (timeout,)
                )
            chunk = read(min(READ_CHUNK_BYTES, MAX_RESPONSE_BYTES + 1 - size))
            if not chunk:
                data = b"".join(chunks)
                if declared is not None and size < declared and not _content_encoded(headers):
                    raise http.client.IncompleteRead(data, declared - size)
                return data
            size += len(chunk)
            if size > MAX_RESPONSE_BYTES:
                raise ResponseTooLargeError(
                    "the response body is longer than %d bytes" % MAX_RESPONSE_BYTES
                )
            chunks.append(chunk)


# -- Request plumbing ------------------------------------------------------


def _check_url(url):
    parts = urllib.parse.urlsplit(url)
    if parts.scheme == ALLOWED_SCHEME and parts.hostname == ALLOWED_HOST and parts.port is None:
        return None
    return Failure(
        KIND_HOST_NOT_ALLOWED,
        "The client refused to send a request to %s://%s because it only talks to %s over %s."
        % (parts.scheme, parts.netloc, ALLOWED_HOST, ALLOWED_SCHEME),
    )


def _describe(exc):
    return "%s: %s" % (type(exc).__name__, exc)


def _send(transport, method, url, headers, body, timeout):
    """Send one request. Returns (response, None) or (None, Failure)."""
    refused = _check_url(url)
    if refused is not None:
        return None, refused
    try:
        return transport.send(method, url, headers, body, timeout), None
    except TrustStoreError as exc:
        return None, Failure(KIND_TRUST_STORE, str(exc))
    except ResponseTooLargeError as exc:
        return None, Failure(
            KIND_RESPONSE_TOO_LARGE,
            "OpenRouter's response was too large, so the client stopped reading it (%s)."
            % _describe(exc),
        )
    except (socket.timeout, TimeoutError) as exc:
        return None, _timeout_failure(timeout, exc)
    except urllib.error.URLError as exc:
        reason = exc.reason
        if isinstance(reason, (socket.timeout, TimeoutError)):
            return None, _timeout_failure(timeout, reason)
        if isinstance(reason, ssl.SSLError):
            return None, _tls_failure(reason)
        return None, Failure(
            KIND_NETWORK,
            "The request to OpenRouter failed before a response arrived (%s)." % _describe(exc),
        )
    except ssl.SSLError as exc:
        return None, _tls_failure(exc)
    except (http.client.HTTPException, OSError) as exc:
        return None, Failure(
            KIND_NETWORK,
            "The connection to OpenRouter failed (%s)." % _describe(exc),
        )


def _timeout_failure(timeout, exc):
    return Failure(
        KIND_TIMEOUT,
        "The request to OpenRouter timed out (limit %s seconds; %s). It was not retried."
        % (timeout, _describe(exc)),
    )


def _tls_failure(exc):
    return Failure(
        KIND_TLS,
        "The secure connection to OpenRouter could not be established (%s)." % _describe(exc),
    )


# -- Response parsing ------------------------------------------------------


def _excerpt(body, secret):
    """The first BODY_EXCERPT_CHARS characters of a body, with the key and the
    key identifier redacted.

    Both are redacted before the cut, so no part of either can remain at the
    edge. The bytes decoded are extended by the key's length and by an
    identifier's, so one that starts inside the excerpt is decoded whole
    before it is redacted.
    """
    window = BODY_EXCERPT_CHARS * EXCERPT_BYTES_PER_CHAR + KEY_IDENTIFIER_CHARS
    if secret:
        window += len(secret.encode(BODY_ENCODING))
    text = body[:window].decode(BODY_ENCODING, "replace")
    if secret:
        text = text.replace(secret, REDACTION)
    return scrub_key_identifier(text)[:BODY_EXCERPT_CHARS]


# What _parse_json gives for JSON nested too deeply for the json module.
_TOO_DEEP = object()


def _parse_json(body):
    """Returns (True, value); (False, None) for a body that is not valid JSON;
    or (False, _TOO_DEEP) for JSON nested too deeply to parse."""
    try:
        return True, json.loads(body.decode(BODY_ENCODING))
    except RecursionError:
        return False, _TOO_DEEP
    except ValueError:
        return False, None


def _error_fields(error):
    """(code, message, metadata) from an OpenRouter error object."""
    if not isinstance(error, dict):
        return None, (error if isinstance(error, str) else None), None
    code = error.get("code")
    if isinstance(code, bool) or not isinstance(code, (int, str)):
        code = None
    message = error.get("message")
    if not isinstance(message, str):
        message = None
    metadata = error.get("metadata")
    if not isinstance(metadata, dict):
        metadata = None
    return code, message, metadata


def _status_failure(response, data, secret):
    status = response.status
    retry_after = response.headers.get(RETRY_AFTER_HEADER)
    if status in REDIRECT_STATUSES:
        return Failure(
            KIND_REDIRECT_REFUSED,
            "OpenRouter answered HTTP %d, a redirect. The client does not follow "
            "redirects, so no second request was sent." % status,
            http_status=status,
        )
    error = data.get("error") if isinstance(data, dict) else None
    if isinstance(error, dict):
        code, message, metadata = _error_fields(error)
        text = "OpenRouter returned HTTP %d (error code %s): %s" % (status, code, message)
        if retry_after is not None:
            text += " OpenRouter asked to wait %s seconds (Retry-After); the client does not retry." % retry_after
        return Failure(
            KIND_HTTP_STATUS, text, http_status=status, error_code=code,
            error_message=message, error_metadata=metadata, retry_after=retry_after,
        )
    return Failure(
        KIND_HTTP_STATUS,
        "OpenRouter returned HTTP %d with a body that is not an OpenRouter error object." % status,
        http_status=status, retry_after=retry_after, body_excerpt=_excerpt(response.body, secret),
    )


def _body_error_failure(kind, where, error):
    code, message, metadata = _error_fields(error)
    return Failure(
        kind,
        "OpenRouter answered HTTP 200 but reported an error %s (error code %s): %s"
        % (where, code, message),
        error_code=code, error_message=message, error_metadata=metadata,
    )


def _malformed_json(response, secret, model_list=False):
    if not response.body.strip() and model_list:
        # The model list is free and has no model provider behind it.
        return Failure(KIND_BLANK_BODY,
                       "OpenRouter answered HTTP 200 but sent an empty model list body.")
    if not response.body.strip():
        return Failure(
            KIND_BLANK_BODY,
            "OpenRouter answered HTTP 200 but sent only blank keep-alive padding and no "
            "answer, so the model's provider most likely failed. The call may still have "
            "been billed.",
        )
    return Failure(
        KIND_MALFORMED_JSON,
        "OpenRouter answered HTTP 200 with a body that is not valid JSON.",
        body_excerpt=_excerpt(response.body, secret),
    )


def _malformed(text):
    return Failure(KIND_MALFORMED_RESPONSE, text)


def _cost_from(usage):
    """`usage.cost` when it is a finite, non-negative number; else None (unknown)."""
    if not isinstance(usage, dict):
        return None
    value = usage.get("cost")
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    if not math.isfinite(value) or value < 0:
        return None
    return value


def _served_model_from(obj):
    """The response's `model` when it is non-empty text; else None."""
    value = obj.get(SERVED_MODEL_FIELD)
    return value if isinstance(value, str) and value else None


def _reasoning_tokens_from(usage):
    """`usage.completion_tokens_details.reasoning_tokens` when it is a whole
    number of 0 or more; else None (unknown, never 0)."""
    if not isinstance(usage, dict):
        return None
    details = usage.get(COMPLETION_DETAILS_FIELD)
    if not isinstance(details, dict):
        return None
    value = details.get(REASONING_TOKENS_FIELD)
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return None
    return value


def _web_searches_from(usage):
    """`usage.server_tool_use_details.web_search_requests` when it is a
    whole number of 0 or more; else None (unknown, never 0)."""
    if not isinstance(usage, dict):
        return None
    details = usage.get(SERVER_TOOL_USE_FIELD)
    if not isinstance(details, dict):
        return None
    value = details.get(WEB_SEARCH_REQUESTS_FIELD)
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return None
    return value


def _cut_clean(text, limit, secret):
    """The first `limit` characters of `text`, with the key and the key
    identifier redacted before the cut, so no part of either can remain at
    the edge."""
    if secret:
        text = text.replace(secret, REDACTION)
    return scrub_key_identifier(text)[:limit]


def _source_from(annotation, secret):
    """One kept source from one annotation, or None when it is not a
    url_citation with a web address."""
    if not isinstance(annotation, dict) or annotation.get(ANNOTATION_TYPE_FIELD) != URL_CITATION:
        return None
    citation = annotation.get(URL_CITATION)
    if not isinstance(citation, dict):
        return None
    url = citation.get(CITATION_URL_FIELD)
    if not isinstance(url, str) or not url.startswith(WEB_ADDRESS_PREFIXES):
        return None
    title = citation.get(CITATION_TITLE_FIELD)
    uncited = citation.get(CITATION_UNCITED_FIELD)
    cited = None
    if uncited is True:
        cited = False
    elif uncited is False:
        cited = True
    return {
        SOURCE_URL: _cut_clean(url, SOURCE_URL_MAX_CHARS, secret),
        SOURCE_TITLE: (_cut_clean(title, SOURCE_TITLE_MAX_CHARS, secret)
                       if isinstance(title, str) else None),
        SOURCE_CITED: cited,
    }


def _web_sources_from(message, max_sources, secret):
    """At most `max_sources` sources from the message's annotations, in order."""
    annotations = message.get(ANNOTATIONS_FIELD) if isinstance(message, dict) else None
    if not isinstance(annotations, list):
        return ()
    kept = []
    for annotation in annotations:
        if len(kept) >= max_sources:
            break
        source = _source_from(annotation, secret)
        if source is not None:
            kept.append(source)
    return tuple(kept)


def _chat_from_response(model, response, secret, web_search=None):
    parsed_ok, data = _parse_json(response.body)
    obj = data if isinstance(data, dict) else {}
    usage = obj.get("usage") if isinstance(obj.get("usage"), dict) else None
    choices = obj.get("choices")
    choice = None
    if isinstance(choices, list) and choices and isinstance(choices[0], dict):
        choice = choices[0]
    message = choice.get("message") if choice is not None else None
    if not isinstance(message, dict):
        message = None
    finish_reason = choice.get("finish_reason") if choice is not None else None
    if not isinstance(finish_reason, str):
        finish_reason = None
    content = message.get("content") if message is not None else None
    reasoning_details = message.get("reasoning_details") if message is not None else None

    searched = web_search is not None

    def result(failure):
        return ChatResult(
            model=model,
            ok=failure is None,
            content=content if isinstance(content, str) else None,
            finish_reason=finish_reason,
            usage=usage,
            cost=_cost_from(usage),
            reasoning_details=reasoning_details,
            failure=failure,
            served_model=_served_model_from(obj),
            reasoning_tokens=_reasoning_tokens_from(usage),
            web_search=searched,
            web_searches=_web_searches_from(usage) if searched else None,
            web_sources=(_web_sources_from(message, web_search.max_sources, secret)
                         if searched else ()),
        )

    if response.status != HTTP_OK:
        return result(_status_failure(response, data if parsed_ok else None, secret))
    if not parsed_ok:
        if data is _TOO_DEEP:
            return result(_malformed("OpenRouter answered HTTP 200 with JSON nested too deeply to read."))
        return result(_malformed_json(response, secret))
    if not isinstance(data, dict):
        return result(_malformed("OpenRouter answered HTTP 200 with JSON that is not an object."))
    if obj.get("error") is not None:
        return result(_body_error_failure(KIND_ERROR_IN_BODY, "in the response body", obj["error"]))
    if not isinstance(choices, list) or not choices:
        return result(Failure(KIND_MISSING_CHOICES, "OpenRouter answered HTTP 200 without any choices."))
    if choice is not None and choice.get("error") is not None:
        return result(_body_error_failure(KIND_ERROR_ON_CHOICE, "on the choice", choice["error"]))
    if choice is None or message is None:
        return result(_malformed("OpenRouter's first choice has no message object."))
    if finish_reason == FINISH_REASON_ERROR:
        return result(Failure(
            KIND_ERROR_FINISH_REASON,
            "OpenRouter answered HTTP 200 but the model stopped with finish_reason \"error\".",
        ))
    if content is None or (isinstance(content, str) and not content.strip()):
        return result(Failure(
            KIND_EMPTY_CONTENT,
            "The model returned no text (finish_reason %s). The call may still have been billed."
            % (json.dumps(finish_reason),),
        ))
    if not isinstance(content, str):
        return result(_malformed("The model's content is not a string."))
    return result(None)


def _models_from_response(response):
    def failed(failure):
        return ModelListResult(ok=False, models=None, failure=failure)

    parsed_ok, data = _parse_json(response.body)
    if response.status != HTTP_OK:
        return failed(_status_failure(response, data if parsed_ok else None, None))
    if not parsed_ok:
        if data is _TOO_DEEP:
            return failed(_malformed("The model list is JSON nested too deeply to read."))
        return failed(_malformed_json(response, None, model_list=True))
    if not isinstance(data, dict):
        return failed(_malformed("The model list is JSON but not an object."))
    if data.get("error") is not None:
        return failed(_body_error_failure(KIND_ERROR_IN_BODY, "in the model list", data["error"]))
    entries = data.get("data")
    if not isinstance(entries, list):
        return failed(_malformed("The model list has no \"data\" array."))
    for entry in entries:
        if not isinstance(entry, dict) or not isinstance(entry.get("id"), str):
            return failed(_malformed("The model list has an entry without a string \"id\"."))
    return ModelListResult(ok=True, models=entries, failure=None)


# -- Refusals ----------------------------------------------------------------


def _refusal_pair(failure):
    """(HTTP status, limit_source) of an HTTP refusal, or None. Takes a
    Failure or its dict form and reads nothing but the kind, the status and
    the metadata's limit_source; never the message text."""
    if isinstance(failure, Failure):
        kind, status, metadata = failure.kind, failure.http_status, failure.error_metadata
    elif isinstance(failure, collections.abc.Mapping):
        kind = failure.get("kind")
        status = failure.get("http_status")
        metadata = failure.get("error_metadata")
    else:
        return None
    if kind != KIND_HTTP_STATUS or isinstance(status, bool) or not isinstance(status, int):
        return None
    if not isinstance(metadata, collections.abc.Mapping):
        return None
    source = metadata.get(LIMIT_SOURCE_FIELD)
    if not isinstance(source, str):
        return None
    return status, source


def limit_refusal(failure):
    """The cause (one of CAUSE_CREDITS, CAUSE_KEY_LIMIT, CAUSE_BUDGET) of a
    refusal that stops a run, or None."""
    pair = _refusal_pair(failure)
    return None if pair is None else LIMIT_REFUSALS.get(pair)


def refused_unpaid(failure):
    """Whether OpenRouter refused the call before it reached a model."""
    return _refusal_pair(failure) in UNPAID_REFUSALS


# -- Secret scrubbing ------------------------------------------------------


def scrub_key_identifier(text):
    """`text` with every key identifier after "/keys/" replaced by REDACTION."""
    if not isinstance(text, str):
        return text
    return KEY_IDENTIFIER_PATTERN.sub(lambda match: match.group(1) + REDACTION, text)



def _parts(node):
    """The values a container holds, in order, or None for a leaf."""
    if isinstance(node, dict):
        parts = []
        for key, item in node.items():
            parts.append(key)
            parts.append(item)
        return parts
    if isinstance(node, (list, tuple)):
        return list(node)
    if dataclasses.is_dataclass(node) and not isinstance(node, type):
        return [getattr(node, field.name) for field in dataclasses.fields(node)]
    return None


def _assemble(node, parts, dataclass_as_dict):
    """A new container like `node`, holding `parts` (from _parts)."""
    if isinstance(node, dict):
        return dict(zip(parts[0::2], parts[1::2]))
    if isinstance(node, list):
        return parts
    if isinstance(node, tuple):
        return tuple(parts)
    values = {field.name: part for field, part in zip(dataclasses.fields(node), parts)}
    if dataclass_as_dict:
        return values
    return dataclasses.replace(node, **values)


def _rebuild(value, secret, dataclass_as_dict):
    """A copy of `value` with `secret` replaced in every string, and the key
    identifier scrubbed from every string whatever the secret.

    Dicts (keys included), lists and tuples are copied; a dataclass instance
    is copied with `dataclasses.replace`, or becomes a dict of its fields when
    `dataclass_as_dict` is true. Other values are kept. The walk uses an
    explicit stack instead of recursion, so no nesting depth can make it
    raise RecursionError.
    """
    done = []
    stack = [(False, value, 0)]
    while stack:
        build, node, count = stack.pop()
        if build:
            parts = done[len(done) - count:]
            del done[len(done) - count:]
            done.append(_assemble(node, parts, dataclass_as_dict))
            continue
        if isinstance(node, str):
            text = node.replace(secret, REDACTION) if secret else node
            done.append(scrub_key_identifier(text))
            continue
        parts = _parts(node)
        if parts is None:
            done.append(node)
            continue
        stack.append((True, node, len(parts)))
        stack.extend((False, part, 0) for part in reversed(parts))
    return done[0]


def _scrub(value, secret):
    return _rebuild(value, secret, dataclass_as_dict=False)


# -- Argument checks -------------------------------------------------------


def _check_timeout(timeout):
    if isinstance(timeout, bool) or not isinstance(timeout, (int, float)):
        raise ValueError("timeout must be a number of seconds")
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("timeout must be a positive, finite number of seconds")


def _check_reasoning_effort(reasoning_effort):
    if reasoning_effort is None:
        return
    if not isinstance(reasoning_effort, str) or not reasoning_effort:
        raise ValueError("reasoning_effort must be None or a non-empty string")


def _whole_number(value, name, minimum):
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError("web_search.%s must be a whole number of at least %d" % (name, minimum))


def _check_web_search(web_search):
    if web_search is None:
        return
    if not isinstance(web_search, WebSearch):
        raise ValueError("web_search must be None or a WebSearch")
    engine = web_search.engine
    if not isinstance(engine, str) or not engine or any(
            ch.isspace() or not ch.isprintable() for ch in engine):
        raise ValueError("web_search.engine must be one word of text")
    for name in ("max_uses", "max_results", "max_characters", "max_sources"):
        _whole_number(getattr(web_search, name), name, 1)


def _check_chat_arguments(api_key, timeout, max_output_tokens, extra_body, reasoning_effort=None,
                          web_search=None):
    # Messages here never include the key itself.
    if not isinstance(api_key, str) or not api_key:
        raise ValueError("api_key must be a non-empty string")
    if not api_key.isascii():
        raise ValueError("api_key must contain only ASCII characters")
    if any(ch.isspace() or not ch.isprintable() for ch in api_key):
        raise ValueError("api_key must not contain whitespace or control characters")
    _check_timeout(timeout)
    if max_output_tokens is not None:
        if isinstance(max_output_tokens, bool) or not isinstance(max_output_tokens, int):
            raise ValueError("max_output_tokens must be a whole number or None")
        if max_output_tokens <= 0:
            raise ValueError("max_output_tokens must be positive")
    _check_reasoning_effort(reasoning_effort)
    _check_web_search(web_search)
    if extra_body is None:
        return None
    if not isinstance(extra_body, collections.abc.Mapping):
        raise ValueError("extra_body must be a mapping of field names to values")
    # One copy, read once: the checks below and the request both use it, so a
    # mapping that hides names from iteration or changes after this read
    # cannot add a field.
    fields = dict(extra_body)
    if any(type(name) is not str for name in fields):
        raise ValueError("extra_body field names must be plain strings")
    refused = sorted(name for name in fields if name not in EXTRA_BODY_ALLOWED_FIELDS)
    if refused:
        raise ValueError(
            "extra_body may only set %s; it may not set %s"
            % (", ".join(sorted(EXTRA_BODY_ALLOWED_FIELDS)), ", ".join(refused))
        )
    try:
        json.dumps(fields)
    except (TypeError, ValueError, RecursionError) as exc:
        raise ValueError(
            "extra_body values must be encodable as JSON (%s)" % type(exc).__name__
        ) from None
    return fields


# -- Public functions ------------------------------------------------------


def _search_tool(web_search):
    return [{
        TOOL_TYPE_FIELD: WEB_SEARCH_TOOL_TYPE,
        TOOL_PARAMETERS_FIELD: {
            SEARCH_ENGINE_PARAMETER: web_search.engine,
            SEARCH_MAX_USES_PARAMETER: web_search.max_uses,
            SEARCH_MAX_RESULTS_PARAMETER: web_search.max_results,
            SEARCH_MAX_CHARACTERS_PARAMETER: web_search.max_characters,
        },
    }]


def _request_once(model, messages, api_key, timeout, max_output_tokens, transport, fields,
                  reasoning_effort, web_search):
    """One request; an unscrubbed ChatResult. Raises ValueError for a body
    that cannot be encoded as JSON."""
    payload = {MODEL_FIELD: model, MESSAGES_FIELD: list(messages)}
    if max_output_tokens is not None:
        payload[CAP_FIELD] = max_output_tokens
    if reasoning_effort is not None:
        payload[REASONING_FIELD] = {REASONING_EFFORT_FIELD: reasoning_effort}
    if web_search is not None:
        payload[TOOLS_FIELD] = _search_tool(web_search)
    if fields:
        payload.update(fields)
    headers = {
        AUTHORIZATION_HEADER: BEARER_PREFIX + api_key,
        CONTENT_TYPE_HEADER: JSON_MEDIA_TYPE,
        ACCEPT_HEADER: JSON_MEDIA_TYPE,
    }
    try:
        body = json.dumps(payload).encode(BODY_ENCODING)
    except (TypeError, ValueError, RecursionError) as exc:
        raise ValueError(
            "the request could not be encoded as JSON (%s)" % type(exc).__name__
        ) from None
    response, failure = _send(transport, METHOD_POST, CHAT_COMPLETIONS_URL, headers, body, timeout)
    if failure is not None:
        return ChatResult(
            model=model, ok=False, content=None, finish_reason=None, usage=None,
            cost=None, reasoning_details=None, failure=failure,
            web_search=web_search is not None,
        )
    return _chat_from_response(model, response, api_key, web_search)


def _refused_for_the_tool(result):
    """Whether a call sent with the web search tool is sent once more
    without it: an HTTP 400, 404 or 422 refusal that the run does not stop
    on and that reported no cost, so a second request cannot pay twice."""
    failure = result.failure
    if result.ok or failure is None or failure.kind != KIND_HTTP_STATUS:
        return False
    if failure.http_status not in SEARCH_RETRY_STATUSES:
        return False
    if limit_refusal(failure) is not None or refused_unpaid(failure):
        return False
    return not result.cost


def chat_completion(
    model: str,
    messages: Sequence[Mapping[str, Any]],
    *,
    api_key: str,
    timeout: float,
    max_output_tokens: Optional[int],
    transport: Any,
    extra_body: Optional[Mapping[str, Any]] = None,
    reasoning_effort: Optional[str] = None,
    web_search: Optional[WebSearch] = None
) -> ChatResult:
    """One chat completion for one model. Never raises for a failed call.

    `max_output_tokens=None` sends no cap; an int is sent as `max_tokens`.
    `extra_body` is the only way to add request fields: a mapping whose names
    must all be in EXTRA_BODY_ALLOWED_FIELDS (only `response_format`).
    `reasoning_effort=None` sends no reasoning field; a level is sent as
    `"reasoning": {"effort": <level>}`. `web_search=None` sends no tool; a
    WebSearch is sent as the `tools` field, and a refusal of it may be sent
    once more without the tool (see the module's description).
    The key must be ASCII.
    Invalid arguments, including messages or fields that cannot be encoded
    as JSON, raise ValueError before any request is sent.
    """
    fields = _check_chat_arguments(api_key, timeout, max_output_tokens, extra_body,
                                   reasoning_effort, web_search)
    result = _request_once(model, messages, api_key, timeout, max_output_tokens, transport,
                           fields, reasoning_effort, web_search)
    if web_search is not None and _refused_for_the_tool(result):
        reason = result.failure.message
        result = _request_once(model, messages, api_key, timeout, max_output_tokens, transport,
                               fields, reasoning_effort, None)
        # The refused request ran no search and this one carried no tool.
        result = dataclasses.replace(result, web_search=True, web_searches=0,
                                     web_search_dropped=True, web_search_dropped_reason=reason)
    return _scrub(result, api_key)


def _isolated_call(pair, api_key, timeout, max_output_tokens, transport, extra_body,
                   reasoning_effort, web_search):
    """One call of a batch: an unexpected exception becomes this call's failure."""
    try:
        return chat_completion(
            pair.model, pair.messages, api_key=api_key, timeout=timeout,
            max_output_tokens=max_output_tokens, transport=transport, extra_body=extra_body,
            reasoning_effort=reasoning_effort, web_search=web_search,
        )
    except Exception as exc:
        failure = Failure(
            KIND_INTERNAL_ERROR,
            "The client hit an unexpected error during this call (%s). Whether the "
            "request reached OpenRouter is unknown; the other calls were not affected."
            % _describe(exc),
        )
        return _scrub(
            ChatResult(
                model=pair.model, ok=False, content=None, finish_reason=None, usage=None,
                cost=None, reasoning_details=None, failure=failure,
                web_search=web_search is not None,
            ),
            api_key,
        )


ChatCall = collections.namedtuple("ChatCall", ["model", "messages"])
ChatCall.__doc__ = "One call in a batch: a model id and that call's own messages."


def chat_completions_batch(
    calls: Sequence[Any],
    *,
    api_key: str,
    timeout: float,
    max_output_tokens: Optional[int],
    transport: Any,
    extra_body: Optional[Mapping[str, Any]] = None,
    on_result: Optional[Callable[[int, ChatResult], Any]] = None,
    reasoning_effort: Optional[str] = None,
    web_search: Optional[WebSearch] = None
) -> List[ChatResult]:
    """Several chat completions at once, one thread per call. `web_search`
    (None for none) goes with every call of the batch.

    `calls` is an ordered sequence of `ChatCall(model, messages)` (or
    `(model, messages)` pairs); each call carries its own messages, and the
    same model id may appear more than once. Returns one ChatResult per call,
    in the order given, failures included. An unexpected exception inside
    one call becomes that call's `internal_error` failure.

    `on_result`, when given, is called as `on_result(index, result)` once per
    call, as that call completes (completion order, which need not be call
    order), from the calling thread, never from a worker thread. If it raises
    an Exception for some results, every other result still gets its
    `on_result` call; once all calls have completed, the batch raises one
    RuntimeError whose `__cause__` is the first exception raised and whose
    message names each call whose `on_result` raised, with the exception
    type. It then returns no list; every result was handed to `on_result`.
    """
    if on_result is not None and not callable(on_result):
        raise TypeError("on_result must be callable when given")
    pairs = []
    for item in calls:
        model, messages = item
        if not isinstance(model, str) or not model:
            raise ValueError("each call needs a non-empty model id")
        pairs.append(ChatCall(model, list(messages)))
    fields = _check_chat_arguments(api_key, timeout, max_output_tokens, extra_body,
                                   reasoning_effort, web_search)
    if not pairs:
        return []
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(pairs)) as pool:
        futures = [
            pool.submit(
                _isolated_call, pair, api_key, timeout, max_output_tokens, transport, fields,
                reasoning_effort, web_search,
            )
            for pair in pairs
        ]
        if on_result is not None:
            _hand_back(futures, on_result)
        return [future.result() for future in futures]


def _hand_back(futures, on_result):
    """Give each completed result to `on_result`; raise once at the end if it raised."""
    index_of = {future: index for index, future in enumerate(futures)}
    errors = []
    for future in concurrent.futures.as_completed(futures):
        index = index_of[future]
        try:
            on_result(index, future.result())
        except Exception as exc:
            errors.append((index, exc))
    if errors:
        listed = ", ".join("call %d (%s)" % (index, type(exc).__name__) for index, exc in sorted(
            errors, key=lambda error: error[0]))
        raise RuntimeError(
            "on_result raised for %d of %d results: %s. Every result was still handed to on_result."
            % (len(errors), len(futures), listed)
        ) from errors[0][1]


def chat_completions_parallel(
    models: Sequence[str],
    messages: Sequence[Mapping[str, Any]],
    *,
    api_key: str,
    timeout: float,
    max_output_tokens: Optional[int],
    transport: Any,
    extra_body: Optional[Mapping[str, Any]] = None,
    reasoning_effort: Optional[str] = None,
    web_search: Optional[WebSearch] = None
) -> List[ChatResult]:
    """Convenience form of `chat_completions_batch`: the same messages to each model.

    Returns one ChatResult per model, in the order given, failures included.
    """
    return chat_completions_batch(
        [ChatCall(model, messages) for model in models],
        api_key=api_key, timeout=timeout, max_output_tokens=max_output_tokens,
        transport=transport, extra_body=extra_body, reasoning_effort=reasoning_effort,
        web_search=web_search,
    )


def list_models(*, timeout: float, transport: Any) -> ModelListResult:
    """GET OpenRouter's public model list. Sends no API key."""
    _check_timeout(timeout)
    headers = {ACCEPT_HEADER: JSON_MEDIA_TYPE}
    response, failure = _send(transport, METHOD_GET, MODELS_URL, headers, None, timeout)
    if failure is not None:
        return ModelListResult(ok=False, models=None, failure=failure)
    return _models_from_response(response)
