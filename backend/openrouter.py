"""OpenRouter client on the Python standard library.

Plain functions: one chat completion; a batch of chat completions run in
parallel over a thread pool, each call with its own model and messages
(`chat_completions_batch`), plus a shared-messages convenience form
(`chat_completions_parallel`); and a GET of the public model list.
There are no retries: a failed call is one request.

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

The API key never appears in a result, a failure reason, a log line or
stderr: every string in a result is scrubbed of it before it is returned.
Nothing is printed and nothing is logged.
"""

import collections
import concurrent.futures
import dataclasses
import http.client
import json
import math
import os
import socket
import ssl
import threading
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Dict, List, Mapping, Optional, Sequence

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
# Name of the output-cap field. Best guess (PR-004 research findings): the
# only cap name every default model lists in `supported_parameters`; the API
# reference marks it deprecated in favour of `max_completion_tokens`.
CAP_FIELD = "max_tokens"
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
# What the API key is replaced with wherever it would appear in a result.
REDACTION = "[redacted]"

# -- Failure kinds ---------------------------------------------------------
KIND_HTTP_STATUS = "http_status"
KIND_REDIRECT_REFUSED = "redirect_refused"
KIND_TIMEOUT = "timeout"
KIND_NETWORK = "network"
KIND_TLS = "tls"
KIND_TRUST_STORE = "trust_store_unavailable"
KIND_HOST_NOT_ALLOWED = "host_not_allowed"
KIND_MALFORMED_JSON = "malformed_json"
KIND_MALFORMED_RESPONSE = "malformed_response"
KIND_MISSING_CHOICES = "missing_choices"
KIND_ERROR_IN_BODY = "error_in_body"
KIND_ERROR_ON_CHOICE = "error_on_choice"
KIND_ERROR_FINISH_REASON = "error_finish_reason"
KIND_EMPTY_CONTENT = "empty_content"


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
    """

    model: str
    ok: bool
    content: Optional[str]
    finish_reason: Optional[str]
    usage: Optional[Dict[str, Any]]
    cost: Optional[float]
    reasoning_details: Any
    failure: Optional[Failure]

    @property
    def cost_known(self):
        return self.cost is not None

    def as_dict(self):
        return dataclasses.asdict(self)


@dataclasses.dataclass(frozen=True)
class ModelListResult:
    """The public model list: `models` is the `data` array, or None on failure."""

    ok: bool
    models: Optional[List[Dict[str, Any]]]
    failure: Optional[Failure]

    def as_dict(self):
        return dataclasses.asdict(self)


# -- Transport -------------------------------------------------------------

TransportResponse = collections.namedtuple("TransportResponse", ["status", "headers", "body"])


class TrustStoreError(Exception):
    """The compiled-in CA file is missing or unusable; no request is sent."""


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


class UrllibTransport(object):
    """The real transport over the hardened opener (built on first use)."""

    def __init__(self, opener=None):
        self._opener = opener
        self._lock = threading.Lock()

    def _get_opener(self):
        with self._lock:
            if self._opener is None:
                self._opener = build_opener()
            return self._opener

    def send(self, method, url, headers, body, timeout):
        opener = self._get_opener()
        request = urllib.request.Request(url, data=body, headers=dict(headers), method=method)
        try:
            response = opener.open(request, timeout=timeout)
        except urllib.error.HTTPError as exc:
            try:
                return TransportResponse(exc.code, _lower_headers(exc.headers), exc.read())
            finally:
                exc.close()
        try:
            return TransportResponse(response.status, _lower_headers(response.headers), response.read())
        finally:
            response.close()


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
    except socket.timeout as exc:
        return None, _timeout_failure(timeout, exc)
    except urllib.error.URLError as exc:
        reason = exc.reason
        if isinstance(reason, socket.timeout):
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
        "The request to OpenRouter timed out (no data for %s seconds; %s). It was not retried."
        % (timeout, _describe(exc)),
    )


def _tls_failure(exc):
    return Failure(
        KIND_TLS,
        "The secure connection to OpenRouter could not be established (%s)." % _describe(exc),
    )


# -- Response parsing ------------------------------------------------------


def _excerpt(body):
    return body[: BODY_EXCERPT_CHARS * 4].decode(BODY_ENCODING, "replace")[:BODY_EXCERPT_CHARS]


def _parse_json(body):
    """Returns (True, value) or (False, None)."""
    try:
        return True, json.loads(body.decode(BODY_ENCODING))
    except (ValueError, RecursionError):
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


def _status_failure(response, data):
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
        http_status=status, retry_after=retry_after, body_excerpt=_excerpt(response.body),
    )


def _body_error_failure(kind, where, error):
    code, message, metadata = _error_fields(error)
    return Failure(
        kind,
        "OpenRouter answered HTTP 200 but reported an error %s (error code %s): %s"
        % (where, code, message),
        error_code=code, error_message=message, error_metadata=metadata,
    )


def _malformed_json(response):
    return Failure(
        KIND_MALFORMED_JSON,
        "OpenRouter answered HTTP 200 with a body that is not valid JSON.",
        body_excerpt=_excerpt(response.body),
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


def _chat_from_response(model, response):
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
        )

    if response.status != HTTP_OK:
        return result(_status_failure(response, data if parsed_ok else None))
    if not parsed_ok:
        return result(_malformed_json(response))
    if not isinstance(data, dict):
        return result(_malformed("OpenRouter answered HTTP 200 with JSON that is not an object."))
    if obj.get("error") is not None:
        return result(_body_error_failure(KIND_ERROR_IN_BODY, "in the response body", obj["error"]))
    if not isinstance(choices, list) or not choices:
        return result(Failure(KIND_MISSING_CHOICES, "OpenRouter answered HTTP 200 without any choices."))
    if choice is None or message is None:
        return result(_malformed("OpenRouter's first choice has no message object."))
    if choice.get("error") is not None:
        return result(_body_error_failure(KIND_ERROR_ON_CHOICE, "on the choice", choice["error"]))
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
        return failed(_status_failure(response, data if parsed_ok else None))
    if not parsed_ok:
        return failed(_malformed_json(response))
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


# -- Secret scrubbing ------------------------------------------------------


def _scrub(value, secret):
    if isinstance(value, str):
        return value.replace(secret, REDACTION)
    if isinstance(value, dict):
        return {_scrub(k, secret): _scrub(v, secret) for k, v in value.items()}
    if isinstance(value, list):
        return [_scrub(v, secret) for v in value]
    if isinstance(value, tuple):
        return tuple(_scrub(v, secret) for v in value)
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return dataclasses.replace(
            value,
            **{f.name: _scrub(getattr(value, f.name), secret) for f in dataclasses.fields(value)}
        )
    return value


# -- Argument checks -------------------------------------------------------


def _check_timeout(timeout):
    if isinstance(timeout, bool) or not isinstance(timeout, (int, float)):
        raise ValueError("timeout must be a number of seconds")
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("timeout must be a positive, finite number of seconds")


def _check_chat_arguments(api_key, timeout, max_output_tokens, extra_body):
    # Messages here never include the key itself.
    if not isinstance(api_key, str) or not api_key:
        raise ValueError("api_key must be a non-empty string")
    if any(ch.isspace() or not ch.isprintable() for ch in api_key):
        raise ValueError("api_key must not contain whitespace or control characters")
    _check_timeout(timeout)
    if max_output_tokens is not None:
        if isinstance(max_output_tokens, bool) or not isinstance(max_output_tokens, int):
            raise ValueError("max_output_tokens must be a whole number or None")
        if max_output_tokens <= 0:
            raise ValueError("max_output_tokens must be positive")
    if extra_body is not None:
        clash = sorted({MODEL_FIELD, MESSAGES_FIELD, CAP_FIELD} & set(extra_body))
        if clash:
            raise ValueError("extra_body may not set %s" % ", ".join(clash))


# -- Public functions ------------------------------------------------------


def chat_completion(
    model: str,
    messages: Sequence[Mapping[str, Any]],
    *,
    api_key: str,
    timeout: float,
    max_output_tokens: Optional[int],
    transport: Any,
    extra_body: Optional[Mapping[str, Any]] = None
) -> ChatResult:
    """One chat completion for one model. Never raises for a failed call.

    `max_output_tokens=None` sends no cap; an int is sent as `max_tokens`.
    `extra_body` is the only way to add request fields (for example
    `response_format`); it may not override `model`, `messages` or the cap.
    Invalid arguments raise ValueError before any request is sent.
    """
    _check_chat_arguments(api_key, timeout, max_output_tokens, extra_body)
    payload = {MODEL_FIELD: model, MESSAGES_FIELD: list(messages)}
    if max_output_tokens is not None:
        payload[CAP_FIELD] = max_output_tokens
    if extra_body:
        payload.update(extra_body)
    headers = {
        AUTHORIZATION_HEADER: BEARER_PREFIX + api_key,
        CONTENT_TYPE_HEADER: JSON_MEDIA_TYPE,
        ACCEPT_HEADER: JSON_MEDIA_TYPE,
    }
    body = json.dumps(payload).encode(BODY_ENCODING)
    response, failure = _send(transport, METHOD_POST, CHAT_COMPLETIONS_URL, headers, body, timeout)
    if failure is not None:
        result = ChatResult(
            model=model, ok=False, content=None, finish_reason=None, usage=None,
            cost=None, reasoning_details=None, failure=failure,
        )
    else:
        result = _chat_from_response(model, response)
    return _scrub(result, api_key)


ChatCall = collections.namedtuple("ChatCall", ["model", "messages"])
ChatCall.__doc__ = "One call in a batch: a model id and that call's own messages."


def chat_completions_batch(
    calls: Sequence[Any],
    *,
    api_key: str,
    timeout: float,
    max_output_tokens: Optional[int],
    transport: Any,
    extra_body: Optional[Mapping[str, Any]] = None
) -> List[ChatResult]:
    """Several chat completions at once, one thread per call.

    `calls` is an ordered sequence of `ChatCall(model, messages)` (or
    `(model, messages)` pairs); each call carries its own messages, and the
    same model id may appear more than once. Returns one ChatResult per call,
    in the order given, failures included.
    """
    pairs = []
    for item in calls:
        model, messages = item
        if not isinstance(model, str) or not model:
            raise ValueError("each call needs a non-empty model id")
        pairs.append(ChatCall(model, list(messages)))
    _check_chat_arguments(api_key, timeout, max_output_tokens, extra_body)
    if not pairs:
        return []
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(pairs)) as pool:
        futures = [
            pool.submit(
                chat_completion, pair.model, pair.messages, api_key=api_key, timeout=timeout,
                max_output_tokens=max_output_tokens, transport=transport, extra_body=extra_body,
            )
            for pair in pairs
        ]
        return [future.result() for future in futures]


def chat_completions_parallel(
    models: Sequence[str],
    messages: Sequence[Mapping[str, Any]],
    *,
    api_key: str,
    timeout: float,
    max_output_tokens: Optional[int],
    transport: Any,
    extra_body: Optional[Mapping[str, Any]] = None
) -> List[ChatResult]:
    """Convenience form of `chat_completions_batch`: the same messages to each model.

    Returns one ChatResult per model, in the order given, failures included.
    """
    return chat_completions_batch(
        [ChatCall(model, messages) for model in models],
        api_key=api_key, timeout=timeout, max_output_tokens=max_output_tokens,
        transport=transport, extra_body=extra_body,
    )


def list_models(*, timeout: float, transport: Any) -> ModelListResult:
    """GET OpenRouter's public model list. Sends no API key."""
    _check_timeout(timeout)
    headers = {ACCEPT_HEADER: JSON_MEDIA_TYPE}
    response, failure = _send(transport, METHOD_GET, MODELS_URL, headers, None, timeout)
    if failure is not None:
        return ModelListResult(ok=False, models=None, failure=failure)
    return _models_from_response(response)
