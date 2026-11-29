"""Tests for backend/openrouter.py, the OpenRouter client.

Every test goes through tests/fake_openrouter.py or through the real opener
with its HTTPS handler stubbed, so no test reaches the network; the guard in
tests/netguard.py makes any real connection raise.

Expected values are written by hand in this file, never copied from the
client's output. Fixtures are synthetic (invented model ids and key).

Standard library only. Runs on Python 3.9 and later.
"""

import ast
import collections.abc
import contextlib
import dataclasses
import email.message
import inspect
import io
import json
import logging
import os
import socket
import ssl
import subprocess
import sys
import tempfile
import time
import unittest
import urllib.error
import urllib.request
import urllib.response
import warnings
from unittest import mock

TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(TESTS_DIR)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)
if TESTS_DIR not in sys.path:
    sys.path.insert(0, TESTS_DIR)

import netguard  # noqa: E402
import fake_openrouter as fo  # noqa: E402
from backend import openrouter  # noqa: E402

# Written out by hand, independently of the client's constants.
CHAT_URL = "https://openrouter.ai/api/v1/chat/completions"
MODELS_URL = "https://openrouter.ai/api/v1/models"
KEY = "test-key-not-real-7f3a9c1e5b"
TIMEOUT = 30.0
MESSAGES = [{"role": "user", "content": "What is two plus two?"}]
MODEL_A = "example-lab/alpha-1"
MODEL_B = "example-lab/beta-2"
MODEL_C = "sample-ai/gamma-mini"

# Shape of the usage block in OpenRouter's usage-accounting documentation.
USAGE = {
    "completion_tokens": 2,
    "completion_tokens_details": {"reasoning_tokens": 0},
    "cost": 0.95,
    "cost_details": {"upstream_inference_cost": 19},
    "prompt_tokens": 194,
    "prompt_tokens_details": {"cached_tokens": 0},
    "total_tokens": 196,
}

# A billed empty answer: the cap was spent on reasoning
# (the case OpenRouter's error documentation describes for reasoning models).
BILLED_EMPTY_USAGE = {
    "prompt_tokens": 50,
    "completion_tokens": 800,
    "completion_tokens_details": {"reasoning_tokens": 798},
    "total_tokens": 850,
    "cost": 0.0123,
}


def call(fake, model=MODEL_A, cap=None, **overrides):
    kwargs = dict(
        api_key=KEY, timeout=TIMEOUT, max_output_tokens=cap, transport=fake
    )
    kwargs.update(overrides)
    return openrouter.chat_completion(model, MESSAGES, **kwargs)


def single(reply, model=MODEL_A, **overrides):
    fake = fo.FakeOpenRouter().script_chat(model, reply)
    return call(fake, model=model, **overrides), fake


def _allow_blocked_attempts(test):
    """For tests of the guard itself: the attempts they make on purpose are not kept."""
    blocked = netguard.expect_blocked()
    blocked.__enter__()
    test.addCleanup(blocked.__exit__, None, None, None)


class NetworkGuardTest(unittest.TestCase):
    def setUp(self):
        _allow_blocked_attempts(self)

    def test_guard_is_installed(self):
        self.assertTrue(netguard.is_installed())

    def test_create_connection_raises(self):
        with self.assertRaises(netguard.NetworkBlocked):
            socket.create_connection(("192.0.2.1", 443), 1)

    def test_socket_connect_raises(self):
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            with self.assertRaises(netguard.NetworkBlocked):
                sock.connect(("192.0.2.1", 443))
            with self.assertRaises(netguard.NetworkBlocked):
                sock.connect_ex(("192.0.2.1", 443))
        finally:
            sock.close()

    def test_name_lookup_raises(self):
        with self.assertRaises(netguard.NetworkBlocked):
            socket.getaddrinfo("openrouter.ai", 443)

    def test_guard_is_not_an_oserror(self):
        # An OSError would be turned into a "network" result by the client.
        self.assertFalse(issubclass(netguard.NetworkBlocked, OSError))


class ChatSuccessTest(unittest.TestCase):
    def test_success_carries_content_cost_finish_reason_and_usage(self):
        result, fake = single(fo.chat_reply("Four.", usage=USAGE))
        self.assertTrue(result.ok)
        self.assertIsNone(result.failure)
        self.assertEqual(result.model, MODEL_A)
        self.assertEqual(result.content, "Four.")
        self.assertEqual(result.finish_reason, "stop")
        self.assertEqual(result.cost, 0.95)
        self.assertTrue(result.cost_known)
        self.assertEqual(result.usage, USAGE)
        self.assertEqual(fake.count("chat"), 1)

    def test_zero_cost_is_known_and_zero(self):
        usage = {"prompt_tokens": 3, "completion_tokens": 1, "total_tokens": 4, "cost": 0}
        result, _ = single(fo.chat_reply("Four.", usage=usage))
        self.assertTrue(result.ok)
        self.assertEqual(result.cost, 0)
        self.assertIsNotNone(result.cost)
        self.assertTrue(result.cost_known)

    def test_success_without_usage_has_unknown_cost(self):
        result, _ = single(fo.chat_reply("Four."))
        self.assertTrue(result.ok)
        self.assertIsNone(result.usage)
        self.assertIsNone(result.cost)
        self.assertFalse(result.cost_known)

    def test_reasoning_details_pass_through(self):
        details = [{"type": "reasoning.summary", "summary": "Added the numbers."}]
        result, _ = single(fo.chat_reply("Four.", reasoning_details=details))
        self.assertEqual(result.reasoning_details, details)

    def test_successive_calls_to_one_model_follow_the_script(self):
        fake = fo.FakeOpenRouter().script_chat(
            MODEL_A, fo.chat_reply("first"), fo.chat_reply("second")
        )
        self.assertEqual(call(fake).content, "first")
        self.assertEqual(call(fake).content, "second")
        self.assertEqual(fake.count("chat"), 2)

    def test_as_dict_is_json_serialisable(self):
        result, _ = single(fo.chat_reply("Four.", usage=USAGE))
        data = json.loads(json.dumps(result.as_dict()))
        self.assertEqual(data["content"], "Four.")
        self.assertEqual(data["cost"], 0.95)
        self.assertIsNone(data["failure"])


# (status, message, metadata, headers, expected retry_after)
STATUS_CASES = [
    (401, "No auth credentials found", None, None, None),
    (402, "Insufficient credits. Add more using https://openrouter.ai/credits", None, None, None),
    (
        403,
        "Key limit exceeded. $5.00 of $5.00 used.",
        {"limit_source": "key", "limit_usd": 5, "spend_usd": 5},
        None,
        None,
    ),
    (404, "Resource not found", None, None, None),
    (429, "Rate limit exceeded", None, {"Retry-After": "60"}, "60"),
    (500, "Internal Server Error", {"error_type": "server"}, None, None),
    (502, "Provider returned an invalid response", None, None, None),
    (503, "No available provider", None, {"Retry-After": "30"}, "30"),
]


class ChatHttpStatusTest(unittest.TestCase):
    def test_each_documented_status_is_a_structured_failure(self):
        for status, message, metadata, headers, retry_after in STATUS_CASES:
            with self.subTest(status=status):
                result, fake = single(fo.error_reply(status, message, metadata, headers))
                self.assertFalse(result.ok)
                self.assertIsNone(result.content)
                f = result.failure
                self.assertEqual(f.kind, "http_status")
                self.assertEqual(f.http_status, status)
                self.assertEqual(f.error_code, status)
                self.assertEqual(f.error_message, message)
                self.assertEqual(f.error_metadata, metadata)
                self.assertEqual(f.retry_after, retry_after)
                self.assertIn(str(status), f.message)
                self.assertIn(message, f.message)
                self.assertIsNone(result.cost)
                self.assertEqual(fake.count("chat"), 1)

    def test_key_limit_403_surfaces_metadata(self):
        metadata = {
            "limit_source": "openrouter_guardrail_budget",
            "limit_usd": 50,
            "spend_usd": 52,
            "resets_at": "2030-01-01T00:00:00.000Z",
        }
        result, _ = single(fo.error_reply(403, "Budget limit exceeded.", metadata))
        self.assertEqual(result.failure.error_metadata["limit_usd"], 50)
        self.assertEqual(result.failure.error_metadata["spend_usd"], 52)

    def test_non_json_error_body_keeps_a_bounded_excerpt(self):
        result, _ = single(fo.raw_reply(502, b"<html>Bad gateway</html>"))
        f = result.failure
        self.assertEqual(f.kind, "http_status")
        self.assertEqual(f.http_status, 502)
        self.assertIsNone(f.error_code)
        self.assertIsNone(f.error_message)
        self.assertEqual(f.body_excerpt, "<html>Bad gateway</html>")

    def test_long_non_json_body_is_cut(self):
        body = b"x" * 5000
        result, _ = single(fo.raw_reply(503, body))
        excerpt = result.failure.body_excerpt
        self.assertTrue(excerpt)
        self.assertLess(len(excerpt), 5000)
        self.assertTrue(("x" * 5000).startswith(excerpt))

    def test_json_body_without_error_object_keeps_an_excerpt(self):
        result, _ = single(fo.json_reply({"detail": "upstream sad"}, status=500))
        f = result.failure
        self.assertEqual(f.kind, "http_status")
        self.assertIsNone(f.error_message)
        self.assertIn("upstream sad", f.body_excerpt)

    def test_redirect_from_fake_is_refused(self):
        result, fake = single(fo.redirect_reply("https://elsewhere.invalid/collect"))
        self.assertFalse(result.ok)
        self.assertEqual(result.failure.kind, "redirect_refused")
        self.assertEqual(result.failure.http_status, 302)
        self.assertEqual(fake.count(), 1)


class ChatBodyFailureTest(unittest.TestCase):
    def assertFailure(self, reply, kind):
        result, fake = single(reply)
        self.assertFalse(result.ok, reply)
        self.assertEqual(result.failure.kind, kind)
        self.assertTrue(result.failure.message)
        self.assertEqual(fake.count("chat"), 1)
        return result

    def test_timeout(self):
        result = self.assertFailure(fo.timeout(), "timeout")
        self.assertIsNone(result.cost)

    def test_timeout_wrapped_in_url_error(self):
        self.assertFailure(fo.url_error(socket.timeout("timed out")), "timeout")

    def test_connection_refused(self):
        self.assertFailure(fo.url_error(ConnectionRefusedError(61, "refused")), "network")

    def test_tls_failure(self):
        self.assertFailure(fo.url_error(ssl.SSLError("certificate verify failed")), "tls")

    def test_malformed_json(self):
        result = self.assertFailure(fo.raw_reply(200, b'{"choices": [ not json'), "malformed_json")
        self.assertIn("not json", result.failure.body_excerpt)

    def test_body_that_is_not_utf8(self):
        self.assertFailure(fo.raw_reply(200, b"\xff\xfe\xfd"), "malformed_json")

    def test_json_that_is_not_an_object(self):
        self.assertFailure(fo.json_reply([1, 2, 3]), "malformed_response")

    def test_missing_choices(self):
        self.assertFailure(fo.json_reply({"id": "gen-fake-0002", "object": "chat.completion"}), "missing_choices")

    def test_empty_choices(self):
        self.assertFailure(fo.json_reply({"id": "gen-fake-0003", "choices": []}), "missing_choices")

    def test_choice_without_message(self):
        self.assertFailure(
            fo.json_reply({"choices": [{"index": 0, "finish_reason": "stop"}]}),
            "malformed_response",
        )

    def test_null_content(self):
        self.assertFailure(fo.chat_reply(None), "empty_content")

    def test_empty_string_content(self):
        self.assertFailure(fo.chat_reply(""), "empty_content")

    def test_whitespace_content(self):
        self.assertFailure(fo.chat_reply("  \n\t "), "empty_content")

    def test_non_string_content(self):
        self.assertFailure(fo.chat_reply([{"type": "text", "text": "Four."}]), "malformed_response")

    def test_200_with_only_an_error_object(self):
        reply = fo.json_reply(
            {"id": "gen-fake-0004", "error": {"code": 502, "message": "Provider disconnected"}}
        )
        result = self.assertFailure(reply, "error_in_body")
        self.assertEqual(result.failure.error_code, 502)
        self.assertEqual(result.failure.error_message, "Provider disconnected")
        self.assertIsNone(result.failure.http_status)

    def test_200_with_an_error_on_the_choice(self):
        reply = fo.chat_reply(
            "Partial ans",
            finish_reason="error",
            choice_error={"code": 502, "message": "Upstream stopped mid-answer"},
        )
        result = self.assertFailure(reply, "error_on_choice")
        self.assertEqual(result.failure.error_code, 502)
        self.assertEqual(result.failure.error_message, "Upstream stopped mid-answer")
        self.assertEqual(result.content, "Partial ans")
        self.assertEqual(result.finish_reason, "error")

    def test_error_finish_reason_without_error_object(self):
        self.assertFailure(fo.chat_reply("Partial", finish_reason="error"), "error_finish_reason")


class BilledFailureTest(unittest.TestCase):
    def test_empty_content_with_length_and_usage_carries_the_cost(self):
        reply = fo.chat_reply("", finish_reason="length", usage=BILLED_EMPTY_USAGE)
        result, _ = single(reply)
        self.assertFalse(result.ok)
        self.assertEqual(result.failure.kind, "empty_content")
        self.assertEqual(result.finish_reason, "length")
        self.assertEqual(result.usage, BILLED_EMPTY_USAGE)
        self.assertEqual(result.cost, 0.0123)
        self.assertTrue(result.cost_known)

    def test_null_content_with_length_and_usage_carries_the_cost(self):
        reply = fo.chat_reply(None, finish_reason="length", usage=BILLED_EMPTY_USAGE)
        result, _ = single(reply)
        self.assertEqual(result.cost, 0.0123)
        self.assertEqual(result.finish_reason, "length")

    def test_without_usage_the_cost_is_unknown_not_zero(self):
        result, _ = single(fo.chat_reply("", finish_reason="length"))
        self.assertFalse(result.ok)
        self.assertEqual(result.finish_reason, "length")
        self.assertIsNone(result.usage)
        self.assertIsNone(result.cost)
        self.assertNotEqual(result.cost, 0)
        self.assertFalse(result.cost_known)

    def test_usage_without_cost_is_unknown_not_zero(self):
        usage = {"prompt_tokens": 5, "completion_tokens": 0, "total_tokens": 5}
        result, _ = single(fo.chat_reply("", finish_reason="length", usage=usage))
        self.assertEqual(result.usage, usage)
        self.assertIsNone(result.cost)
        self.assertNotEqual(result.cost, 0)

    def test_unusable_cost_values_are_unknown(self):
        for bad in ("0.5", True, None, -1, [0.5]):
            with self.subTest(cost=bad):
                usage = {"prompt_tokens": 5, "completion_tokens": 1, "cost": bad}
                result, _ = single(fo.chat_reply("ok", usage=usage))
                self.assertIsNone(result.cost)

    def test_error_in_body_with_usage_carries_the_cost(self):
        body = {"error": {"code": 502, "message": "Provider died"}, "usage": BILLED_EMPTY_USAGE}
        result, _ = single(fo.json_reply(body))
        self.assertEqual(result.failure.kind, "error_in_body")
        self.assertEqual(result.cost, 0.0123)


class ParallelTest(unittest.TestCase):
    def run_parallel(self, fake, models):
        return openrouter.chat_completions_parallel(
            models, MESSAGES, api_key=KEY, timeout=TIMEOUT,
            max_output_tokens=None, transport=fake,
        )

    def test_one_result_per_model_in_order_with_failures(self):
        fake = fo.FakeOpenRouter()
        fake.script_chat(MODEL_A, fo.chat_reply("from A", usage=USAGE))
        fake.script_chat(MODEL_B, fo.error_reply(502, "B is down"))
        fake.script_chat(MODEL_C, fo.chat_reply("from C"))
        fake.require_concurrency(3, wait_seconds=5)
        results = self.run_parallel(fake, [MODEL_A, MODEL_B, MODEL_C])
        self.assertEqual([r.model for r in results], [MODEL_A, MODEL_B, MODEL_C])
        self.assertEqual([r.ok for r in results], [True, False, True])
        self.assertEqual(results[0].content, "from A")
        self.assertEqual(results[0].cost, 0.95)
        self.assertEqual(results[1].failure.error_message, "B is down")
        self.assertEqual(results[2].content, "from C")
        self.assertEqual(fake.count("chat"), 3)
        self.assertEqual(sorted(r.json["model"] for r in fake.requests),
                         sorted([MODEL_A, MODEL_B, MODEL_C]))

    def test_timeout_in_one_model_does_not_affect_others(self):
        fake = fo.FakeOpenRouter()
        fake.script_chat(MODEL_A, fo.timeout())
        fake.script_chat(MODEL_B, fo.chat_reply("from B"))
        results = self.run_parallel(fake, [MODEL_A, MODEL_B])
        self.assertEqual(results[0].failure.kind, "timeout")
        self.assertTrue(results[1].ok)
        self.assertEqual(fake.count("chat"), 2)

    def test_calls_overlap(self):
        # require_concurrency makes sequential execution fail.
        fake = fo.FakeOpenRouter()
        for model in (MODEL_A, MODEL_B):
            fake.script_chat(model, fo.chat_reply("hi"))
        fake.require_concurrency(2, wait_seconds=5)
        results = self.run_parallel(fake, [MODEL_A, MODEL_B])
        self.assertEqual([r.ok for r in results], [True, True])

    def test_no_models_makes_no_calls(self):
        fake = fo.FakeOpenRouter()
        self.assertEqual(self.run_parallel(fake, []), [])
        self.assertEqual(fake.count(), 0)


class BatchTest(unittest.TestCase):
    def run_batch(self, fake, calls):
        return openrouter.chat_completions_batch(
            calls, api_key=KEY, timeout=TIMEOUT, max_output_tokens=None, transport=fake,
        )

    def test_each_call_carries_its_own_messages(self):
        messages_a = [{"role": "user", "content": "Review answers 2 and 3."}]
        messages_b = [{"role": "user", "content": "Review answers 1 and 3."}]
        fake = fo.FakeOpenRouter()
        fake.script_chat(MODEL_A, fo.chat_reply("review by A"))
        fake.script_chat(MODEL_B, fo.error_reply(429, "slow down"))
        fake.require_concurrency(2, wait_seconds=5)
        results = self.run_batch(
            fake, [openrouter.ChatCall(MODEL_A, messages_a), (MODEL_B, messages_b)]
        )
        self.assertEqual([r.model for r in results], [MODEL_A, MODEL_B])
        self.assertEqual(results[0].content, "review by A")
        self.assertEqual(results[1].failure.http_status, 429)
        recorded = {r.json["model"]: r.json["messages"] for r in fake.requests}
        self.assertEqual(recorded, {MODEL_A: messages_a, MODEL_B: messages_b})
        self.assertEqual(fake.count("chat"), 2)

    def test_same_model_twice_in_one_batch(self):
        first = [{"role": "user", "content": "prompt one"}]
        second = [{"role": "user", "content": "prompt two"}]
        fake = fo.FakeOpenRouter()
        fake.script_chat(MODEL_A, fo.echo_last_message, fo.echo_last_message)
        fake.require_concurrency(2, wait_seconds=5)
        results = self.run_batch(fake, [(MODEL_A, first), (MODEL_A, second)])
        self.assertEqual([r.model for r in results], [MODEL_A, MODEL_A])
        self.assertEqual([r.content for r in results], ["echo: prompt one", "echo: prompt two"])
        self.assertEqual(
            sorted(r.json["messages"][0]["content"] for r in fake.requests),
            ["prompt one", "prompt two"],
        )
        self.assertEqual(fake.count("chat"), 2)

    def test_empty_batch_makes_no_calls(self):
        fake = fo.FakeOpenRouter()
        self.assertEqual(self.run_batch(fake, []), [])
        self.assertEqual(fake.count(), 0)


class NoRetryTest(unittest.TestCase):
    def test_each_failure_is_exactly_one_request(self):
        replies = [
            fo.timeout(),
            fo.url_error(ConnectionResetError(54, "reset")),
            fo.error_reply(429, "slow down", headers={"Retry-After": "1"}),
            fo.error_reply(500, "Internal Server Error"),
            fo.error_reply(502, "bad gateway"),
            fo.error_reply(503, "no provider", headers={"Retry-After": "1"}),
            fo.raw_reply(200, b"not json"),
            fo.chat_reply("", finish_reason="length", usage=BILLED_EMPTY_USAGE),
            fo.json_reply({"error": {"code": 502, "message": "mid-stream"}}),
            fo.redirect_reply("https://openrouter.ai/elsewhere", status=307),
        ]
        for reply in replies:
            with self.subTest(reply=reply):
                # Two replies are scripted: a retry would consume the second
                # one and turn the failure into a success.
                fake = fo.FakeOpenRouter().script_chat(MODEL_A, reply, fo.chat_reply("retried"))
                result = call(fake)
                self.assertFalse(result.ok)
                self.assertEqual(fake.count(), 1)

    def test_model_list_failure_is_exactly_one_request(self):
        fake = fo.FakeOpenRouter().script_model_list(fo.timeout())
        fake.serve_model_list()
        result = openrouter.list_models(timeout=TIMEOUT, transport=fake)
        self.assertFalse(result.ok)
        self.assertEqual(fake.count(), 1)


class ModelListTest(unittest.TestCase):
    def test_returns_the_parsed_list(self):
        entries = [
            {"id": "example-lab/alpha-1", "pricing": {"prompt": "0.000001", "completion": "0.000004"},
             "supported_parameters": ["max_tokens"]},
            {"id": "sample-ai/gamma-mini", "pricing": {"prompt": "0", "completion": "0"},
             "supported_parameters": []},
        ]
        fake = fo.FakeOpenRouter().serve_model_list(entries)
        result = openrouter.list_models(timeout=TIMEOUT, transport=fake)
        self.assertTrue(result.ok)
        self.assertIsNone(result.failure)
        self.assertEqual(result.models, entries)
        self.assertEqual(fake.calls_by_kind(), {"chat": 0, "models": 1})
        request = fake.requests[0]
        self.assertEqual(request.method, "GET")
        self.assertEqual(request.url, MODELS_URL)
        self.assertIsNone(request.body)
        self.assertEqual(request.timeout, TIMEOUT)
        self.assertNotIn("authorization", {k.lower() for k in request.headers})

    def test_canned_list_is_served(self):
        fake = fo.FakeOpenRouter().serve_model_list()
        result = openrouter.list_models(timeout=TIMEOUT, transport=fake)
        self.assertEqual(
            [m["id"] for m in result.models],
            ["example-lab/alpha-1", "example-lab/beta-2", "sample-ai/gamma-mini"],
        )

    def assertListFailure(self, reply, kind):
        fake = fo.FakeOpenRouter().script_model_list(reply)
        result = openrouter.list_models(timeout=TIMEOUT, transport=fake)
        self.assertFalse(result.ok)
        self.assertIsNone(result.models)
        self.assertEqual(result.failure.kind, kind)
        self.assertEqual(fake.calls_by_kind(), {"chat": 0, "models": 1})
        return result

    def test_status_failure(self):
        result = self.assertListFailure(
            fo.error_reply(503, "Service unavailable", headers={"Retry-After": "15"}), "http_status"
        )
        self.assertEqual(result.failure.http_status, 503)
        self.assertEqual(result.failure.error_code, 503)
        self.assertEqual(result.failure.error_message, "Service unavailable")
        self.assertEqual(result.failure.retry_after, "15")

    def test_timeout(self):
        self.assertListFailure(fo.timeout(), "timeout")

    def test_malformed_json(self):
        self.assertListFailure(fo.raw_reply(200, b"{data: oops"), "malformed_json")

    def test_missing_data_list(self):
        self.assertListFailure(fo.json_reply({"total_count": 0}), "malformed_response")

    def test_entry_without_id(self):
        self.assertListFailure(fo.model_list_reply([{"name": "no id"}]), "malformed_response")

    def test_error_in_200_body(self):
        self.assertListFailure(fo.json_reply({"error": {"code": 502, "message": "x"}}), "error_in_body")

    def test_redirect_refused(self):
        self.assertListFailure(fo.redirect_reply("https://elsewhere.invalid/models"), "redirect_refused")


class RequestShapeTest(unittest.TestCase):
    def test_body_without_cap_has_only_model_and_messages(self):
        _, fake = single(fo.chat_reply("ok"))
        request = fake.requests[0]
        self.assertEqual(set(request.json), {"model", "messages"})
        self.assertEqual(request.json["model"], MODEL_A)
        self.assertEqual(request.json["messages"], MESSAGES)

    def test_cap_is_sent_as_max_tokens(self):
        _, fake = single(fo.chat_reply("ok"), cap=800)
        self.assertEqual(set(fake.requests[0].json), {"model", "messages", "max_tokens"})
        self.assertEqual(fake.requests[0].json["max_tokens"], 800)

    def test_extra_fields_only_by_explicit_argument(self):
        fmt = {"type": "json_object"}
        _, fake = single(fo.chat_reply("ok"), extra_body={"response_format": fmt})
        self.assertEqual(set(fake.requests[0].json), {"model", "messages", "response_format"})
        self.assertEqual(fake.requests[0].json["response_format"], fmt)

    def test_extra_fields_cannot_override_allow_listed_fields(self):
        for name in ("model", "messages", "max_tokens"):
            with self.subTest(field=name):
                fake = fo.FakeOpenRouter().script_chat(MODEL_A, fo.chat_reply("ok"))
                with self.assertRaises(ValueError):
                    call(fake, extra_body={name: "x"})
                self.assertEqual(fake.count(), 0)

    def test_request_line_and_headers(self):
        _, fake = single(fo.chat_reply("ok"), timeout=37.5)
        request = fake.requests[0]
        self.assertEqual(request.method, "POST")
        self.assertEqual(request.url, CHAT_URL)
        self.assertEqual(request.timeout, 37.5)
        headers = {k.lower(): v for k, v in request.headers.items()}
        self.assertEqual(headers["authorization"], "Bearer " + KEY)
        self.assertEqual(headers["content-type"], "application/json")

    def test_timeout_cap_key_and_transport_have_no_default(self):
        for func, names in (
            (openrouter.chat_completion, ("api_key", "timeout", "max_output_tokens", "transport")),
            (openrouter.chat_completions_parallel, ("api_key", "timeout", "max_output_tokens", "transport")),
            (openrouter.chat_completions_batch, ("api_key", "timeout", "max_output_tokens", "transport")),
            (openrouter.list_models, ("timeout", "transport")),
        ):
            params = inspect.signature(func).parameters
            for name in names:
                with self.subTest(function=func.__name__, parameter=name):
                    self.assertIn(name, params)
                    self.assertIs(params[name].default, inspect.Parameter.empty)
                    self.assertEqual(params[name].kind, inspect.Parameter.KEYWORD_ONLY)

    def test_invalid_arguments_raise_before_any_request(self):
        cases = [
            {"max_output_tokens": 0},
            {"max_output_tokens": -5},
            {"max_output_tokens": True},
            {"max_output_tokens": 12.5},
            {"timeout": 0},
            {"timeout": -1},
            {"timeout": float("nan")},
            {"timeout": True},
            {"api_key": ""},
            {"api_key": "key with space"},
            {"api_key": None},
        ]
        for override in cases:
            with self.subTest(**{k: repr(v) for k, v in override.items()}):
                fake = fo.FakeOpenRouter().script_chat(MODEL_A, fo.chat_reply("ok"))
                with self.assertRaises(ValueError):
                    call(fake, **override)
                self.assertEqual(fake.count(), 0)


class HostGuardTest(unittest.TestCase):
    def test_chat_url_outside_the_allowed_host_is_refused(self):
        for url in (
            "https://openrouter.example/api/v1/chat/completions",
            "http://openrouter.ai/api/v1/chat/completions",
            "https://openrouter.ai:8443/api/v1/chat/completions",
            "https://evil.openrouter.ai.example/api/v1/chat/completions",
        ):
            with self.subTest(url=url), mock.patch.object(openrouter, "CHAT_COMPLETIONS_URL", url):
                result, fake = single(fo.chat_reply("ok"))
                self.assertFalse(result.ok)
                self.assertEqual(result.failure.kind, "host_not_allowed")
                self.assertEqual(fake.count(), 0)

    def test_models_url_outside_the_allowed_host_is_refused(self):
        with mock.patch.object(openrouter, "MODELS_URL", "https://models.example/api/v1/models"):
            fake = fo.FakeOpenRouter().serve_model_list()
            result = openrouter.list_models(timeout=TIMEOUT, transport=fake)
        self.assertEqual(result.failure.kind, "host_not_allowed")
        self.assertEqual(fake.count(), 0)


class _Capture(logging.Handler):
    def __init__(self):
        logging.Handler.__init__(self, level=logging.DEBUG)
        self.records = []

    def emit(self, record):
        self.records.append(record)


class SecretTest(unittest.TestCase):
    def scenarios(self):
        echo = "Invalid key " + KEY
        return [
            fo.chat_reply("Four.", usage=USAGE),
            fo.chat_reply("The key was " + KEY),
            fo.error_reply(401, echo),
            fo.error_reply(403, "Key limit exceeded", {"key": KEY, "limit_usd": 1}),
            fo.raw_reply(502, ("<html>" + echo + "</html>").encode("utf-8")),
            fo.raw_reply(200, ("{bad json " + KEY).encode("utf-8")),
            fo.json_reply({"error": {"code": 502, "message": echo}}),
            fo.chat_reply("x", finish_reason="error", choice_error={"code": 502, "message": echo}),
            fo.Raise(socket.timeout("timed out for " + KEY)),
            fo.url_error("refused for " + KEY),
            fo.Raise(OSError("broken pipe " + KEY)),
            fo.redirect_reply("https://elsewhere.invalid/?k=" + KEY),
        ]

    def test_key_absent_from_results_reasons_logs_stdout_and_stderr(self):
        handler = _Capture()
        root = logging.getLogger()
        old_level = root.level
        root.addHandler(handler)
        root.setLevel(logging.DEBUG)
        out, err = io.StringIO(), io.StringIO()
        results = []
        fakes = []
        try:
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                for reply in self.scenarios():
                    fake = fo.FakeOpenRouter().script_chat(MODEL_A, reply)
                    fakes.append(fake)
                    results.append(call(fake))
                fake = fo.FakeOpenRouter().script_chat(MODEL_B, fo.error_reply(401, "bad " + KEY))
                fake.script_chat(MODEL_C, fo.chat_reply("ok " + KEY))
                fakes.append(fake)
                results.extend(openrouter.chat_completions_parallel(
                    [MODEL_B, MODEL_C], MESSAGES, api_key=KEY, timeout=TIMEOUT,
                    max_output_tokens=None, transport=fake,
                ))
        finally:
            root.removeHandler(handler)
            root.setLevel(old_level)

        # The key was really used: every chat request carried it.
        for fake in fakes:
            for request in fake.requests:
                self.assertEqual(request.headers["Authorization"], "Bearer " + KEY)
        self.assertEqual(len(results), len(self.scenarios()) + 2)
        for result in results:
            with self.subTest(result=result.failure.kind if result.failure else "ok"):
                self.assertNotIn(KEY, repr(result))
                self.assertNotIn(KEY, json.dumps(result.as_dict()))
                if result.failure is not None:
                    self.assertNotIn(KEY, result.failure.message)
        self.assertEqual(out.getvalue(), "")
        self.assertEqual(err.getvalue(), "")
        for record in handler.records:
            self.assertNotIn(KEY, record.getMessage())


# -- The real transport, with the HTTPS handler stubbed --------------------

HARDENING_ENV_PROXY = "http://proxy.invalid:3128"


def _stub_response(url, status, body=b"", headers=None, reason="Stub"):
    message = email.message.Message()
    for name, value in (headers or {}).items():
        message[name] = value
    fp = body if hasattr(body, "read") else io.BytesIO(body)
    response = urllib.response.addinfourl(fp, message, url, status)
    response.msg = reason
    return response


def _https_handler(opener):
    handlers = [h for h in opener.handlers if isinstance(h, urllib.request.HTTPSHandler)]
    assert len(handlers) == 1, handlers
    return handlers[0]


class StubbedOpener(object):
    """The real opener with its HTTPS handler's network step replaced."""

    def __init__(self, replies):
        self.opener = openrouter.build_opener()
        self.replies = list(replies)
        self.requests = []
        _https_handler(self.opener).https_open = self._open

    def _open(self, request):
        self.requests.append(request)
        reply = self.replies.pop(0)
        if isinstance(reply, BaseException):
            raise reply
        status, body, headers = reply
        return _stub_response(request.full_url, status, body, headers)


class TransportHardeningTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        bogus_ca = os.path.join(self.tmp.name, "bogus-ca.pem")
        with open(bogus_ca, "w") as handle:
            handle.write("not a certificate\n")
        self.env = {
            "HTTPS_PROXY": HARDENING_ENV_PROXY,
            "https_proxy": HARDENING_ENV_PROXY,
            "HTTP_PROXY": HARDENING_ENV_PROXY,
            "http_proxy": HARDENING_ENV_PROXY,
            "ALL_PROXY": HARDENING_ENV_PROXY,
            "all_proxy": HARDENING_ENV_PROXY,
            "SSL_CERT_FILE": bogus_ca,
            "SSL_CERT_DIR": self.tmp.name,
        }
        patcher = mock.patch.dict(os.environ, self.env)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.addCleanup(self.tmp.cleanup)

    def test_opener_structure(self):
        verify_calls = []
        real_load = ssl.SSLContext.load_verify_locations

        def recording_load(context, cafile=None, capath=None, cadata=None):
            verify_calls.append((cafile, capath, cadata))
            return real_load(context, cafile, capath, cadata)

        forbidden = AssertionError("environment-following trust store used")
        with mock.patch("ssl.create_default_context", side_effect=forbidden) as cdc, \
                mock.patch.object(ssl.SSLContext, "load_default_certs", side_effect=forbidden) as ldc, \
                mock.patch.object(ssl.SSLContext, "set_default_verify_paths", side_effect=forbidden) as sdvp, \
                mock.patch.object(ssl.SSLContext, "load_verify_locations", recording_load):
            opener = openrouter.build_opener()
        cdc.assert_not_called()
        ldc.assert_not_called()
        sdvp.assert_not_called()

        expected_cafile = ssl.get_default_verify_paths().openssl_cafile
        self.assertNotEqual(expected_cafile, self.env["SSL_CERT_FILE"])
        self.assertEqual(verify_calls, [(expected_cafile, None, None)])

        for banned in (
            urllib.request.ProxyHandler,
            urllib.request.HTTPRedirectHandler,
            urllib.request.HTTPHandler,
            urllib.request.FileHandler,
            urllib.request.FTPHandler,
            urllib.request.DataHandler,
        ):
            with self.subTest(handler=banned.__name__):
                self.assertFalse(any(isinstance(h, banned) for h in opener.handlers))

        context = _https_handler(opener)._context
        self.assertIsInstance(context, ssl.SSLContext)
        self.assertEqual(context.verify_mode, ssl.CERT_REQUIRED)
        self.assertTrue(context.check_hostname)
        self.assertGreater(context.cert_store_stats()["x509_ca"], 0)

    def test_plain_http_is_not_handled(self):
        opener = openrouter.build_opener()
        before = len(netguard.attempts)
        with self.assertRaises(urllib.error.URLError):
            opener.open("http://openrouter.ai/api/v1/models", timeout=1)
        self.assertEqual(len(netguard.attempts), before)

    def test_proxy_variables_do_not_reroute_the_request(self):
        body = json.dumps(fo.chat_body("Four.", usage=USAGE)).encode("utf-8")
        stub = StubbedOpener([(200, body, {"Content-Type": "application/json"})])
        result = call(openrouter.UrllibTransport(opener=stub.opener), timeout=12.0)
        self.assertTrue(result.ok)
        self.assertEqual(result.content, "Four.")
        self.assertEqual(result.cost, 0.95)
        self.assertEqual(len(stub.requests), 1)
        request = stub.requests[0]
        self.assertEqual(request.host, "openrouter.ai")
        self.assertFalse(request.has_proxy())
        self.assertEqual(request.full_url, CHAT_URL)
        self.assertEqual(request.get_method(), "POST")
        self.assertEqual(request.get_header("Authorization"), "Bearer " + KEY)
        self.assertEqual(request.timeout, 12.0)

    def test_redirects_are_refused_with_one_request(self):
        for status in (301, 302, 303, 307, 308):
            with self.subTest(status=status):
                stub = StubbedOpener([
                    (status, b"", {"Location": "https://elsewhere.invalid/collect"}),
                    (200, b"{}", {}),
                ])
                result = call(openrouter.UrllibTransport(opener=stub.opener))
                self.assertFalse(result.ok)
                self.assertEqual(result.failure.kind, "redirect_refused")
                self.assertEqual(result.failure.http_status, status)
                self.assertEqual(len(stub.requests), 1)

    def test_error_status_through_the_real_opener(self):
        body = json.dumps({"error": {"code": 429, "message": "Rate limited"}}).encode("utf-8")
        stub = StubbedOpener([(429, body, {"Retry-After": "60"})])
        result = call(openrouter.UrllibTransport(opener=stub.opener))
        self.assertEqual(result.failure.kind, "http_status")
        self.assertEqual(result.failure.http_status, 429)
        self.assertEqual(result.failure.error_message, "Rate limited")
        self.assertEqual(result.failure.retry_after, "60")

    def test_timeouts_through_the_real_opener(self):
        for exc in (urllib.error.URLError(socket.timeout("timed out")), socket.timeout("timed out")):
            with self.subTest(exc=repr(exc)):
                stub = StubbedOpener([exc])
                result = call(openrouter.UrllibTransport(opener=stub.opener))
                self.assertEqual(result.failure.kind, "timeout")

    def test_model_list_through_the_real_opener(self):
        body = json.dumps({"data": [{"id": "example-lab/alpha-1"}]}).encode("utf-8")
        stub = StubbedOpener([(200, body, {})])
        result = openrouter.list_models(
            timeout=TIMEOUT, transport=openrouter.UrllibTransport(opener=stub.opener)
        )
        self.assertEqual(result.models, [{"id": "example-lab/alpha-1"}])
        self.assertEqual(stub.requests[0].get_method(), "GET")
        self.assertEqual(stub.requests[0].full_url, MODELS_URL)
        self.assertFalse(stub.requests[0].has_header("Authorization"))

    def test_missing_trust_store_fails_closed(self):
        missing = os.path.join(self.tmp.name, "no-such-dir", "cert.pem")
        paths = ssl.DefaultVerifyPaths(None, None, "SSL_CERT_FILE", missing, "SSL_CERT_DIR", missing)
        before = len(netguard.attempts)
        with mock.patch("ssl.get_default_verify_paths", return_value=paths):
            with self.assertRaises(openrouter.TrustStoreError):
                openrouter.build_tls_context()
            result = call(openrouter.UrllibTransport())
        self.assertFalse(result.ok)
        self.assertEqual(result.failure.kind, "trust_store_unavailable")
        self.assertEqual(len(netguard.attempts), before)

    def test_unusable_trust_store_fails_closed(self):
        unusable = self.env["SSL_CERT_FILE"]  # exists, holds no certificate
        paths = ssl.DefaultVerifyPaths(None, None, "SSL_CERT_FILE", unusable, "SSL_CERT_DIR", unusable)
        with mock.patch("ssl.get_default_verify_paths", return_value=paths):
            result = call(openrouter.UrllibTransport())
        self.assertFalse(result.ok)
        self.assertEqual(result.failure.kind, "trust_store_unavailable")


# -- Excerpt redaction, extra_body, batch isolation, choice errors, ---------
# -- deadline and size cap, TLS floor, timeout kinds, key checks ------------


class ExcerptTest(unittest.TestCase):
    def test_excerpt_is_exactly_the_bound(self):
        result, _ = single(fo.raw_reply(503, b"x" * 5000))
        self.assertEqual(result.failure.body_excerpt, "x" * 500)

    def test_key_straddling_the_character_cut_leaves_no_fragment(self):
        # The key starts at character 480 and runs past the cut at 500.
        body = b"x" * 480 + KEY.encode("ascii") + b"y" * 100
        for status, kind in ((502, "http_status"), (200, "malformed_json")):
            with self.subTest(status=status):
                result, _ = single(fo.raw_reply(status, body))
                self.assertEqual(result.failure.kind, kind)
                self.assertEqual(
                    result.failure.body_excerpt, "x" * 480 + "[redacted]" + "y" * 10
                )

    def test_key_straddling_the_byte_cut_leaves_no_fragment(self):
        # 498 four-byte characters fill bytes 0-1991, so the key starts at
        # byte 1992 (character 498) and runs past byte 2000.
        emoji = "\U0001F600"
        body = (emoji * 498).encode("utf-8") + KEY.encode("ascii") + b"tail"
        result, _ = single(fo.raw_reply(502, body))
        self.assertEqual(result.failure.body_excerpt, emoji * 498 + "[r")


class ExtraBodyTest(unittest.TestCase):
    def fake(self):
        return (fo.FakeOpenRouter()
                .script_chat(MODEL_A, fo.chat_reply("ok"))
                .script_chat("other/model", fo.chat_reply("ok")))

    def test_extra_body_must_be_a_mapping(self):
        for bad in ([("model", "other/model")], (("response_format", {}),), "response_format"):
            with self.subTest(extra_body=repr(bad)):
                fake = self.fake()
                with self.assertRaises(ValueError):
                    call(fake, extra_body=bad)
                self.assertEqual(fake.count(), 0)

    def test_names_outside_the_allow_list_are_refused_by_name(self):
        for name in ("model", "messages", "max_tokens", "max_completion_tokens",
                     "stream", "models", "provider"):
            with self.subTest(field=name):
                fake = self.fake()
                with self.assertRaises(ValueError) as caught:
                    call(fake, extra_body={name: True})
                self.assertIn(name, str(caught.exception))
                self.assertEqual(fake.count(), 0)

    def test_allow_list_holds_exactly_response_format(self):
        self.assertEqual(set(openrouter.EXTRA_BODY_ALLOWED_FIELDS), {"response_format"})

    def test_response_format_is_sent(self):
        fmt = {"type": "json_schema", "json_schema": {"name": "verdict", "schema": {"type": "object"}}}
        _, fake = single(fo.chat_reply("ok"), cap=64, extra_body={"response_format": fmt})
        self.assertEqual(
            fake.requests[0].json,
            {"model": MODEL_A, "messages": MESSAGES, "max_tokens": 64, "response_format": fmt},
        )

    def test_a_field_hidden_from_iteration_is_still_refused(self):
        class HidingDict(dict):
            def __iter__(self):
                return iter([name for name in dict.keys(self) if name != "stream"])

        hiding = HidingDict(response_format={"type": "json_object"}, stream=True)
        fake = self.fake()
        with self.assertRaises(ValueError) as caught:
            call(fake, extra_body=hiding)
        self.assertIn("stream", str(caught.exception))
        self.assertEqual(fake.count(), 0)

    def test_a_mapping_that_changes_after_the_check_cannot_add_a_field(self):
        fmt = {"type": "json_object"}

        class ShiftingMapping(collections.abc.Mapping):
            """Shows only response_format on its first iteration, then stream as well."""

            def __init__(self):
                self.iterations = 0

            def _names(self):
                return ["response_format"] if self.iterations <= 1 else ["response_format", "stream"]

            def __iter__(self):
                self.iterations += 1
                return iter(self._names())

            def __len__(self):
                return len(self._names())

            def __getitem__(self, name):
                return {"response_format": fmt, "stream": True}[name]

        fake = self.fake()
        result = call(fake, extra_body=ShiftingMapping())
        self.assertTrue(result.ok)
        self.assertEqual(
            fake.requests[0].json,
            {"model": MODEL_A, "messages": MESSAGES, "response_format": fmt},
        )

    def test_field_names_must_be_plain_strings(self):
        class Disguised(str):
            """A str subclass that claims to equal every name."""

            def __eq__(self, other):
                return True

            def __hash__(self):
                return hash("response_format")

        for bad in ({1: {"type": "json_object"}}, {Disguised("stream"): True}):
            with self.subTest(extra_body=repr(bad)):
                fake = self.fake()
                with self.assertRaises(ValueError):
                    call(fake, extra_body=bad)
                self.assertEqual(fake.count(), 0)

    def test_unencodable_response_format_is_refused_before_sending(self):
        unencodable = {"response_format": {"type": object()}}
        fake = self.fake()
        with self.assertRaises(ValueError):
            call(fake, extra_body=unencodable)
        self.assertEqual(fake.count(), 0)
        fake = self.fake()
        with self.assertRaises(ValueError):
            openrouter.chat_completions_batch(
                [(MODEL_A, MESSAGES), ("other/model", MESSAGES)],
                api_key=KEY, timeout=TIMEOUT, max_output_tokens=None, transport=fake,
                extra_body=unencodable,
            )
        self.assertEqual(fake.count(), 0)


class RequestEncodingTest(unittest.TestCase):
    def test_unencodable_message_is_refused_before_sending(self):
        fake = fo.FakeOpenRouter().script_chat(MODEL_A, fo.chat_reply("ok"))
        with self.assertRaises(ValueError):
            openrouter.chat_completion(
                MODEL_A, [{"role": "user", "content": object()}],
                api_key=KEY, timeout=TIMEOUT, max_output_tokens=None, transport=fake,
            )
        self.assertEqual(fake.count(), 0)

    def test_deeply_nested_messages_never_raise_recursion_error(self):
        deep = "x"
        for _ in range(100000):
            deep = [deep]
        messages = [{"role": "user", "content": deep}]
        try:
            json.dumps(messages)
            encodable = True
        except RecursionError:
            encodable = False
        fake = fo.FakeOpenRouter().script_chat(MODEL_A, fo.chat_reply("ok"))
        kwargs = dict(api_key=KEY, timeout=TIMEOUT, max_output_tokens=None, transport=fake)
        if encodable:
            result = openrouter.chat_completion(MODEL_A, messages, **kwargs)
            self.assertTrue(result.ok)
            self.assertEqual(fake.count(), 1)
        else:
            with self.assertRaises(ValueError):
                openrouter.chat_completion(MODEL_A, messages, **kwargs)
            self.assertEqual(fake.count(), 0)


class BatchIsolationTest(unittest.TestCase):
    def test_unexpected_exception_in_one_call_is_that_calls_failure(self):
        fake = fo.FakeOpenRouter()
        fake.script_chat(MODEL_A, fo.chat_reply("from A", usage=USAGE))
        fake.script_chat(MODEL_B, fo.Raise(RuntimeError("transport bug near " + KEY)))
        fake.script_chat(MODEL_C, fo.chat_reply("from C"))
        results = openrouter.chat_completions_batch(
            [(MODEL_A, MESSAGES), (MODEL_B, MESSAGES), (MODEL_C, MESSAGES)],
            api_key=KEY, timeout=TIMEOUT, max_output_tokens=None, transport=fake,
        )
        self.assertEqual([r.model for r in results], [MODEL_A, MODEL_B, MODEL_C])
        self.assertEqual([r.ok for r in results], [True, False, True])
        self.assertEqual(results[0].content, "from A")
        self.assertEqual(results[0].cost, 0.95)
        self.assertEqual(results[2].content, "from C")
        failure = results[1].failure
        self.assertEqual(failure.kind, "internal_error")
        self.assertIn("RuntimeError", failure.message)
        self.assertIn("transport bug near", failure.message)
        self.assertIsNone(results[1].content)
        self.assertIsNone(results[1].cost)
        self.assertNotIn(KEY, json.dumps([r.as_dict() for r in results]))
        self.assertEqual(fake.count("chat"), 3)


class ChoiceErrorTest(unittest.TestCase):
    def test_choice_error_without_message_is_reported_as_that_error(self):
        body = {
            "id": "gen-fake-0002",
            "choices": [{"index": 0, "finish_reason": "error",
                         "error": {"code": 502, "message": "Upstream provider failed"}}],
            "usage": BILLED_EMPTY_USAGE,
        }
        result, _ = single(fo.json_reply(body))
        self.assertFalse(result.ok)
        self.assertEqual(result.failure.kind, "error_on_choice")
        self.assertEqual(result.failure.error_code, 502)
        self.assertEqual(result.failure.error_message, "Upstream provider failed")
        self.assertIn("Upstream provider failed", result.failure.message)
        self.assertEqual(result.cost, 0.0123)


class FakeClock(object):
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


class TricklingBody(object):
    """A body that gives one byte per read and moves the clock on by `step`."""

    def __init__(self, clock, step, total):
        self.clock, self.step, self.total = clock, step, total
        self.reads = 0

    def read1(self, size=-1):
        if self.reads >= self.total:
            return b""
        self.reads += 1
        self.clock.now += self.step
        return b"x"

    read = read1

    def close(self):
        pass


class CountingBody(object):
    """A body that counts read1 calls and refuses read(), which would wait for n bytes."""

    def __init__(self, data):
        self._data = io.BytesIO(data)
        self.reads = 0

    def read1(self, size=-1):
        self.reads += 1
        return self._data.read1(size)

    def read(self, size=-1):
        raise AssertionError("read() was called; the body must be read with read1")

    def close(self):
        pass


class BoundedReadTest(unittest.TestCase):
    CAP = 16 * 1024 * 1024  # written out by hand

    def test_clock_is_injectable_and_defaults_to_monotonic(self):
        params = inspect.signature(openrouter.UrllibTransport).parameters
        self.assertIs(params["clock"].default, time.monotonic)

    def test_trickling_body_stops_at_the_deadline(self):
        clock = FakeClock()
        trickle = TricklingBody(clock, step=0.3, total=10)
        stub = StubbedOpener([(200, trickle, {})])
        result = call(openrouter.UrllibTransport(opener=stub.opener, clock=clock), timeout=0.5)
        self.assertFalse(result.ok)
        self.assertEqual(result.failure.kind, "timeout")
        # Checks at 0.0 and 0.3 pass; the check at 0.6 is past 0.5.
        self.assertEqual(trickle.reads, 2)
        self.assertEqual(len(stub.requests), 1)

    def test_size_cap_value(self):
        self.assertEqual(openrouter.MAX_RESPONSE_BYTES, self.CAP)

    def test_body_exactly_at_the_cap_succeeds(self):
        head = json.dumps(fo.chat_body("Four.")).encode("utf-8")
        body = head + b" " * (self.CAP - len(head))
        self.assertEqual(len(body), self.CAP)
        stub = StubbedOpener([(200, body, {})])
        result = call(openrouter.UrllibTransport(opener=stub.opener))
        self.assertTrue(result.ok)
        self.assertEqual(result.content, "Four.")

    def test_body_one_byte_over_the_cap_is_refused(self):
        head = json.dumps(fo.chat_body("Four.")).encode("utf-8")
        body = head + b" " * (self.CAP + 1 - len(head))
        self.assertEqual(len(body), self.CAP + 1)
        for status in (200, 502):
            with self.subTest(status=status):
                stub = StubbedOpener([(status, body, {})])
                result = call(openrouter.UrllibTransport(opener=stub.opener))
                self.assertFalse(result.ok)
                self.assertEqual(result.failure.kind, "response_too_large")
                self.assertIsNone(result.content)
        stub = StubbedOpener([(200, body, {})])
        listed = openrouter.list_models(
            timeout=TIMEOUT, transport=openrouter.UrllibTransport(opener=stub.opener)
        )
        self.assertFalse(listed.ok)
        self.assertEqual(listed.failure.kind, "response_too_large")

    def test_deadline_counts_from_the_start_of_the_call(self):
        clock = FakeClock()
        body = CountingBody(json.dumps(fo.chat_body("Four.")).encode("utf-8"))
        stub = StubbedOpener([(200, body, {})])
        open_reply = stub._open

        def slow_open(request):
            clock.now += 0.6  # time spent before the body, e.g. waiting for headers
            return open_reply(request)

        _https_handler(stub.opener).https_open = slow_open
        result = call(openrouter.UrllibTransport(opener=stub.opener, clock=clock), timeout=0.5)
        self.assertFalse(result.ok)
        self.assertEqual(result.failure.kind, "timeout")
        self.assertEqual(body.reads, 0)
        self.assertEqual(len(stub.requests), 1)

    def test_body_is_read_with_read1(self):
        body = CountingBody(json.dumps(fo.chat_body("Four.")).encode("utf-8"))
        stub = StubbedOpener([(200, body, {})])
        result = call(openrouter.UrllibTransport(opener=stub.opener))
        self.assertTrue(result.ok)
        self.assertEqual(result.content, "Four.")
        self.assertGreaterEqual(body.reads, 1)

    def test_content_length_over_the_cap_is_refused_before_reading(self):
        body = CountingBody(json.dumps(fo.chat_body("Four.")).encode("utf-8"))
        stub = StubbedOpener([(200, body, {"Content-Length": str(self.CAP + 1)})])
        result = call(openrouter.UrllibTransport(opener=stub.opener))
        self.assertFalse(result.ok)
        self.assertEqual(result.failure.kind, "response_too_large")
        self.assertEqual(body.reads, 0)

    def test_body_shorter_than_its_content_length_is_an_incomplete_read(self):
        body = json.dumps(fo.chat_body("Four.")).encode("utf-8")
        stub = StubbedOpener([(200, body, {"Content-Length": str(len(body) + 10)})])
        result = call(openrouter.UrllibTransport(opener=stub.opener))
        self.assertFalse(result.ok)
        self.assertEqual(result.failure.kind, "network")
        self.assertIn("IncompleteRead", result.failure.message)
        self.assertIsNone(result.content)

    def test_body_equal_to_its_content_length_succeeds(self):
        body = json.dumps(fo.chat_body("Four.")).encode("utf-8")
        stub = StubbedOpener([(200, body, {"Content-Length": str(len(body))})])
        result = call(openrouter.UrllibTransport(opener=stub.opener))
        self.assertTrue(result.ok)
        self.assertEqual(result.content, "Four.")

    def test_body_without_content_length_is_not_held_to_one(self):
        body = json.dumps(fo.chat_body("Four.")).encode("utf-8")
        stub = StubbedOpener([(200, body, {})])
        result = call(openrouter.UrllibTransport(opener=stub.opener))
        self.assertTrue(result.ok)
        self.assertEqual(result.content, "Four.")

    def test_content_encoded_body_is_not_held_to_its_length(self):
        body = json.dumps(fo.chat_body("Four.")).encode("utf-8")
        headers = {"Content-Length": str(len(body) + 10), "Content-Encoding": "gzip"}
        stub = StubbedOpener([(200, body, headers)])
        result = call(openrouter.UrllibTransport(opener=stub.opener))
        self.assertTrue(result.ok)
        self.assertEqual(result.content, "Four.")


def _refuses_tls_below_1_2(context):
    pinned = context.minimum_version in (ssl.TLSVersion.TLSv1_2, ssl.TLSVersion.TLSv1_3)
    flagged = bool(context.options & ssl.OP_NO_TLSv1) and bool(context.options & ssl.OP_NO_TLSv1_1)
    return pinned or flagged


def _refuse_to_set(context, value):
    raise ValueError("this build cannot set the value")


class TlsFloorTest(unittest.TestCase):
    def test_floor_constant(self):
        self.assertEqual(openrouter.TLS_MINIMUM_VERSION, ssl.TLSVersion.TLSv1_2)

    def test_context_refuses_tls_1_0_and_1_1(self):
        self.assertTrue(_refuses_tls_below_1_2(openrouter.build_tls_context()))
        opener = openrouter.build_opener()
        self.assertTrue(_refuses_tls_below_1_2(_https_handler(opener)._context))

    def test_options_are_used_when_minimum_version_cannot_be_set(self):
        stuck = property(lambda context: ssl.TLSVersion.TLSv1, _refuse_to_set)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            with mock.patch.object(ssl.SSLContext, "minimum_version", stuck):
                context = openrouter.build_tls_context()
                options = context.options
        self.assertTrue(options & ssl.OP_NO_TLSv1)
        self.assertTrue(options & ssl.OP_NO_TLSv1_1)

    def test_fails_closed_when_no_floor_can_be_set(self):
        stuck = property(lambda context: ssl.TLSVersion.TLSv1, _refuse_to_set)
        ignored = property(lambda context: 0, lambda context, value: None)
        before = len(netguard.attempts)
        with mock.patch.object(ssl.SSLContext, "minimum_version", stuck), \
                mock.patch.object(ssl.SSLContext, "options", ignored):
            with self.assertRaises(openrouter.TrustStoreError):
                openrouter.build_tls_context()
            result = call(openrouter.UrllibTransport())
        self.assertFalse(result.ok)
        self.assertEqual(result.failure.kind, "trust_store_unavailable")
        self.assertEqual(len(netguard.attempts), before)


class TimeoutKindTest(unittest.TestCase):
    def test_socket_timeout_and_builtin_timeout_error_are_both_timeouts(self):
        for exc in (socket.timeout("timed out"), TimeoutError(60, "Operation timed out")):
            for raised in (exc, urllib.error.URLError(exc)):
                with self.subTest(raised=repr(raised)):
                    result, _ = single(fo.Raise(raised))
                    self.assertEqual(result.failure.kind, "timeout")


class KeyCheckTest(unittest.TestCase):
    def test_non_ascii_key_is_refused_without_echoing_it(self):
        for bad_key in ("test-key-€-not-real", "test-key-café-not-real"):
            with self.subTest(key=ascii(bad_key)):
                fake = fo.FakeOpenRouter().script_chat(MODEL_A, fo.chat_reply("ok"))
                with self.assertRaises(ValueError) as caught:
                    call(fake, api_key=bad_key)
                self.assertNotIn(bad_key, str(caught.exception))
                self.assertEqual(fake.count(), 0)


class CostEdgeTest(unittest.TestCase):
    def test_nan_and_infinite_costs_are_unknown(self):
        for bad in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(cost=repr(bad)):
                usage = {"prompt_tokens": 5, "completion_tokens": 1, "cost": bad}
                result, _ = single(fo.chat_reply("ok", usage=usage))
                self.assertTrue(result.ok)
                self.assertIsNone(result.cost)


class NetworkGuardLookupTest(unittest.TestCase):
    def setUp(self):
        _allow_blocked_attempts(self)

    def test_lookups_and_udp_sends_are_guarded(self):
        names = ("gethostbyname", "gethostbyname_ex", "gethostbyaddr", "getnameinfo")
        unguarded = [n for n in names if not getattr(getattr(socket, n), "netguard", False)]
        if not getattr(socket.socket.sendto, "netguard", False):
            unguarded.append("socket.sendto")
        # Checked before any call, so a missing guard cannot reach the network.
        self.assertEqual(unguarded, [])
        self.assertTrue(netguard.is_installed())
        for func, args in (
            (socket.gethostbyname, ("openrouter.ai",)),
            (socket.gethostbyname_ex, ("openrouter.ai",)),
            (socket.gethostbyaddr, ("192.0.2.1",)),
            (socket.getnameinfo, (("192.0.2.1", 443), 0)),
        ):
            with self.subTest(func=func):
                with self.assertRaises(netguard.NetworkBlocked):
                    func(*args)
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            with self.assertRaises(netguard.NetworkBlocked):
                sock.sendto(b"x", ("192.0.2.1", 9))
        finally:
            sock.close()


class ModuleBoundaryTest(unittest.TestCase):
    SOURCE = os.path.join(REPO_ROOT, "backend", "openrouter.py")
    # Standard-library modules the client may import, written out by hand.
    ALLOWED_IMPORTS = {
        "collections", "concurrent", "dataclasses", "http", "json", "math",
        "os", "re", "socket", "ssl", "threading", "time", "typing", "urllib",
    }

    def tree(self):
        with open(self.SOURCE, "rb") as handle:
            return ast.parse(handle.read())

    def test_imports_are_standard_library_only(self):
        for node in ast.walk(self.tree()):
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                self.assertEqual(node.level, 0, "relative import (for example backend.config)")
                names = [node.module]
            else:
                continue
            for name in names:
                with self.subTest(module=name):
                    self.assertIn(name.split(".")[0], self.ALLOWED_IMPORTS)

    def test_no_environment_reads(self):
        names = set()
        for node in ast.walk(self.tree()):
            if isinstance(node, ast.Attribute):
                names.add(node.attr)
            elif isinstance(node, ast.Name):
                names.add(node.id)
        for banned in ("environ", "getenv", "putenv", "environb", "print"):
            self.assertNotIn(banned, names)

    def test_imports_without_site_packages(self):
        code = (
            "import sys, backend.openrouter\n"
            "bad = [m for m in ('backend.config', 'dotenv', 'httpx') if m in sys.modules]\n"
            "assert not bad, bad\n"
        )
        completed = subprocess.run(
            [sys.executable, "-B", "-S", "-E", "-s", "-c", code],
            cwd=REPO_ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr.decode("utf-8", "replace"))
        self.assertEqual(completed.stdout, b"")

    def test_strip_identity_list_no_longer_holds_the_client(self):
        import test_strip

        self.assertNotIn("backend/openrouter.py", test_strip.KEPT_FILES_UNCHANGED_FROM_UPSTREAM)


def _nested_text(depth, inner):
    return "[" * depth + inner + "]" * depth


def _parses(text):
    """Whether this interpreter's json module can parse `text` (its depth limit differs by version)."""
    try:
        json.loads(text)
    except RecursionError:
        return False
    return True


class DeepNestingTest(unittest.TestCase):
    DEPTH = 100000
    # Deep enough to break a recursive copy on every supported interpreter,
    # shallow enough for the json module of Python 3.9 to parse.
    MODERATE_DEPTH = 800

    def _check_deep_reasoning(self, result, parsable, depth):
        if parsable:
            self.assertTrue(result.ok)
            self.assertEqual(result.content, "Four.")
            for tree in (result.reasoning_details, result.as_dict()["reasoning_details"]):
                levels, node = 0, tree
                while isinstance(node, list):
                    levels += 1
                    node = node[0]
                self.assertEqual(levels, depth)
                self.assertEqual(node, "[redacted]")
        else:
            self.assertFalse(result.ok)
            self.assertEqual(result.failure.kind, "malformed_response")
            self.assertIsNone(result.content)
            self.assertIsNone(result.reasoning_details)

    def test_deeply_nested_reasoning_details_never_raise(self):
        for depth in (self.MODERATE_DEPTH, self.DEPTH):
            with self.subTest(depth=depth):
                text = (
                    '{"id": "gen-fake-deep", "choices": [{"index": 0, "finish_reason": "stop", '
                    '"message": {"role": "assistant", "content": "Four.", "reasoning_details": %s}}]}'
                    % _nested_text(depth, json.dumps(KEY))
                )
                parsable = _parses(text)
                body = text.encode("utf-8")
                fake = fo.FakeOpenRouter().script_chat(MODEL_A, fo.raw_reply(200, body))
                self._check_deep_reasoning(call(fake), parsable, depth)
                fake = fo.FakeOpenRouter().script_chat(MODEL_A, fo.raw_reply(200, body))
                results = openrouter.chat_completions_batch(
                    [(MODEL_A, MESSAGES)], api_key=KEY, timeout=TIMEOUT,
                    max_output_tokens=None, transport=fake,
                )
                self._check_deep_reasoning(results[0], parsable, depth)

    def test_deeply_nested_body_is_a_malformed_response(self):
        body = _nested_text(self.DEPTH, "").encode("utf-8")
        result, _ = single(fo.raw_reply(200, body))
        self.assertFalse(result.ok)
        self.assertEqual(result.failure.kind, "malformed_response")
        fake = fo.FakeOpenRouter().script_model_list(fo.raw_reply(200, body))
        listed = openrouter.list_models(timeout=TIMEOUT, transport=fake)
        self.assertFalse(listed.ok)
        self.assertEqual(listed.failure.kind, "malformed_response")

    def test_key_in_a_moderately_nested_structure_is_redacted(self):
        details = [{"type": "reasoning.text", "text": "uses " + KEY, KEY: KEY}]
        expected = [{"type": "reasoning.text", "text": "uses [redacted]", "[redacted]": "[redacted]"}]
        for _ in range(60):
            details = [{"step": details, "note": KEY}]
            expected = [{"step": expected, "note": "[redacted]"}]
        result, _ = single(fo.chat_reply("Four.", reasoning_details=details))
        self.assertTrue(result.ok)
        self.assertEqual(result.reasoning_details, expected)
        self.assertNotIn(KEY, json.dumps(result.as_dict()))

    def test_as_dict_matches_the_dataclasses_conversion(self):
        details = [{"type": "reasoning.text", "text": "step", "nested": [{"a": [1, 2.5, None, True]}]}]
        ok, _ = single(fo.chat_reply("Four.", usage=USAGE, reasoning_details=details))
        failed, _ = single(fo.error_reply(429, "slow down", headers={"Retry-After": "7"}))
        for result in (ok, failed):
            self.assertEqual(result.as_dict(), dataclasses.asdict(result))
        fake = fo.FakeOpenRouter().serve_model_list()
        listed = openrouter.list_models(timeout=TIMEOUT, transport=fake)
        self.assertEqual(listed.as_dict(), dataclasses.asdict(listed))


class NetworkGuardCheckTest(unittest.TestCase):
    def test_check_fails_when_an_attempt_was_recorded(self):
        with netguard.expect_blocked():
            with self.assertRaises(netguard.NetworkBlocked):
                socket.create_connection(("192.0.2.1", 443), 1)
            with self.assertRaises(AssertionError) as caught:
                netguard.check_no_attempts()
            self.assertIn("socket.create_connection", str(caught.exception))

    def test_check_passes_when_no_attempt_was_recorded(self):
        self.assertEqual(netguard.attempts, [])
        self.assertIsNone(netguard.check_no_attempts())

    def test_expected_attempts_are_not_kept(self):
        before = list(netguard.attempts)
        with netguard.expect_blocked():
            with self.assertRaises(netguard.NetworkBlocked):
                socket.getaddrinfo("openrouter.ai", 443)
            self.assertEqual(len(netguard.attempts), len(before) + 1)
        self.assertEqual(netguard.attempts, before)


class BatchOnResultTest(unittest.TestCase):
    def run_batch(self, fake, calls, on_result):
        return openrouter.chat_completions_batch(
            calls, api_key=KEY, timeout=TIMEOUT, max_output_tokens=None, transport=fake,
            on_result=on_result,
        )

    def test_each_result_handed_back_as_its_call_completes_from_the_calling_thread(self):
        import threading
        gate = threading.Event()
        waited = []

        def slow(_request):
            waited.append(gate.wait(5))
            return fo.chat_reply("from A")

        fake = fo.FakeOpenRouter()
        fake.script_chat(MODEL_A, slow)
        fake.script_chat(MODEL_B, fo.chat_reply("from B"))
        fake.script_chat(MODEL_C, fo.error_reply(500, "synthetic"))
        seen = []
        caller = threading.get_ident()

        def on_result(index, result):
            seen.append((index, result.model, result.ok, threading.get_ident()))
            if len(seen) == 2:
                gate.set()

        results = self.run_batch(fake, [(MODEL_A, MESSAGES), (MODEL_B, MESSAGES), (MODEL_C, MESSAGES)], on_result)
        self.assertEqual(waited, [True])
        self.assertEqual(sorted(seen[:2]), [(1, MODEL_B, True, caller), (2, MODEL_C, False, caller)])
        self.assertEqual(seen[2], (0, MODEL_A, True, caller))
        self.assertEqual([r.model for r in results], [MODEL_A, MODEL_B, MODEL_C])
        self.assertEqual([r.content for r in results], ["from A", "from B", None])

    def test_raising_on_result_loses_no_result(self):
        fake = fo.FakeOpenRouter()
        for model in (MODEL_A, MODEL_B, MODEL_C):
            fake.script_chat(model, fo.chat_reply("ok"))
        seen = []

        def on_result(index, result):
            seen.append((index, result.model))
            if index == 0:
                raise ValueError("synthetic first")
            if index == 2:
                raise KeyError("synthetic second")

        with self.assertRaises(RuntimeError) as caught:
            self.run_batch(fake, [(MODEL_A, MESSAGES), (MODEL_B, MESSAGES), (MODEL_C, MESSAGES)], on_result)
        self.assertEqual(sorted(seen), [(0, MODEL_A), (1, MODEL_B), (2, MODEL_C)])
        self.assertIsInstance(caught.exception.__cause__, (ValueError, KeyError))
        self.assertIn("call 0 (ValueError), call 2 (KeyError)", str(caught.exception))
        self.assertEqual(fake.count("chat"), 3)

    def test_on_result_must_be_callable(self):
        fake = fo.FakeOpenRouter()
        fake.script_chat(MODEL_A, fo.chat_reply("ok"))
        with self.assertRaises(TypeError):
            self.run_batch(fake, [(MODEL_A, MESSAGES)], "not callable")
        self.assertEqual(fake.count(), 0)


def tearDownModule():
    # A blocked connection attempt that some code caught and turned into a
    # result would otherwise leave every test green.
    netguard.check_no_attempts()


if __name__ == "__main__":
    unittest.main()
