"""Tests for the limits a new install ships with, for an answer cut off at
the output cap, and for a reply that holds only blank keep-alive padding.

Real runs showed that a model which thinks at length (no reasoning effort sent)
needs more than 120 seconds and more than 8,000 output tokens for one answer,
so a call was cut off by the time limit or its answer by the token cap.

No network: the only transport is the fake in tests/fake_openrouter.py.
Expected values are written out by hand in this file.
"""

import json
import os
import sys
import unittest

TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(TESTS_DIR)
for _path in (REPO_ROOT, TESTS_DIR):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import netguard  # noqa: E402,F401
import fake_openrouter as fo  # noqa: E402
import test_orchestrator as ot  # noqa: E402
from backend import config, openrouter  # noqa: E402

MANIFEST_PATH = os.path.join(REPO_ROOT, ".claude-plugin", "plugin.json")
BLANK_PADDING_MESSAGE = (
    "OpenRouter answered HTTP 200 but sent only blank keep-alive padding and no answer, so "
    "the model's provider most likely failed. The call may still have been billed.")
CUT_OFF_REASON = (
    "{model}'s stage 1 answer was cut off at the output cap (finish_reason \"length\") "
    "before it finished, so it was dropped; a higher max_output_tokens setting leaves "
    "room for it.")


class TestShippedLimits(unittest.TestCase):
    def test_the_defaults(self):
        cfg = config.load_config(ot.make_env("/tmp", {
            "checker_max_passes": None, "request_timeout_seconds": None,
            "run_deadline_seconds": None, "max_output_tokens": None}))
        self.assertEqual(cfg.request_timeout_seconds, 300.0)
        self.assertEqual(cfg.run_deadline_seconds, 1200.0)
        self.assertEqual(cfg.max_output_tokens, 16000)

    def test_the_manifest_agrees(self):
        with open(MANIFEST_PATH, encoding="utf-8") as handle:
            options = json.load(handle)["userConfig"]
        self.assertEqual(options["request_timeout_seconds"]["default"], 300)
        self.assertEqual(options["run_deadline_seconds"]["default"], 1200)
        self.assertEqual(options["max_output_tokens"]["default"], 16000)


class TestBlankPadding(unittest.TestCase):
    def call(self, body):
        fake = fo.FakeOpenRouter().script_chat("vendor/model", fo.raw_reply(200, body))
        return openrouter.chat_completion(
            "vendor/model", [{"role": "user", "content": "Q?"}], api_key="sk-test-" + "0" * 48,
            timeout=30, max_output_tokens=100, transport=fake)

    def test_only_white_space_is_an_upstream_failure(self):
        for body in (b"\n         \n\n         \n", b"", b"   "):
            with self.subTest(body=body):
                result = self.call(body)
                self.assertFalse(result.ok)
                self.assertEqual(result.failure.kind, openrouter.KIND_BLANK_BODY)
                self.assertEqual(result.failure.message, BLANK_PADDING_MESSAGE)

    def test_padding_followed_by_an_answer_is_an_answer(self):
        body = b"\n         \n\n" + json.dumps({"choices": [{"message": {"content": "Yes."},
                                                       "finish_reason": "stop"}]}).encode()
        result = self.call(body)
        self.assertTrue(result.ok, result.failure)
        self.assertEqual(result.content, "Yes.")

    def test_a_blank_model_list_names_no_model_provider(self):
        fake = fo.FakeOpenRouter().script_model_list(fo.raw_reply(200, b"  \n "))
        result = openrouter.list_models(timeout=30, transport=fake)
        self.assertFalse(result.ok)
        self.assertEqual(result.failure.kind, openrouter.KIND_BLANK_BODY)
        self.assertEqual(result.failure.message,
                         "OpenRouter answered HTTP 200 but sent an empty model list body.")

    def test_a_body_that_is_not_json_is_still_malformed(self):
        result = self.call(b'\n  {"choices": [ not json')
        self.assertEqual(result.failure.kind, openrouter.KIND_MALFORMED_JSON)


if __name__ == "__main__":
    unittest.main()
