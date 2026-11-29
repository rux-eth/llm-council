"""Tests for tests/council_launcher.py, the launcher that serves the tool
server with the fake OpenRouter, scripted by call kind and order.

In process: the launcher's transport is built from a script and called the
way the client calls it. Standard library only; runs on Python 3.9 and later.
"""

import datetime
import json
import os
import shutil
import sys
import tempfile
import time
import unittest

TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(TESTS_DIR)
for _path in (REPO_ROOT, TESTS_DIR):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import netguard  # noqa: E402,F401
import fake_openrouter as fake_or  # noqa: E402
import council_launcher as launcher  # noqa: E402
import test_mcp_server as server_tests  # noqa: E402
from backend import checker, council, openrouter  # noqa: E402

KEY = "sk-or-v1-launcher-test-FAKE-" + "fedcba9876543210" * 2  # 28 + 32 = 60 characters
MODEL = "lab-a/one"


def body(messages, model=MODEL):
    return json.dumps({"model": model, "messages": messages}).encode("utf-8")


def system(prompt):
    return [{"role": "system", "content": prompt}, {"role": "user", "content": "context"}]


def user(text):
    return [{"role": "user", "content": text}]


class Base(unittest.TestCase):
    def transport(self, script):
        tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp, True)
        self.log_path = os.path.join(tmp, "requests.jsonl")
        return launcher.build_transport(dict({"models": [MODEL]}, **script), self.log_path)

    def log(self):
        with open(self.log_path, encoding="utf-8") as handle:
            return [json.loads(line) for line in handle if line.strip()]

    def send(self, transport, messages, headers=None):
        data = body(messages)
        reply = transport.send("POST", fake_or.CHAT_URL,
                               headers or {"Authorization": "Bearer " + KEY}, data, 10)
        return data, reply


class TestClassifyAndLog(Base):
    def test_each_kind_is_named_by_its_prompt_and_logged_without_headers(self):
        t = self.transport({})
        stage1 = council.STAGE1_PROMPT.split("{", 1)[0] + "question"
        stage2 = council.STAGE2_PROMPT.split("{", 1)[0] + "question"
        stage3 = council.STAGE3_PROMPT.split("{", 1)[0] + "question"
        sizes = []
        for messages in (system(checker.CHECKER_SYSTEM_PROMPT),
                         system(checker.SECOND_LOOK_SYSTEM_PROMPT),
                         user(stage1), user(stage2), user(stage3)):
            data, reply = self.send(t, messages)
            sizes.append(len(data))
            self.assertEqual(reply.status, 200)
        t.send("GET", fake_or.MODELS_URL, {"Authorization": "Bearer " + KEY}, None, 10)
        entries = self.log()
        self.assertEqual([e["kind"] for e in entries],
                         ["pass", "second_look", "answer", "review", "chairman", "models"])
        self.assertEqual([e["seq"] for e in entries], [1, 2, 3, 4, 5, 6])
        self.assertEqual([e["body_bytes"] for e in entries], sizes + [0])
        self.assertEqual([e["model"] for e in entries], [MODEL] * 5 + [None])
        for entry in entries:
            self.assertEqual(sorted(entry), sorted(launcher.LOG_FIELDS))
            self.assertLessEqual(entry["started"], entry["ended"])
        with open(self.log_path, encoding="utf-8") as handle:
            text = handle.read()
        for window in [KEY[i:i + 8] for i in range(len(KEY) - 7)]:
            self.assertNotIn(window, text)
        self.assertNotIn("Authorization", text)
        self.assertNotIn("context", text)

    def test_replies_by_kind_and_order_then_the_default(self):
        t = self.transport({"replies": {"pass": [
            {"preset": "pass_with_gaps"},
            {"error": {"status": 502, "message": "upstream failed"}},
        ]}})
        _, first = self.send(t, system(checker.CHECKER_SYSTEM_PROMPT))
        _, second = self.send(t, system(checker.CHECKER_SYSTEM_PROMPT))
        _, third = self.send(t, system(checker.CHECKER_SYSTEM_PROMPT))
        self.assertEqual(second.status, 502)
        self.assertEqual(json.loads(second.body)["error"]["message"], "upstream failed")
        content = json.loads(json.loads(third.body)["choices"][0]["message"]["content"])
        self.assertEqual(content, {"verdict": "sufficient", "gaps": [], "leading_language": []})
        self.assertEqual([e["reply_index"] for e in self.log()], [0, 1, None])

    def test_delay_per_reply(self):
        t = self.transport({"replies": {"answer": [{"preset": "answer", "delay_seconds": 0.25}]}})
        before = time.monotonic()
        self.send(t, user(council.STAGE1_PROMPT.split("{", 1)[0]))
        self.assertGreaterEqual(time.monotonic() - before, 0.25)
        entry, = self.log()
        self.assertGreaterEqual(entry["ended"] - entry["started"], 0.25)

    def test_timeout_reply_raises(self):
        t = self.transport({"replies": {"chairman": [{"timeout": True}]}})
        with self.assertRaises(Exception):
            self.send(t, user(council.STAGE3_PROMPT.split("{", 1)[0]))
        self.assertEqual(self.log()[0]["kind"], "chairman")


def fixed_clock():
    return datetime.datetime(2026, 1, 1, tzinfo=datetime.timezone.utc)


class TestPresetsThroughTheEngine(Base):
    def test_pass_with_gaps_of_each_where_and_leading_language(self):
        t = self.transport({"replies": {"pass": [{"preset": "pass_with_gaps"}]}})
        state = checker.run_pass("Question: q", model=MODEL, pass_limit=2, api_key=KEY,
                                         timeout=10, max_output_tokens=1000, transport=t,
                                         clock=fixed_clock, reasoning_effort=None)
        record = state["passes"][-1]
        self.assertEqual(record["status"], checker.STATUS_OK, record)
        self.assertEqual(sorted(g["where"] for g in record["gaps"]), sorted(checker.WHERES))
        self.assertEqual(len(record["leading_language"]), 1)

    def test_sufficient_pass_and_second_look(self):
        t = self.transport({"replies": {"pass": [{"preset": "pass_sufficient"}],
                                        "second_look": [{"preset": "second_look_no_splits"}]}})
        state = checker.run_pass("Question: q", model=MODEL, pass_limit=2, api_key=KEY,
                                         timeout=10, max_output_tokens=1000, transport=t,
                                         clock=fixed_clock, reasoning_effort=None)
        record = state["passes"][-1]
        self.assertEqual((record["status"], record["verdict"]), (checker.STATUS_OK, "sufficient"))
        look = checker.second_look("Question: q", [("A", "yes"), ("B", "yes")], model=MODEL,
                                   api_key=KEY, timeout=10, max_output_tokens=1000, transport=t,
                                   clock=fixed_clock, reasoning_effort=None)
        self.assertEqual(look["status"], checker.STATUS_OK, look)

    def test_every_preset_name_is_known(self):
        self.assertLessEqual({"pass_with_gaps", "pass_sufficient", "second_look_no_splits",
                              "answer", "review", "chairman_full", "openrouter_error"},
                             set(launcher.PRESETS))


class TestCommandLine(unittest.TestCase):
    def test_command_and_arguments(self):
        command = launcher.command("/tmp/s.json", "/tmp/r.jsonl", "python3")
        self.assertEqual(command[:2], ["python3", "-I"])
        self.assertEqual(command[2], os.path.join(TESTS_DIR, "council_launcher.py"))
        args = launcher.parse_arguments(command[3:])
        self.assertEqual((args.script, args.request_log), ("/tmp/s.json", "/tmp/r.jsonl"))

    def test_tool_names_can_be_imported(self):
        module = server_tests.load_server_module()
        self.assertEqual(tuple(module.TOOL_NAMES),
                         ("council_start", "council_check", "council_run", "council_details"))
        self.assertEqual(tuple(launcher.TOOL_NAMES), tuple(module.TOOL_NAMES))

    def test_redaction_marker_is_the_client_one(self):
        self.assertEqual(server_tests.load_server_module().REDACTION, openrouter.REDACTION)


if __name__ == "__main__":
    unittest.main()
