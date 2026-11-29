"""Tests for hooks/gate.py and hooks/hooks.json, run as real processes, and
for the tool server's gated-name rule.

Standard library only. Runs on Python 3.9 and later. The hook is started as
hooks/hooks.json declares it, "python3 -I <script> <event>", with the
interpreter running this suite in place of "python3". The hook inputs are
synthetic, shaped like inputs Claude Code sends, with made-up ids and paths.
Where a failure must be forced inside the hook, or the clock fixed, a small
driver process loads hooks/gate.py from its path and changes one thing
before calling its main function.
"""

import json
import os
import shutil
import stat
import subprocess
import sys
import tempfile
import time
import unittest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
for _path in (REPO_ROOT, TESTS_DIR):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from backend import gate  # noqa: E402
import test_mcp_server as server_tests  # noqa: E402
import council_launcher as launcher  # noqa: E402
from test_gate import (  # noqa: E402
    FAKE_KEY, OTHER_KEY, KEY_40, KEY_41, SESSION_A, SESSION_B, PROMPT_1, RUN_1, RUN_2,
    TOOL_USE_1, TOOL_USE_2, START, CHECK, RUN, Clock, expected_gate_key, expected_name,
    pending_body, put_record, put_record_with_tag, read_doc, right_tag, run_body, ticket_body,
    wrong_tags,
)

HOOK_PATH = os.path.join(REPO_ROOT, "hooks", "gate.py")
HOOKS_JSON_PATH = os.path.join(REPO_ROOT, "hooks", "hooks.json")
SERVER_PATH = os.path.join(REPO_ROOT, "backend", "mcp_server.py")
FULL = "mcp__plugin_llm-council_council__"
PROMPT_2 = "prompt-2-5555"

HOOK_DRIVER = r'''
import importlib.util, json, sys
hook_path, setup = sys.argv[1], json.loads(sys.argv[2])
spec = importlib.util.spec_from_file_location("gate_hook_entry", hook_path)
entry = importlib.util.module_from_spec(spec)
spec.loader.exec_module(entry)

class Broken(object):
    def __getattr__(self, name):
        raise OSError("stream broken by the test")

def raiser(*args, **kwargs):
    raise RuntimeError("fault forced by the test")

if setup.get("block_import"):
    sys.modules["backend.gate"] = None
for name in setup.get("raise_in", []):
    import backend.gate as module
    setattr(module, name, raiser)
if setup.get("broken_stdin"):
    sys.stdin = Broken()
if setup.get("broken_stdout"):
    sys.stdout = Broken()
clock = setup.get("clock")
code = entry.main(["gate.py"] + setup["args"], clock=(lambda: clock) if clock is not None else None)
sys.stdout = sys.__stdout__
sys.exit(code)
'''

STUB_SERVER_DRIVER = r'''
import importlib.util, sys
spec = importlib.util.spec_from_file_location("mcp_server_with_stub", sys.argv[1])
server = importlib.util.module_from_spec(spec)
spec.loader.exec_module(server)

def stub(call, arguments, params, accepted):
    return server.text_result("stub ran for " + accepted.session_id)

server.GATED_HANDLERS["council_start"] = stub
sys.exit(server.main())
'''


def pre_input(tool, session=SESSION_A, prompt=PROMPT_1, tool_use_id=TOOL_USE_1, mode="default",
              run_id=None):
    payload = {
        "cwd": "/tmp/example-project",
        "effort": {"level": "medium"},
        "hook_event_name": "PreToolUse",
        "mcp_server": {"name": "plugin:llm-council:council", "source": "plugin"},
        "permission_mode": mode,
        "prompt_id": prompt,
        "session_id": session,
        "tool_input": {} if run_id is None else {"run_id": run_id},
        "tool_name": FULL + tool,
        "tool_use_id": tool_use_id,
        "transcript_path": "/home/example/.claude/projects/-tmp-example-project/%s.jsonl" % session,
    }
    return payload


def expansion_input(session=SESSION_A, prompt=PROMPT_1, command="llm-council:council",
                    expansion_type="slash_command", source="plugin",
                    event="UserPromptExpansion"):
    return {
        "command_args": "",
        "command_name": command,
        "command_source": source,
        "cwd": "/tmp/example-project",
        "expansion_type": expansion_type,
        "hook_event_name": event,
        "permission_mode": "default",
        "prompt": "/" + command,
        "prompt_id": prompt,
        "session_id": session,
        "transcript_path": "/home/example/.claude/projects/-tmp-example-project/%s.jsonl" % session,
    }


class HookCase(unittest.TestCase):
    def setUp(self):
        self.data = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.data, True)
        self.folder = os.path.join(self.data, "gate")

    def env(self, key=FAKE_KEY, **options):
        env = {"PATH": os.environ.get("PATH", ""), "HOME": self.data, "CLAUDE_PLUGIN_DATA": self.data}
        if key is not None:
            env["CLAUDE_PLUGIN_OPTION_OPENROUTER_API_KEY"] = key
        for name, value in options.items():
            env["CLAUDE_PLUGIN_OPTION_" + name.upper()] = value
        return env

    def server_gate(self, clock=None, key=FAKE_KEY):
        env = self.env(key)
        return gate.ServerGate(env) if clock is None else gate.ServerGate(env, clock=clock)

    def run_hook(self, args, payload, env=None, setup=None, timeout=60):
        data = payload if isinstance(payload, bytes) else json.dumps(payload).encode("utf-8")
        if setup is None:
            command = [sys.executable, "-I", HOOK_PATH] + args
        else:
            command = [sys.executable, "-I", "-c", HOOK_DRIVER, HOOK_PATH,
                       json.dumps(dict(setup, args=args))]
        proc = subprocess.run(command, input=data, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                              env=self.env() if env is None else env, cwd=self.data, timeout=timeout)
        self.assert_no_secret(proc.stdout + proc.stderr)
        return proc

    def assert_no_secret(self, blob):
        gate_key = expected_gate_key(FAKE_KEY)
        for secret in (FAKE_KEY.encode("utf-8"), FAKE_KEY.encode("utf-8").hex().encode("ascii"),
                       gate_key, gate_key.hex().encode("ascii")):
            self.assertNotIn(secret, blob)

    def decide(self, payload, env=None, args=("pre-tool-use",), setup=None, timeout=60):
        proc = self.run_hook(list(args), payload, env, setup, timeout)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(proc.stderr, b"")
        output = json.loads(proc.stdout.decode("utf-8"))
        specific = output["hookSpecificOutput"]
        self.assertEqual(specific["hookEventName"], "PreToolUse")
        return specific["permissionDecision"], specific.get("permissionDecisionReason")

    def expand(self, payload, env=None, setup=None):
        proc = self.run_hook(["prompt-expansion"], payload, env, setup)
        self.assertEqual((proc.returncode, proc.stdout, proc.stderr), (0, b"", b""))

    def ticket(self, tool_use_id):
        path = os.path.join(self.folder, expected_name("ticket", [tool_use_id]))
        return read_doc(path)["body"] if os.path.exists(path) else None

    def tickets(self):
        if not os.path.isdir(self.folder):
            return []
        return [n for n in os.listdir(self.folder) if n.startswith("ticket-") and n.endswith(".json")]

    def pendings(self):
        if not os.path.isdir(self.folder):
            return []
        return [n for n in os.listdir(self.folder) if n.startswith("pending-")]

    def pending_path(self, session=SESSION_A, prompt=PROMPT_1):
        return os.path.join(self.folder, expected_name("pending", [session, prompt]))

    def assert_denied(self, payload, reason, env=None):
        decision, text = self.decide(payload, env)
        self.assertEqual(decision, "deny")
        if reason is not None:
            self.assertEqual(text, reason)
        self.assertEqual(self.tickets(), [])
        return text


class TestTypedStart(HookCase):
    def test_typed_start_is_allowed_once_and_only_once(self):
        self.expand(expansion_input())
        self.assertTrue(os.path.exists(self.pending_path()))
        self.assertEqual(self.decide(pre_input(START))[0], "allow")
        body = self.ticket(TOOL_USE_1)
        self.assertEqual((body["tool"], body["session_id"], body["tool_use_id"]),
                         (START, SESSION_A, TOOL_USE_1))
        self.assertNotIn("run_id", body)
        self.assertIs(type(body["issued_at"]), int)
        # A second start in the same typed turn.
        decision, reason = self.decide(pre_input(START, tool_use_id=TOOL_USE_2))
        self.assertEqual((decision, reason), ("ask", gate.REASON_MODEL_STARTED))
        self.assertIsNotNone(self.ticket(TOOL_USE_2))

    def test_model_initiated_start_asks(self):
        self.assertEqual(self.decide(pre_input(START)), ("ask", gate.REASON_MODEL_STARTED))
        self.assertIsNotNone(self.ticket(TOOL_USE_1))
        # A typed authorization of another session does not help.
        self.expand(expansion_input(session=SESSION_B))
        self.assertEqual(self.decide(pre_input(START, tool_use_id=TOOL_USE_2))[0], "ask")

    def test_missing_prompt_id_asks(self):
        self.expand(expansion_input())
        payload = pre_input(START)
        del payload["prompt_id"]
        self.assertEqual(self.decide(payload)[0], "ask")
        payload["prompt_id"] = 7
        self.assertEqual(self.decide(payload)[0], "ask")

    def test_two_processes_give_exactly_one_allow(self):
        for round_number in range(3):
            prompt = "prompt-race-%d" % round_number
            self.expand(expansion_input(prompt=prompt))
            procs = []
            for index in range(2):
                procs.append(subprocess.Popen(
                    [sys.executable, "-I", HOOK_PATH, "pre-tool-use"], stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=self.env(), cwd=self.data))
            inputs = [json.dumps(pre_input(START, prompt=prompt,
                                           tool_use_id="toolu-race-%d-%d" % (round_number, i))).encode()
                      for i in range(2)]
            for proc, data in zip(procs, inputs):
                proc.stdin.write(data)
            for proc in procs:
                proc.stdin.close()
            decisions = []
            for proc in procs:
                out = proc.stdout.read()
                proc.wait(60)
                proc.stdout.close()
                proc.stderr.close()
                decisions.append(json.loads(out.decode())["hookSpecificOutput"]["permissionDecision"])
            self.assertEqual(sorted(decisions), ["allow", "ask"])

    def test_typed_start_in_plan_mode_asks_and_consumes(self):
        self.expand(expansion_input())
        self.assertEqual(self.decide(pre_input(START, mode="plan")), ("ask", gate.REASON_TYPED_PLAN))
        self.assertTrue(os.path.exists(self.pending_path() + ".used"))
        self.assertIsNotNone(self.ticket(TOOL_USE_1))
        self.assertEqual(self.decide(pre_input(START, tool_use_id=TOOL_USE_2)),
                         ("ask", gate.REASON_MODEL_STARTED))

    def test_forged_or_altered_pending_authorization_asks(self):
        os.makedirs(self.folder)
        now = int(time.time())
        put_record(self.folder, "pending", [SESSION_A, PROMPT_1], pending_body(SESSION_A, PROMPT_1, now),
                   OTHER_KEY)
        self.assertEqual(self.decide(pre_input(START))[0], "ask")
        path = put_record(self.folder, "pending", [SESSION_A, PROMPT_2],
                          pending_body(SESSION_A, PROMPT_2, now))
        doc = read_doc(path)
        doc["body"]["issued_at"] = now + 1
        with open(path, "w") as handle:
            json.dump(doc, handle)
        self.assertEqual(self.decide(pre_input(START, prompt=PROMPT_2, tool_use_id=TOOL_USE_2))[0], "ask")


class TestRunCalls(HookCase):
    def test_valid_check_and_run_are_allowed_with_a_ticket(self):
        self.server_gate().create_run_record(RUN_1, SESSION_A, 2)
        self.assertEqual(self.decide(pre_input(CHECK, run_id=RUN_1))[0], "allow")
        self.assertEqual(self.ticket(TOOL_USE_1)["run_id"], RUN_1)
        self.assertEqual(self.ticket(TOOL_USE_1)["tool"], CHECK)
        self.assertEqual(self.decide(pre_input(RUN, run_id=RUN_1, tool_use_id=TOOL_USE_2))[0], "allow")
        self.assertEqual(self.ticket(TOOL_USE_2)["tool"], RUN)

    def test_unknown_foreign_and_expired_runs_are_denied(self):
        self.assert_denied(pre_input(CHECK, run_id=RUN_1), gate.REASON_UNKNOWN_RUN)
        self.server_gate().create_run_record(RUN_1, SESSION_B, 2)
        self.assert_denied(pre_input(RUN, run_id=RUN_1), gate.REASON_OTHER_SESSION)
        # Issued 3,605 seconds ago: past the default lifetime of 3,600.
        self.server_gate(Clock(time.time() - 3605)).create_run_record(RUN_2, SESSION_A, 2)
        self.assert_denied(pre_input(CHECK, run_id=RUN_2), gate.REASON_RUN_EXPIRED)

    def test_lifetime_boundary(self):
        # Issue time: floor(1,900,000,000.25) = 1,900,000,000; lifetime 3,600.
        self.server_gate(Clock(1900000000.25)).create_run_record(RUN_1, SESSION_A, 2)
        decision, _ = self.decide(pre_input(CHECK, run_id=RUN_1),
                                  setup={"clock": 1900000000 + 3600 - 0.001})
        self.assertEqual(decision, "allow")
        decision, reason = self.decide(pre_input(CHECK, run_id=RUN_1, tool_use_id=TOOL_USE_2),
                                       setup={"clock": 1900000000 + 3600})
        self.assertEqual((decision, reason), ("deny", gate.REASON_RUN_EXPIRED))
        self.assertIsNone(self.ticket(TOOL_USE_2))

    def test_pass_ceiling_and_execution(self):
        server = self.server_gate()
        server.create_run_record(RUN_1, SESSION_A, 2)
        self.assertIs(server.record_pass(RUN_1), True)
        # Passes used 1, ceiling 2: a check is allowed.
        self.assertEqual(self.decide(pre_input(CHECK, run_id=RUN_1))[0], "allow")
        self.assertIs(server.record_pass(RUN_1), True)
        os.remove(os.path.join(self.folder, expected_name("ticket", [TOOL_USE_1])))
        # Passes used 2 = ceiling: a check is denied, a run is allowed.
        self.assert_denied(pre_input(CHECK, run_id=RUN_1, tool_use_id=TOOL_USE_2),
                           gate.REASON_RUN_LIMITS)
        self.assertEqual(self.decide(pre_input(RUN, run_id=RUN_1, tool_use_id="toolu-3"))[0], "allow")
        os.remove(os.path.join(self.folder, expected_name("ticket", ["toolu-3"])))
        self.assertIs(server.record_execution(RUN_1), True)
        self.assert_denied(pre_input(RUN, run_id=RUN_1, tool_use_id="toolu-4"), gate.REASON_RUN_LIMITS)
        server.create_run_record(RUN_2, SESSION_A, 3)
        server.record_execution(RUN_2)
        self.assert_denied(pre_input(CHECK, run_id=RUN_2, tool_use_id="toolu-5"), gate.REASON_RUN_LIMITS)

    def test_a_ceiling_of_four_allows_three_checks_with_no_prompt(self):
        server = self.server_gate()
        server.create_run_record(RUN_1, SESSION_A, 4)
        self.assertIs(server.record_pass(RUN_1), True)
        # Passes 2, 3 and 4 come through council_check, each allowed outright.
        for number in (2, 3, 4):
            tool_use_id = "toolu-pass-%d" % number
            decision, _ = self.decide(pre_input(CHECK, run_id=RUN_1, tool_use_id=tool_use_id))
            self.assertEqual(decision, "allow")
            # The server consumes the ticket before it records the pass.
            os.remove(os.path.join(self.folder, expected_name("ticket", [tool_use_id])))
            self.assertIs(server.record_pass(RUN_1), True)
        # A fifth pass: the hook denies it and the server refuses to record it.
        self.assert_denied(pre_input(CHECK, run_id=RUN_1, tool_use_id="toolu-pass-5"),
                           gate.REASON_RUN_LIMITS)
        refusal = server.record_pass(RUN_1)
        self.assertIsInstance(refusal, str)
        self.assertTrue(refusal)

    def test_plan_mode_continuation(self):
        server = self.server_gate()
        server.create_run_record(RUN_1, SESSION_A, 2)
        for tool, tool_use_id in ((CHECK, TOOL_USE_1), (RUN, TOOL_USE_2)):
            decision, reason = self.decide(pre_input(tool, run_id=RUN_1, mode="plan",
                                                     tool_use_id=tool_use_id))
            self.assertEqual((decision, reason), ("ask", gate.continuation_reason(RUN_1)))
            self.assertIsNotNone(self.ticket(tool_use_id))
        self.assertIn(RUN_1, gate.continuation_reason(RUN_1))
        shutil.rmtree(self.folder)
        self.assert_denied(pre_input(CHECK, run_id=RUN_1, mode="plan"), gate.REASON_UNKNOWN_RUN)
        server = self.server_gate()
        server.create_run_record(RUN_1, SESSION_B, 2)
        self.assert_denied(pre_input(CHECK, run_id=RUN_1, mode="plan"), gate.REASON_OTHER_SESSION)
        server.create_run_record(RUN_2, SESSION_A, 1)
        server.record_pass(RUN_2)
        self.assert_denied(pre_input(CHECK, run_id=RUN_2, mode="plan"), gate.REASON_RUN_LIMITS)
        self.server_gate(Clock(time.time() - 3605)).create_run_record("20261126T110000Z-00000000000000aa", SESSION_A, 2)
        self.assert_denied(pre_input(RUN, run_id="20261126T110000Z-00000000000000aa", mode="plan"), gate.REASON_RUN_EXPIRED)

    def test_forged_altered_or_mismatched_run_records_are_denied(self):
        os.makedirs(self.folder)
        now = int(time.time())
        put_record(self.folder, "run", [RUN_1], run_body(RUN_1, SESSION_A, now), OTHER_KEY)
        self.assert_denied(pre_input(CHECK, run_id=RUN_1), gate.REASON_UNKNOWN_RUN)
        path = put_record(self.folder, "run", [RUN_1], run_body(RUN_1, SESSION_A, now, used=2))
        doc = read_doc(path)
        doc["body"]["passes_used"] = 0
        with open(path, "w") as handle:
            json.dump(doc, handle)
        self.assert_denied(pre_input(CHECK, run_id=RUN_1), gate.REASON_UNKNOWN_RUN)
        put_record(self.folder, "run", [RUN_1], pending_body(SESSION_A, RUN_1, now))
        self.assert_denied(pre_input(CHECK, run_id=RUN_1), gate.REASON_UNKNOWN_RUN)
        put_record(self.folder, "run", [RUN_1], run_body(RUN_2, SESSION_A, now))
        self.assert_denied(pre_input(CHECK, run_id=RUN_1), gate.REASON_UNKNOWN_RUN)


class TestMalformedAndSettings(HookCase):
    def test_malformed_input_is_denied_without_a_ticket(self):
        cases = [b"not json", b"\xff\xfe", b"[1, 2]", b"", b"null"]
        for key in ("session_id", "tool_use_id", "tool_name", "hook_event_name"):
            payload = pre_input(START)
            del payload[key]
            cases.append(payload)
        for key, value in (("hook_event_name", "PostToolUse"), ("hook_event_name", "PermissionRequest"),
                           ("session_id", ""), ("session_id", 5), ("tool_use_id", ""),
                           ("tool_name", FULL + "council_ping"), ("tool_name", "council_start"),
                           ("tool_name", FULL + "council_details")):
            payload = pre_input(START)
            payload[key] = value
            cases.append(payload)
        for tool in (CHECK, RUN):
            missing = pre_input(tool)
            cases.append(missing)
            wrong = pre_input(tool)
            wrong["tool_input"] = {"run_id": 123}
            cases.append(wrong)
            not_object = pre_input(tool)
            not_object["tool_input"] = [RUN_1]
            cases.append(not_object)
        for payload in cases:
            with self.subTest(payload=payload):
                self.assert_denied(payload, gate.REASON_MALFORMED)

    def test_settings_error_denies_with_the_settings_sentences(self):
        text = self.assert_denied(pre_input(START), None, self.env(ticket_lifetime_seconds="10"))
        self.assertTrue(text.startswith(gate.REASON_SETTINGS + " "), text)
        self.assertIn("ticket_lifetime_seconds", text)
        self.assertIn("must be from 30 to 3600", text)

    def test_unknown_preset_denies_with_the_preset_sentence(self):
        text = self.assert_denied(pre_input(START), None, self.env(preset="Turbo-Lineup-9"))
        self.assertTrue(text.startswith(gate.REASON_SETTINGS + " "), text)
        for word in ("preset", "budget", "balanced", "max", "karpathy"):
            self.assertIn(word, text)
        self.assertNotIn("Turbo-Lineup-9", text)
        self.assertNotIn(FAKE_KEY, text)

    def test_permission_mode(self):
        payload = pre_input(START)
        del payload["permission_mode"]
        self.assert_denied(payload, gate.REASON_MALFORMED)
        self.assert_denied(pre_input(START, mode=5), gate.REASON_MALFORMED)
        self.assert_denied(pre_input(START, mode=None), gate.REASON_MALFORMED)
        self.server_gate().create_run_record(RUN_1, SESSION_A, 2)
        self.assertEqual(self.decide(pre_input(CHECK, run_id=RUN_1, mode="futureMode")),
                         ("ask", gate.continuation_reason(RUN_1)))
        self.assertIsNotNone(self.ticket(TOOL_USE_1))
        self.assertEqual(self.decide(pre_input(START, mode="futureMode", tool_use_id=TOOL_USE_2)),
                         ("ask", gate.REASON_MODEL_STARTED))
        self.expand(expansion_input(prompt=PROMPT_2))
        self.assertEqual(self.decide(pre_input(START, prompt=PROMPT_2, mode="futureMode",
                                               tool_use_id="toolu-3")),
                         ("ask", gate.REASON_TYPED_PLAN))

    def test_known_modes_allow_a_typed_start(self):
        for index, mode in enumerate(("default", "acceptEdits", "auto", "dontAsk", "bypassPermissions")):
            prompt = "prompt-mode-%d" % index
            self.expand(expansion_input(prompt=prompt))
            self.assertEqual(self.decide(pre_input(START, prompt=prompt, mode=mode,
                                                   tool_use_id="toolu-mode-%d" % index))[0], "allow")


class TestKeyLength(HookCase):
    def test_key_of_40_is_refused_everywhere(self):
        env = self.env(key=KEY_40)
        self.expand(expansion_input(), env)
        self.assertEqual(self.pendings(), [])
        self.assert_denied(pre_input(START), gate.REASON_MISSING_KEY, env)
        self.assert_denied(pre_input(START), gate.REASON_MISSING_KEY, self.env(key=None))

    def test_key_of_41_is_accepted(self):
        env = self.env(key=KEY_41)
        self.expand(expansion_input(), env)
        self.assertEqual(self.decide(pre_input(START), env)[0], "allow")


class TestPromptExpansion(HookCase):
    def test_other_commands_record_nothing(self):
        for payload in (expansion_input(command="llm-council:probe"),
                        expansion_input(command="llm-council:council-extra"),
                        expansion_input(expansion_type="mcp_prompt"),
                        expansion_input(source="user"),
                        expansion_input(event="UserPromptSubmit"),
                        expansion_input(session=""),
                        expansion_input(prompt="")):
            with self.subTest(payload=payload):
                self.expand(payload)
                self.assertEqual(self.pendings(), [])

    def test_failure_at_each_stage_records_nothing_and_stays_silent(self):
        missing = expansion_input()
        del missing["prompt_id"]
        cases = [
            ("unreadable stdin", expansion_input(), None, {"broken_stdin": True}),
            ("non-JSON input", b"{not json", None, None),
            ("missing field", missing, None, None),
            ("settings error", expansion_input(), self.env(run_lifetime_seconds="1"), None),
            ("missing key", expansion_input(), self.env(key=None), None),
            ("short key", expansion_input(), self.env(key=KEY_40), None),
            ("exception inside the module", expansion_input(), None,
             {"raise_in": ["prompt_expansion"]}),
            ("module cannot be imported", expansion_input(), None, {"block_import": True}),
        ]
        for label, payload, env, setup in cases:
            with self.subTest(stage=label):
                self.expand(payload, env, setup)
                self.assertEqual(self.pendings(), [])

    def test_unwritable_gate_folder(self):
        with open(self.folder, "w") as handle:
            handle.write("a file where the gate folder belongs")
        self.expand(expansion_input())
        with open(self.folder) as handle:
            self.assertEqual(handle.read(), "a file where the gate folder belongs")


class TestNeverExitZeroWithoutDecision(HookCase):
    def assert_decision_or_exit_2(self, proc):
        if proc.returncode == 2:
            self.assertTrue(proc.stderr.strip())
            return None
        self.assertEqual(proc.returncode, 0, proc.stderr)
        specific = json.loads(proc.stdout.decode("utf-8"))["hookSpecificOutput"]
        self.assertIn(specific["permissionDecision"], ("allow", "ask", "deny"))
        self.assertTrue(specific["permissionDecisionReason"])
        return specific["permissionDecision"]

    def test_forced_failure_at_each_stage(self):
        self.expand(expansion_input())
        stages = [
            ("reading stdin", {"broken_stdin": True}),
            ("importing the module", {"block_import": True}),
            ("the settings", {"raise_in": ["load_config"]}),
            ("reading the key", {"raise_in": ["key_is_usable"]}),
            ("deriving the gate key", {"raise_in": ["derive_gate_key"]}),
            ("reading a record", {"raise_in": ["read_record"]}),
            ("writing a ticket", {"raise_in": ["write_record"]}),
        ]
        for label, setup in stages:
            with self.subTest(stage=label):
                proc = self.run_hook(["pre-tool-use"], pre_input(START), setup=setup)
                self.assertEqual(self.assert_decision_or_exit_2(proc), "deny")
                self.assertEqual(self.tickets(), [])
        proc = self.run_hook(["pre-tool-use"], b"{broken", setup={})
        self.assertEqual(self.assert_decision_or_exit_2(proc), "deny")
        proc = self.run_hook(["pre-tool-use"], pre_input(START), setup={"broken_stdout": True})
        self.assertEqual(proc.returncode, 2)
        self.assertTrue(proc.stderr.strip())

    def test_no_argument_or_an_unknown_argument_takes_the_pre_tool_use_path(self):
        for args in ([], ["something-else"], ["prompt-expansion-x"]):
            with self.subTest(args=args):
                proc = self.run_hook(args, b"not json")
                self.assertEqual(self.assert_decision_or_exit_2(proc), "deny")
                proc = self.run_hook(args, pre_input(START, tool_use_id="toolu-%d" % len(args)))
                self.assertEqual(self.assert_decision_or_exit_2(proc), "ask")
                proc = self.run_hook(args, expansion_input())
                self.assertEqual(self.assert_decision_or_exit_2(proc), "deny")
        self.assertEqual(self.pendings(), [])


class TestRecordsAcrossInvocations(HookCase):
    def test_consumed_pending_authorization_copy_put_back(self):
        self.expand(expansion_input())
        path = self.pending_path()
        with open(path, "rb") as handle:
            saved = handle.read()
        self.assertEqual(self.decide(pre_input(START))[0], "allow")
        self.assertTrue(os.path.exists(path + ".used"))
        with open(path, "wb") as handle:
            handle.write(saved)
        self.assertEqual(self.decide(pre_input(START, tool_use_id=TOOL_USE_2))[0], "ask")
        self.server_gate().consume_ticket(START, TOOL_USE_2, None)
        self.assertTrue(os.path.exists(path))
        self.assertTrue(os.path.exists(path + ".used"))

    def test_pending_authorization_past_its_lifetime_asks(self):
        os.makedirs(self.folder)
        old = int(time.time()) - 3605
        put_record(self.folder, "pending", [SESSION_A, PROMPT_1], pending_body(SESSION_A, PROMPT_1, old))
        self.assertEqual(self.decide(pre_input(START))[0], "ask")
        put_record(self.folder, "pending", [SESSION_A, PROMPT_2], pending_body(SESSION_A, PROMPT_2, old))
        open(self.pending_path(prompt=PROMPT_2) + ".used", "w").close()
        self.assertEqual(self.decide(pre_input(START, prompt=PROMPT_2, tool_use_id=TOOL_USE_2))[0], "ask")

    def test_lifetime_lowered_then_raised_keeps_the_used_marker(self):
        os.makedirs(self.folder)
        # Consumed two hours ago: past the default lifetime, inside the bound of a day.
        old = int(time.time()) - 7200
        path = put_record(self.folder, "pending", [SESSION_A, PROMPT_1],
                          pending_body(SESSION_A, PROMPT_1, old))
        open(path + ".used", "w").close()
        self.assertEqual(self.decide(pre_input(START, tool_use_id="toolu-a"))[0], "ask")
        self.assertEqual(self.decide(pre_input(START, tool_use_id="toolu-b"),
                                     self.env(run_lifetime_seconds="60"))[0], "ask")
        self.assertTrue(os.path.exists(path + ".used"))
        self.assertEqual(self.decide(pre_input(START, tool_use_id="toolu-c"),
                                     self.env(run_lifetime_seconds="86400"))[0], "ask")
        self.assertTrue(os.path.exists(path))
        self.assertTrue(os.path.exists(path + ".used"))


class TestHooksJson(unittest.TestCase):
    def test_entries(self):
        with open(HOOKS_JSON_PATH, encoding="utf-8") as handle:
            hooks = json.load(handle)["hooks"]
        self.assertEqual(sorted(hooks), ["PreToolUse", "UserPromptExpansion"])
        pre, = hooks["PreToolUse"]
        self.assertEqual(pre["matcher"], "|".join([
            "mcp__plugin_llm-council_council__council_start",
            "mcp__plugin_llm-council_council__council_check",
            "mcp__plugin_llm-council_council__council_run"]))
        handler, = pre["hooks"]
        self.assertEqual(handler, {
            "type": "command",
            "command": "python3 -I \"${CLAUDE_PLUGIN_ROOT}/hooks/gate.py\" pre-tool-use",
            "timeout": 20,
            "onFailure": "block",
        })
        expansion, = hooks["UserPromptExpansion"]
        self.assertEqual(expansion["matcher"], "^llm-council:council$")
        handler, = expansion["hooks"]
        self.assertEqual(handler, {
            "type": "command",
            "command": "python3 -I \"${CLAUDE_PLUGIN_ROOT}/hooks/gate.py\" prompt-expansion",
            "timeout": 20,
        })


class TestGatedNamesAtTheServer(HookCase):
    def start_server(self, command=None):
        server = server_tests.Server(self, cwd=self.data, env=self.env(), command=command)
        self.addCleanup(server_tests.ServerTestCase._stop, server)
        server.initialize()
        return server

    def call(self, server, req_id, name, arguments=None, tool_use_id=None):
        params = {"name": name, "arguments": arguments or {}}
        if tool_use_id is not None:
            params["_meta"] = {"claudecode/toolUseId": tool_use_id, "progressToken": req_id}
        reply = server.request(req_id, "tools/call", params)
        result = reply["result"]
        return result["isError"], result["content"][0]["text"]

    def test_shipped_dispatch_refuses_every_gated_call(self):
        self.expand(expansion_input())
        self.assertEqual(self.decide(pre_input(START))[0], "allow")
        # The same dispatch served by the test launcher, with an empty script, so
        # no request can leave the process.
        script = os.path.join(self.data, "script.json")
        with open(script, "w", encoding="utf-8") as handle:
            handle.write("{}")
        requests = os.path.join(self.data, "requests.jsonl")
        server = self.start_server(launcher.command(script, requests, sys.executable))
        tools = server.request(1, "tools/list")["result"]["tools"]
        self.assertEqual({t["name"] for t in tools} & set(gate.GATED_TOOLS), set(gate.GATED_TOOLS))
        # The hook's ticket verifies at the server: accepted, then the real handler
        # refuses the missing package before any request.
        error, text = self.call(server, 2, START, tool_use_id=TOOL_USE_1)
        self.assertTrue(error)
        self.assertTrue(text.startswith("The context package must be a JSON object"), text)
        self.assertTrue(os.path.exists(os.path.join(
            self.folder, expected_name("ticket", [TOOL_USE_1]) + ".used")))
        self.assertEqual(self.call(server, 3, START, tool_use_id=TOOL_USE_1),
                         (True, gate.REFUSE_TICKET_USED))
        self.assertEqual(self.call(server, 4, START, tool_use_id=TOOL_USE_2),
                         (True, gate.REFUSE_NO_TICKET))
        self.assertEqual(self.call(server, 5, START), (True, gate.REFUSE_NO_TOOL_USE_ID))
        self.assertEqual(self.call(server, 6, CHECK, tool_use_id=TOOL_USE_2),
                         (True, gate.REFUSE_MALFORMED_CALL))
        self.assertEqual(self.call(server, 7, RUN, {"run_id": 9}, tool_use_id=TOOL_USE_2),
                         (True, gate.REFUSE_MALFORMED_CALL))
        self.assertEqual(server.close(), 0)
        self.assert_no_secret(server.stdout + server.stderr)
        with open(requests, encoding="utf-8") as handle:
            self.assertEqual(handle.read(), "")

    def test_stub_handler_runs_only_after_an_accepted_ticket(self):
        server = self.start_server([sys.executable, "-I", "-c", STUB_SERVER_DRIVER, SERVER_PATH])
        self.assertEqual(self.call(server, 2, START, tool_use_id=TOOL_USE_1),
                         (True, gate.REFUSE_NO_TICKET))
        self.expand(expansion_input())
        self.assertEqual(self.decide(pre_input(START))[0], "allow")
        self.assertEqual(self.call(server, 3, START, tool_use_id=TOOL_USE_1),
                         (False, "stub ran for " + SESSION_A))
        self.assertEqual(self.call(server, 4, START, tool_use_id=TOOL_USE_1),
                         (True, gate.REFUSE_TICKET_USED))
        self.assertEqual(server.close(), 0)

    def test_server_names_agree_with_the_gate(self):
        module = server_tests.load_server_module()
        self.assertEqual(tuple(module.GATED_TOOL_NAMES), tuple(gate.GATED_TOOLS))
        self.assertEqual(set(module.GATED_HANDLERS), set(gate.GATED_TOOLS))


class TestNearlyRightTagsAtTheHook(HookCase):
    def test_pending_authorization_with_a_nearly_right_tag_asks(self):
        body = pending_body(SESSION_A, PROMPT_1, int(time.time()))
        for index, (label, tag) in enumerate(wrong_tags(body)):
            put_record_with_tag(self.folder, "pending", [SESSION_A, PROMPT_1], body, tag)
            decision = self.decide(pre_input(START, tool_use_id="toolu_tag_%d" % index))
            self.assertEqual(decision, ("ask", gate.REASON_MODEL_STARTED), label)
            self.assertFalse(os.path.exists(self.pending_path() + ".used"), label)
        # The same body with its right tag is a typed authorization.
        put_record_with_tag(self.folder, "pending", [SESSION_A, PROMPT_1], body, right_tag(body))
        self.assertEqual(self.decide(pre_input(START, tool_use_id=TOOL_USE_2))[0], "allow")

    def test_run_record_with_a_nearly_right_tag_is_denied(self):
        body = run_body(RUN_1, SESSION_A, int(time.time()))
        for index, (label, tag) in enumerate(wrong_tags(body)):
            put_record_with_tag(self.folder, "run", [RUN_1], body, tag)
            decision, reason = self.decide(pre_input(CHECK, run_id=RUN_1,
                                                     tool_use_id="toolu_tag_%d" % index))
            self.assertEqual((decision, reason), ("deny", gate.REASON_UNKNOWN_RUN), label)
            self.assertEqual(self.tickets(), [], label)
        put_record_with_tag(self.folder, "run", [RUN_1], body, right_tag(body))
        self.assertEqual(self.decide(pre_input(CHECK, run_id=RUN_1))[0], "allow")


class TestPendingIdentityAtTheHook(HookCase):
    def test_pending_of_another_prompt_copied_to_the_asked_name_asks(self):
        self.expand(expansion_input(prompt=PROMPT_2))
        shutil.copyfile(self.pending_path(prompt=PROMPT_2), self.pending_path())
        self.assertEqual(self.decide(pre_input(START)), ("ask", gate.REASON_MODEL_STARTED))
        self.assertFalse(os.path.exists(self.pending_path() + ".used"))
        # The copied record was valid and unused for its own prompt.
        self.assertEqual(self.decide(pre_input(START, prompt=PROMPT_2, tool_use_id=TOOL_USE_2))[0],
                         "allow")

    def test_pending_of_another_session_copied_to_the_asked_name_asks(self):
        # Same prompt id, other session: only the session id tells them apart.
        self.expand(expansion_input(session=SESSION_B))
        shutil.copyfile(self.pending_path(session=SESSION_B), self.pending_path())
        self.assertEqual(self.decide(pre_input(START)), ("ask", gate.REASON_MODEL_STARTED))
        self.assertFalse(os.path.exists(self.pending_path() + ".used"))
        self.assertEqual(self.decide(pre_input(START, session=SESSION_B, tool_use_id=TOOL_USE_2))[0],
                         "allow")


class TestNonRegularRecordNamesAtTheHook(HookCase):
    FORMS = ("fifo", "directory", "symbolic link")

    def setUp(self):
        super().setUp()
        os.makedirs(self.folder)
        self.outside = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.outside, True)

    def place(self, form, kind, ids, body):
        path = os.path.join(self.folder, expected_name(kind, ids))
        if form == "fifo":
            os.mkfifo(path, 0o600)
        elif form == "directory":
            os.mkdir(path)
        else:
            os.symlink(put_record(self.outside, kind, ids, body), path)
        return path

    def quick_decision(self, payload):
        # A hook that blocks on a record name fails here after 10 seconds.
        return self.decide(payload, timeout=10)

    def test_pending_name(self):
        for index, form in enumerate(self.FORMS):
            prompt = "prompt-form-%d" % index
            path = self.place(form, "pending", [SESSION_A, prompt],
                              pending_body(SESSION_A, prompt, int(time.time())))
            decision, _ = self.quick_decision(pre_input(START, prompt=prompt,
                                                        tool_use_id="toolu_form_%d" % index))
            self.assertIn(decision, ("ask", "deny"), form)
            self.assertFalse(os.path.lexists(path + ".used"), form)
        self.assertEqual(len(os.listdir(self.outside)), 1)

    def test_run_name(self):
        for index, form in enumerate(self.FORMS):
            run_id = "20261126T120000Z-%016x" % index
            self.place(form, "run", [run_id], run_body(run_id, SESSION_A, int(time.time())))
            decision, _ = self.quick_decision(pre_input(CHECK, run_id=run_id,
                                                        tool_use_id="toolu_form_%d" % index))
            self.assertEqual(decision, "deny", form)
            self.assertEqual(self.tickets(), [], form)

    def test_ticket_name(self):
        for index, form in enumerate(self.FORMS):
            tool_use_id = "toolu_form_%d" % index
            self.place(form, "ticket", [tool_use_id],
                       ticket_body(tool_use_id, START, SESSION_A, int(time.time())))
            decision, _ = self.quick_decision(pre_input(START, tool_use_id=tool_use_id))
            self.assertIn(decision, ("ask", "deny"), form)


class TestLinkedGateFolderAtTheHook(HookCase):
    def test_a_gate_folder_that_is_a_link_is_refused_and_not_followed(self):
        outside = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, outside, True)
        os.chmod(outside, 0o755)
        open(os.path.join(outside, "keep.txt"), "w").close()
        # A valid run record of this session: followed, it would allow the check.
        put_record(outside, "run", [RUN_1], run_body(RUN_1, SESSION_A, int(time.time())))
        before = sorted(os.listdir(outside))
        os.symlink(outside, self.folder)
        self.assertEqual(self.decide(pre_input(CHECK, run_id=RUN_1))[0], "deny")
        self.assertEqual(self.decide(pre_input(START, tool_use_id=TOOL_USE_2))[0], "deny")
        self.expand(expansion_input())
        self.assertEqual(stat.S_IMODE(os.stat(outside).st_mode), 0o755)
        self.assertEqual(sorted(os.listdir(outside)), before)
        self.assertTrue(os.path.islink(self.folder))



class TestRunIdFormAtTheHook(HookCase):
    def test_run_id_of_another_form_is_malformed_before_any_file_is_read(self):
        forms = ("run-1", RUN_1 + "\n", RUN_1.upper(), "../" + RUN_1, RUN_1 + "0", "")
        for number, run_id in enumerate(forms):
            for tool in (CHECK, RUN):
                payload = pre_input(tool, run_id=run_id, tool_use_id="toolu_form_%d" % number)
                self.assertEqual(self.decide(payload), ("deny", gate.REASON_MALFORMED), run_id)
        self.assertFalse(os.path.exists(self.folder))


if __name__ == "__main__":
    unittest.main()
