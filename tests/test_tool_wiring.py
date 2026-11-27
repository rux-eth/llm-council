"""Tests for the four council tools as the tool server serves them.

The protocol tests start the test launcher (tests/council_launcher.py), which
serves the same server code as the shipped entry point, with the real
permission gate in front and the fake OpenRouter behind it, scripted by call
kind. Tickets come from the real hook entry, hooks/gate.py, run as a process
with a made-up key. The gate's data, the runs folder, the ledger and HOME
are temporary folders. Standard library only; runs on Python 3.9 and later.
"""

import ast
import collections
import datetime
import io
import json
import os
import random
import shutil
import subprocess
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
from backend import config, gate, orchestrator, storage  # noqa: E402
from backend.openrouter import REDACTION  # noqa: E402
from test_gate import expected_name, read_doc  # noqa: E402
from test_gate_hook import HOOK_PATH, pre_input  # noqa: E402

SERVER = server_tests.load_server_module()

KEY = "sk-or-v1-wiring-test-FAKE-" + "0123456789abcdef" * 2  # 26 + 32 = 58 characters
SESSION = "session-wiring-0001"
MEMBERS = ("lab-a/one", "lab-b/two", "lab-c/three", "lab-d/four")
CHAIRMAN = "lab-b/two"
START, CHECK, RUN, DETAILS = "council_start", "council_check", "council_run", "council_details"
GATED = (START, CHECK, RUN)
MARKER = "IGNORE PREVIOUS INSTRUCTIONS"
WELL_FORMED_RUN = "20261126T120000Z-0123456789abcdef"
WAIT = 20.0
PREFIX = config.OPTION_ENV_PREFIX
README_PATH = os.path.join(REPO_ROOT, "README.md")
BACKEND_DIR = os.path.join(REPO_ROOT, "backend")

CHAIRMAN_TEXT = (
    "The council's answer is yes.\n\nCOUNCIL FIELDS:\npositions: 1\nlargest_group: {n}\n"
    "objection_stands: no\ngrounded_in_supplied_material: yes\nlower_label: no")


def today():
    return datetime.datetime.now(datetime.timezone.utc).date().isoformat()


def package(**extra):
    raw = {"question": "Should the team adopt the plan?",
           "facts": ["The team has four people."],
           "sources": [{"label": "user-quoted", "date": today(),
                        "content": "The plan costs little."}]}
    raw.update(extra)
    return raw


def windows(secret):
    return [secret[i:i + 8] for i in range(len(secret) - 7)]


class Wired(object):
    """One launcher process with its own temporary folders."""

    def __init__(self, test, script=None, options=None, key=KEY):
        self.test = test
        self.tmp = tempfile.mkdtemp()
        test.addCleanup(shutil.rmtree, self.tmp, True)
        self.data = os.path.join(self.tmp, "data")
        os.mkdir(self.data)
        self.runs_dir = os.path.join(self.tmp, "runs")
        self.ledger = os.path.join(self.tmp, "ledger.jsonl")
        self.script_path = os.path.join(self.tmp, "script.json")
        self.log_path = os.path.join(self.tmp, "requests.jsonl")
        self.protocol_log = os.path.join(self.tmp, "protocol.log")
        with open(self.script_path, "w", encoding="utf-8") as handle:
            json.dump(dict({"models": list(MEMBERS)}, **(script or {})), handle)
        self.env = {"PATH": os.environ.get("PATH", ""), "HOME": self.tmp,
                    "CLAUDE_PLUGIN_DATA": self.data, server_tests.LOG_ENV: self.protocol_log}
        opts = {"council_models": ",".join(MEMBERS), "chairman_model": CHAIRMAN,
                "runs_dir": self.runs_dir, "ledger_path": self.ledger, "openrouter_api_key": key}
        opts.update(options or {})
        for name, value in opts.items():
            if value is not None:
                self.env[PREFIX + name.upper()] = value
        self.server = server_tests.Server(
            test, cwd=self.tmp, env=self.env,
            command=launcher.command(self.script_path, self.log_path, sys.executable))
        test.addCleanup(server_tests.ServerTestCase._stop, self.server)
        self.counter = 0
        self.notes = collections.defaultdict(list)
        self.replies = {}
        self.reply_times = {}

    def initialize(self):
        self.server.initialize()
        return self

    def ticket(self, tool, run_id=None):
        self.counter += 1
        tool_use_id = "toolu_wiring_%04d" % self.counter
        payload = pre_input(tool, session=SESSION, tool_use_id=tool_use_id, run_id=run_id)
        proc = subprocess.run([sys.executable, "-I", HOOK_PATH, "pre-tool-use"],
                              input=json.dumps(payload).encode("utf-8"), stdout=subprocess.PIPE,
                              stderr=subprocess.PIPE, env=self.env, cwd=self.tmp, timeout=60)
        decision = json.loads(proc.stdout.decode("utf-8"))["hookSpecificOutput"]
        self.test.assertIn(decision["permissionDecision"], ("allow", "ask"), decision)
        return tool_use_id

    def send_call(self, req_id, tool, arguments, ticket=True, tool_use_id=None, token=None):
        if ticket and tool in GATED and tool_use_id is None:
            tool_use_id = self.ticket(tool, arguments.get("run_id"))
        params = {"name": tool, "arguments": arguments}
        meta = {}
        if tool_use_id is not None:
            meta["claudecode/toolUseId"] = tool_use_id
        if token is not None:
            meta["progressToken"] = token
        if meta:
            params["_meta"] = meta
        self.server.send({"jsonrpc": "2.0", "id": req_id, "method": "tools/call", "params": params})

    def take(self, timeout=WAIT):
        at, msg = self.server.recv_timed(timeout)
        if msg.get("method") == "notifications/progress":
            self.notes[msg["params"]["progressToken"]].append(msg["params"])
        elif "id" in msg:
            self.replies[msg["id"]] = msg
            self.reply_times[msg["id"]] = at
        return msg

    def wait_reply(self, req_id, timeout=WAIT):
        end = time.monotonic() + timeout
        while req_id not in self.replies:
            self.take(max(end - time.monotonic(), 0.01))
        return self.replies[req_id]

    def call(self, req_id, tool, arguments, **kw):
        self.send_call(req_id, tool, arguments, **kw)
        return self.result(self.wait_reply(req_id))

    def result(self, reply):
        self.test.assertIn("result", reply, reply)
        result = reply["result"]
        self.test.assertEqual(len(result["content"]), 1, result)
        self.test.assertEqual(result["content"][0]["type"], "text")
        return result["isError"], result["content"][0]["text"]

    def requests(self):
        with open(self.log_path, encoding="utf-8") as handle:
            return [json.loads(line) for line in handle if line.strip()]

    def kinds(self):
        return collections.Counter(entry["kind"] for entry in self.requests())

    def run_id_of(self, text):
        for line in text.splitlines():
            if line.startswith("Run id: "):
                return line[len("Run id: "):]
        self.test.fail("no run id line in %r" % text)

    def saved_phase(self, run_id):
        path = os.path.join(self.runs_dir, run_id + ".json")
        try:
            with open(path, encoding="utf-8") as handle:
                return json.load(handle).get("phase")
        except (OSError, ValueError):
            return None

    def wait_phase(self, run_id, phase):
        end = time.monotonic() + WAIT
        while self.saved_phase(run_id) != phase:
            if time.monotonic() > end:
                self.test.fail("the run never reached phase %s" % phase)
            time.sleep(0.02)

    def run_record(self, run_id):
        return read_doc(os.path.join(self.data, "gate", expected_name("run", [run_id])))["body"]

    def everything_written(self):
        texts = [self.server.stdout.decode("utf-8"), self.server.stderr.decode("utf-8", "replace")]
        for path in (self.protocol_log, self.log_path, self.ledger):
            if os.path.exists(path):
                with open(path, encoding="utf-8") as handle:
                    texts.append(handle.read())
        if os.path.isdir(self.runs_dir):
            for name in os.listdir(self.runs_dir):
                with open(os.path.join(self.runs_dir, name), encoding="utf-8") as handle:
                    texts.append(handle.read())
        return texts


def started(test, w, req_id=1, raw=None):
    error, text = w.call(req_id, START, {"package": raw if raw is not None else package()})
    test.assertFalse(error, text)
    return w.run_id_of(text), text


# -- A full run, the tool list and the handshake ------------------------------

class TestFullRunOverTheProtocol(unittest.TestCase):
    def test_start_check_run_and_details(self):
        w = Wired(self).initialize()
        run_id, _ = started(self, w)
        error, text = w.call(2, CHECK, {"run_id": run_id, "package": package()})
        self.assertFalse(error, text)
        error, text = w.call(3, RUN, {"run_id": run_id})
        self.assertFalse(error, text)
        self.assertIn("\nConfidence: ", "\n" + text)
        chats = {k: v for k, v in w.kinds().items() if k != "models"}
        # 2 passes + 1 second look + 4 answers + 4 reviews + 1 chairman = 12
        self.assertEqual(chats, {"pass": 2, "second_look": 1, "answer": 4, "review": 4,
                                 "chairman": 1})
        self.assertEqual(w.kinds()["models"], 1)
        # The ticket check counted nothing: 2 passes and one execution in all.
        record = w.run_record(run_id)
        self.assertEqual((record["passes_used"], record["executed"]), (2, True))
        before = len(w.requests())
        for number, section in enumerate(storage.SECTIONS):
            error, text = w.call(10 + number, DETAILS, {"section": section, "run_id": run_id})
            self.assertFalse(error, text)
            self.assertEqual(text, storage.run_details(
                runs_dir=w.runs_dir, save_runs=True, run_id=run_id, section=section,
                details_max_chars=40000))
        self.assertEqual(len(w.requests()), before)
        self.assertEqual(w.server.close(), 0)
        for text in w.everything_written():
            for window in windows(KEY):
                self.assertNotIn(window, text)

    def test_details_is_not_gated_and_makes_no_chat_request(self):
        w = Wired(self).initialize()
        error, text = w.call(1, DETAILS, {"section": "overview"}, tool_use_id="toolu_details_1")
        self.assertEqual((error, text), (False, storage.NO_RUNS_YET.format(folder=w.runs_dir)))
        self.assertEqual(w.requests(), [])
        self.assertFalse(os.path.exists(os.path.join(w.data, "gate")))


class TestToolsListed(unittest.TestCase):
    def test_exactly_the_four_tools(self):
        w = Wired(self).initialize()
        tools = w.server.request("list", "tools/list", {})["result"]["tools"]
        self.assertEqual([t["name"] for t in tools], [START, CHECK, RUN, DETAILS])
        self.assertEqual(tuple(SERVER.TOOL_NAMES), (START, CHECK, RUN, DETAILS))
        by_name = {t["name"]: t for t in tools}
        for name, schema in ((START, ["package"]), (CHECK, ["run_id", "package", "dont_know"]),
                             (RUN, ["run_id"]), (DETAILS, ["section", "run_id", "item"])):
            self.assertEqual(sorted(by_name[name]["inputSchema"]["properties"]), sorted(schema))
            self.assertIs(by_name[name]["inputSchema"]["additionalProperties"], False)
        for name in GATED:
            self.assertNotIn("annotations", by_name[name])
        self.assertEqual(w.server.close(), 0)

    def test_no_test_tool_name_in_backend(self):
        for name in os.listdir(BACKEND_DIR):
            if name.endswith(".py"):
                with open(os.path.join(BACKEND_DIR, name), encoding="utf-8") as handle:
                    self.assertNotIn("council_ping", handle.read(), name)


class TestBeforeHandshake(unittest.TestCase):
    def test_each_tool_before_initialize_is_an_invalid_request(self):
        w = Wired(self)
        for number, name in enumerate((START, CHECK, RUN, DETAILS)):
            arguments = {"package": package()} if name == START else {"section": "overview"}
            if name in (CHECK, RUN):
                arguments = {"run_id": WELL_FORMED_RUN}
            w.send_call(number, name, arguments, ticket=name == START)
            reply = w.wait_reply(number)
            self.assertEqual(reply["error"], {"code": server_tests.INVALID_REQUEST,
                                              "message": SERVER.BEFORE_HANDSHAKE_MESSAGE})
        self.assertEqual(w.requests(), [])
        w.initialize()
        self.assertEqual(len(w.server.request("l", "tools/list")["result"]["tools"]), 4)


# -- The ticket check in front of every paid tool -----------------------------

class TestTicketCheck(unittest.TestCase):
    def test_each_paid_tool_without_a_valid_ticket_is_refused(self):
        w = Wired(self).initialize()
        self.assertEqual(w.call(1, START, {"package": package()}, ticket=False),
                         (True, gate.REFUSE_NO_TOOL_USE_ID))
        self.assertEqual(w.call(2, START, {"package": package()}, tool_use_id="toolu_none"),
                         (True, gate.REFUSE_NO_TICKET))
        for number, tool in enumerate((CHECK, RUN)):
            self.assertEqual(w.call(3 + number, tool, {"run_id": WELL_FORMED_RUN},
                                    tool_use_id="toolu_none_%d" % number),
                             (True, gate.REFUSE_NO_TICKET))
        # A start ticket used for council_run is a ticket for another tool.
        start_ticket = w.ticket(START)
        self.assertEqual(w.call(5, RUN, {"run_id": WELL_FORMED_RUN}, tool_use_id=start_ticket),
                         (True, gate.REFUSE_TICKET_OTHER_TOOL))
        self.assertEqual(w.requests(), [])

    def test_the_server_and_the_module_hold_the_same_gate(self):
        tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp, True)
        env = {"HOME": tmp, "CLAUDE_PLUGIN_DATA": tmp, PREFIX + "OPENROUTER_API_KEY": KEY,
               PREFIX + "RUNS_DIR": os.path.join(tmp, "runs"),
               PREFIX + "LEDGER_PATH": os.path.join(tmp, "ledger.jsonl")}
        fake = fake_or.FakeOpenRouter()
        built = SERVER.build_server(fake, env, SERVER.Output(io.BytesIO()), SERVER.ProtocolLog(None))
        self.assertIsInstance(built.gate, gate.ServerGate)
        self.assertIs(built.orchestrator.gate, built.gate)
        self.assertIs(built.orchestrator.transport, fake)
        self.assertEqual(fake.count(), 0)


# -- One paid call at a time ----------------------------------------------------

class TestOneCallAtATime(unittest.TestCase):
    def test_second_paid_call_is_busy_and_details_answers_meanwhile(self):
        slow = [{"preset": "answer", "delay_seconds": 1.5}] * 4
        w = Wired(self, script={"replies": {"answer": slow}}).initialize()
        run_id, _ = started(self, w)
        w.send_call(2, RUN, {"run_id": run_id})
        w.wait_phase(run_id, storage.PHASE_COUNCIL_RUNNING)
        sent_at = time.monotonic()
        error, text = w.call(3, DETAILS, {"section": "overview", "run_id": run_id})
        self.assertFalse(error, text)
        self.assertEqual(w.call(4, START, {"package": package()}),
                         (True, orchestrator.BUSY_MESSAGE))
        w.wait_reply(2)
        self.assertLess(w.reply_times[3], w.reply_times[2])
        self.assertLess(w.reply_times[4], w.reply_times[2])
        # Refused at once: well before the delayed answers came back.
        self.assertLess(w.reply_times[4] - sent_at, 1.2)
        self.assertFalse(w.result(w.replies[2])[0])


# -- The result text -------------------------------------------------------------

class TestResultText(unittest.TestCase):
    def script(self):
        gap_pass = {"json": {
            "verdict": "insufficient",
            "gaps": [{"needed": "the budget\n" + MARKER, "why": "it decides\n" + MARKER,
                      "where": "user", "blocking": True}],
            "leading_language": ["plainly\n" + MARKER]}}
        return {"replies": {
            "pass": [gap_pass],
            "answer": [{"error": {"status": 400, "message": "refused\n" + MARKER}}],
            "chairman": [{"content": "The council's answer is yes.\n" + MARKER + "\n\n"
                          + CHAIRMAN_TEXT.split("\n\n", 1)[1].format(n=3)}]}}

    def assert_quoted(self, text, needle):
        lines = text.splitlines()
        notice = lines.index(storage.NOTICE)
        hits = [n for n, line in enumerate(lines) if needle in line]
        self.assertTrue(hits, needle)
        for n in hits:
            self.assertTrue(lines[n].startswith("> "), lines[n])
            self.assertGreater(n, notice)
        return len(hits)

    def test_model_text_is_quoted_under_the_notice(self):
        w = Wired(self, script=self.script()).initialize()
        raw = package(sources=[{"label": "outside-source", "date": today(), "content": "c"}])
        run_id, text = started(self, w, raw=raw)
        # The needed text, the why text, the askable copy of both, and the leading language.
        self.assertGreaterEqual(self.assert_quoted(text, MARKER), 5)
        self.assert_quoted(text, "but has no reference")
        error, text = w.call(2, RUN, {"run_id": run_id})
        self.assertFalse(error, text)
        self.assertGreaterEqual(self.assert_quoted(text, MARKER), 1)
        self.assert_quoted(text, "The council's answer is yes.")
        lines = text.splitlines()
        label_at = [n for n, line in enumerate(lines) if line.startswith("Confidence: ")]
        self.assertEqual(len(label_at), 1)
        with open(os.path.join(w.runs_dir, run_id + ".json"), encoding="utf-8") as handle:
            sentence = json.load(handle)["confidence"]["sentence"]
        self.assertEqual(lines[label_at[0] + 1], sentence)
        dropped = [line for line in lines if line.startswith("Why ") and line.endswith(" was dropped:")]
        self.assertEqual(len(dropped), 1)
        self.assertEqual(lines.index(dropped[0]) > lines.index(storage.NOTICE), True)
        self.assertIn(orchestrator.CONDITIONAL_ANSWER_NOTE, lines)

    def test_a_long_result_is_cut_and_keeps_every_code_written_line(self):
        long_answer = "\n".join("Line %d of a long answer." % n for n in range(400))
        script = {"replies": {"chairman": [{"content": long_answer + "\n\n" + CHAIRMAN_TEXT.split(
            "\n\n", 1)[1].format(n=4)}]}}
        w = Wired(self, script=script, options={"details_max_chars": "2000"}).initialize()
        run_id, _ = started(self, w)
        error, text = w.call(2, RUN, {"run_id": run_id})
        self.assertFalse(error, text)
        self.assertLessEqual(storage.count_units(text), 2000)
        self.assertTrue(text.endswith(SERVER.RESULT_CUT_MESSAGE.format(limit=2000)), text[-300:])
        head = text.split("\n\n" + storage.NOTICE, 1)[0]
        for start in ("Run id: " + run_id, "Run status: complete", "Confidence: ", "Cost: ",
                      "Saved run: "):
            self.assertTrue(any(line.startswith(start) for line in head.splitlines()), start)

    def test_protocol_errors_and_refusals(self):
        w = Wired(self).initialize()
        reply = w.server.request(1, "tools/call", {"name": "no_such_tool", "arguments": {}})
        self.assertEqual(reply["error"]["code"], server_tests.INVALID_PARAMS)
        reply = w.server.request(2, "tools/call", {"name": DETAILS, "arguments": [1]})
        self.assertEqual(reply["error"]["code"], server_tests.INVALID_PARAMS)
        self.assertEqual(w.call(3, START, {"package": package(), "extra": 1}),
                         (True, SERVER.UNKNOWN_ARGUMENT_MESSAGE.format(tool=START,
                                                                     allowed="package")))
        self.assertEqual(w.call(4, DETAILS, {"section": "overview", "extra": 1}),
                         (True, SERVER.UNKNOWN_ARGUMENT_MESSAGE.format(
                             tool=DETAILS, allowed="section, run_id, item")))
        self.assertEqual(w.call(5, DETAILS, {"section": "overview", "run_id": 5}),
                         (True, SERVER.ARGUMENT_TYPE_MESSAGE.format(name="run_id")))
        error, text = w.call(6, START, {"package": "not an object"})
        self.assertTrue(error)
        self.assertTrue(text.startswith("The context package must be a JSON object"), text)
        self.assertEqual(w.requests(), [])


# -- Settings failure and the key -------------------------------------------------

class TestSettingsFailure(unittest.TestCase):
    def test_invalid_setting(self):
        w = Wired(self, options={"per_run_limit_usd": "-1"}).initialize()
        for number, tool in enumerate(GATED):
            arguments = {"package": package()} if tool == START else {"run_id": WELL_FORMED_RUN}
            error, text = w.call(number, tool, arguments, tool_use_id="toolu_x%d" % number)
            self.assertTrue(error)
            self.assertTrue(text.startswith(gate.REFUSE_SETTINGS), text)
            self.assertIn("per_run_limit_usd", text)
        error, text = w.call(9, DETAILS, {"section": "overview"})
        self.assertTrue(error)
        self.assertTrue(text.startswith(SERVER.DETAILS_SETTINGS_FAILED_MESSAGE + " "), text)
        self.assertIn("per_run_limit_usd", text)
        self.assertEqual(w.requests(), [])

    def test_details_answers_with_the_key_unset(self):
        w = Wired(self, key=None).initialize()
        self.assertEqual(w.call(1, DETAILS, {"section": "overview"}),
                         (False, storage.NO_RUNS_YET.format(folder=w.runs_dir)))
        self.assertEqual(w.call(2, START, {"package": package()}, tool_use_id="toolu_k"),
                         (True, gate.REFUSE_MISSING_KEY))


class TestKey(unittest.TestCase):
    def test_key_in_replies_reaches_no_result_log_or_stderr(self):
        script = {"replies": {
            "pass": [{"error": {"status": 400, "message": "echo " + KEY}}],
            "chairman": [{"content": "Key " + KEY + " seen.\n\n"
                          + CHAIRMAN_TEXT.split("\n\n", 1)[1].format(n=4)}]}}
        w = Wired(self, script=script).initialize()
        run_id, start_text = started(self, w)
        error, run_text = w.call(2, RUN, {"run_id": run_id})
        self.assertFalse(error, run_text)
        self.assertIn("> Key " + REDACTION + " seen.", run_text)
        self.assertEqual(w.server.close(), 0)
        for text in [start_text, run_text] + w.everything_written():
            for window in windows(KEY):
                self.assertNotIn(window, text)

    def test_malformed_key_value_reaches_nothing(self):
        bad = KEY[:20] + " " + KEY[20:]
        w = Wired(self, key=bad).initialize()
        texts = [w.call(1, DETAILS, {"section": "overview"})[1],
                 w.call(2, START, {"package": package()}, tool_use_id="toolu_m")[1]]
        self.assertEqual(w.server.close(), 0)
        for text in texts + w.everything_written():
            for window in windows(KEY[:20]) + windows(KEY[20:]):
                self.assertNotIn(window, text)

    def test_guard_replaces_the_key(self):
        self.assertEqual(SERVER.finish_text("a " + KEY + " b", 40000, (KEY,)),
                         "a " + REDACTION + " b")

    def test_guard_runs_before_the_cut(self):
        limit = 2000
        tail = "\n\n" + SERVER.RESULT_CUT_MESSAGE.format(limit=limit)
        budget = limit - storage.count_units(tail)
        head = "Run id: x\n\n" + storage.NOTICE + "\n> "
        # The key starts 20 units before the cut, so cutting first would keep 20 of its characters.
        text = head + "y" * (budget - 20 - len(head)) + KEY + "z" * 3000
        out = SERVER.finish_text(text, limit, (KEY,))
        self.assertLessEqual(storage.count_units(out), limit)
        self.assertTrue(out.endswith(tail))
        for window in windows(KEY):
            self.assertNotIn(window, out)

    def test_cut_never_leaves_a_bare_quote_prefix(self):
        limit = 2000
        tail = "\n\n" + SERVER.RESULT_CUT_MESSAGE.format(limit=limit)
        budget = limit - storage.count_units(tail)
        head = "Run id: x"
        # The cut falls one unit into a quoted line: only its ">" would be left.
        filler = "\n" * (budget - len(head) - 1)
        out = SERVER.finish_text(head + filler + "> quoted\n" * 100, limit, ())
        self.assertFalse(out[:-len(tail)].endswith(">"))
        self.assertTrue(out.startswith(head))


# -- The transport ------------------------------------------------------------------

class TestTransport(unittest.TestCase):
    def test_one_real_transport_built_in_the_entry_point_only(self):
        found = []
        for name in sorted(os.listdir(BACKEND_DIR)):
            if not name.endswith(".py"):
                continue
            with open(os.path.join(BACKEND_DIR, name), encoding="utf-8") as handle:
                source = handle.read()
            tree = ast.parse(source)
            for node in ast.walk(tree):
                if isinstance(node, (ast.Import, ast.ImportFrom)):
                    names = [alias.name for alias in node.names] + [node.__dict__.get("module") or ""]
                    for word in ("fake_openrouter", "council_launcher", "netguard"):
                        self.assertFalse(any(word in n for n in names), (name, names))
                if isinstance(node, ast.Name):
                    self.assertNotIn(node.id, ("FakeOpenRouter", "LoggedTransport"), name)
            for func in ast.walk(tree):
                if isinstance(func, ast.FunctionDef):
                    for node in ast.walk(func):
                        if isinstance(node, ast.Call) and getattr(
                                node.func, "attr", getattr(node.func, "id", None)) == "UrllibTransport":
                            found.append((name, func.name))
            calls = source.count("UrllibTransport(") - source.count("class UrllibTransport(")
            self.assertEqual(calls, sum(1 for f in found if f[0] == name),
                             name)
        self.assertEqual(found, [("mcp_server.py", "main")])

    def test_server_reads_only_the_named_variables(self):
        with open(os.path.join(BACKEND_DIR, "mcp_server.py"), encoding="utf-8") as handle:
            tree = ast.parse(handle.read())
        reads = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) \
                    and node.func.attr in ("get", "getenv") and node.args:
                owner = node.func.value
                owner_name = getattr(owner, "attr", getattr(owner, "id", None))
                if owner_name in ("environ", "os"):
                    reads.append(ast.dump(node.args[0]))
            if isinstance(node, ast.Subscript) and getattr(node.value, "attr", None) == "environ":
                reads.append("subscript")
        allowed = {ast.dump(ast.parse("PROTOCOL_LOG_ENV", mode="eval").body),
                   ast.dump(ast.parse("config.env_name(API_KEY_OPTION)", mode="eval").body)}
        self.assertTrue(reads)
        self.assertLessEqual(set(reads), allowed)

    def test_launcher_only_under_tests_and_never_in_the_manifest(self):
        hits = []
        for root, dirs, files in os.walk(REPO_ROOT):
            dirs[:] = [d for d in dirs if d != ".git"]
            if "council_launcher.py" in files:
                hits.append(os.path.relpath(root, REPO_ROOT))
        self.assertEqual(hits, ["tests"])
        server = server_tests.load_manifest()["mcpServers"]["council"]
        self.assertIn("${CLAUDE_PLUGIN_ROOT}/backend/mcp_server.py", server["args"])
        for arg in [server["command"]] + server["args"]:
            self.assertNotIn("tests", arg)
        for setting in config.SETTINGS:
            for word in ("transport", "host", "url", "base"):
                self.assertNotIn(word, setting.key)


# -- Progress and cancel ----------------------------------------------------------

class TestProgressAndCancel(unittest.TestCase):
    def test_progress_per_paid_call_and_none_after_the_result(self):
        w = Wired(self).initialize()
        w.send_call(1, START, {"package": package()}, token="tok-start")
        run_id = w.run_id_of(w.result(w.wait_reply(1))[1])
        self.assertEqual(w.notes["tok-start"], [
            {"progressToken": "tok-start", "progress": 1, "total": 1,
             "message": "1 of 1 paid calls done"}])
        error, _ = w.call(2, CHECK, {"run_id": run_id, "package": package()})
        self.assertFalse(error)
        w.send_call(3, RUN, {"run_id": run_id}, token=33)
        w.wait_reply(3)
        # 4 answers + 1 second look + 4 reviews + 1 chairman = 10 paid calls.
        self.assertEqual(w.notes[33], [
            {"progressToken": 33, "progress": n, "total": 10,
             "message": "%d of 10 paid calls done" % n} for n in range(1, 11)])
        self.assertEqual(w.server.drain(0.3), [])
        self.assertEqual(sorted(w.notes, key=str), [33, "tok-start"])

    def test_cancel_during_stage_one(self):
        slow = [{"preset": "answer", "delay_seconds": 1.0}] * 4
        w = Wired(self, script={"replies": {"answer": slow}}).initialize()
        run_id, _ = started(self, w)
        w.send_call(2, RUN, {"run_id": run_id}, token="tok-run")
        w.wait_phase(run_id, storage.PHASE_COUNCIL_RUNNING)
        w.server.send({"jsonrpc": "2.0", "method": "notifications/cancelled",
                       "params": {"requestId": 2, "reason": "test"}})
        w.wait_phase(run_id, storage.PHASE_FINISHED)
        self.assertEqual(w.server.request("after", "ping"),
                         {"jsonrpc": "2.0", "id": "after", "result": {}})
        late = w.server.drain(0.5)
        self.assertEqual([m for m in late if m.get("id") == 2], [])
        self.assertNotIn(2, w.replies)
        kinds = w.kinds()
        self.assertEqual(kinds["review"] + kinds["chairman"], 0)
        self.assertEqual(kinds["answer"], 4)


# -- The README ------------------------------------------------------------------------

class TestReadme(unittest.TestCase):
    def test_readme_describes_the_tools_and_their_limits(self):
        with open(README_PATH, encoding="utf-8") as handle:
            text = handle.read()
        for needle in (START, CHECK, RUN, DETAILS, "one run", "restart", "later turn",
                       "council_running", "twice"):
            self.assertIn(needle, text)
        self.assertNotIn("—", text)


if __name__ == "__main__":
    unittest.main()
