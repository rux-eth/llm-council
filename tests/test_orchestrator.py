"""Tests for backend/orchestrator.py, the module that composes a council run.

Every test runs in process: the fake in tests/fake_openrouter.py is the only
transport, the gate is a fake, the clock and both random sources are
injected, and the ledger and the runs folder live in a temporary folder.
Expected sentences are the module's named constants filled by hand; expected
counts and money figures are written out with their arithmetic.
"""

import ast
import collections
import datetime
import decimal
import json
import os
import random
import re
import shutil
import sys
import tempfile
import threading
import unittest
from unittest import mock

TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(TESTS_DIR)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)
if TESTS_DIR not in sys.path:
    sys.path.insert(0, TESTS_DIR)

import netguard  # noqa: E402,F401
import fake_openrouter as fake_or  # noqa: E402
from backend import checker, config, costs, council, openrouter, orchestrator, package, storage  # noqa: E402
from backend import confidence  # noqa: E402
from backend import gate as gate_module  # noqa: E402

UTC = datetime.timezone.utc
NOW = datetime.datetime(2026, 11, 25, 12, 0, 0, tzinfo=UTC)
KEY = "sk-or-v1-synthetic0test0key0" + "0123456789abcdef" * 3
MEMBERS = ("lab-a/one", "lab-b/two", "lab-c/three", "lab-d/four")
# As at the shipped defaults, the chairman is one of the members and the
# checker is the chairman's model, set here by hand.
CHAIRMAN = "lab-b/two"
WAIT_SECONDS = 10
PREFIX = config.OPTION_ENV_PREFIX
ORCHESTRATOR_PATH = os.path.join(REPO_ROOT, "backend", "orchestrator.py")
SERVER_PATH = os.path.join(REPO_ROOT, "backend", "mcp_server.py")
README_PATH = os.path.join(REPO_ROOT, "README.md")
MANIFEST_PATH = os.path.join(REPO_ROOT, ".claude-plugin", "plugin.json")

USAGE = {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15, "cost": 0.001}
SUFFICIENT = {"verdict": "sufficient", "gaps": [], "leading_language": []}
TWO_GAPS = {
    "verdict": "insufficient",
    "gaps": [
        {"needed": "the team's budget", "why": "if it is small the answer is no, if large yes",
         "where": "user"},
        {"needed": "the deadline", "why": "if near the answer is no, if far yes",
         "where": "file"},
    ],
    "leading_language": ["obviously"],
}
GATE_REFUSAL = "The gate refused this synthetic call; approve the next one."

STAGE1_START = council.STAGE1_PROMPT.split("{", 1)[0]
STAGE2_START = council.STAGE2_PROMPT.split("{", 1)[0]
STAGE3_START = council.STAGE3_PROMPT.split("{", 1)[0]


def model_list(prompt_price="0", completion_price="0.000001"):
    return [{"id": m, "pricing": {"prompt": prompt_price, "completion": completion_price}}
            for m in MEMBERS]


class Clock(object):
    def __init__(self, now):
        self.now = now

    def __call__(self):
        return self.now

    def advance(self, seconds):
        self.now = self.now + datetime.timedelta(seconds=seconds)


class Responder(object):
    """Answers every chat request by its prompt, never by its model."""

    def __init__(self):
        self.lock = threading.Lock()
        self.log = []
        self.checker_replies = []
        self.fail = {}
        self.hooks = {}

    @staticmethod
    def classify(request):
        messages = request["messages"]
        if messages[0]["role"] == "system":
            if messages[0]["content"] == checker.CHECKER_SYSTEM_PROMPT:
                return "pass"
            if messages[0]["content"] == checker.SECOND_LOOK_SYSTEM_PROMPT:
                return "second_look"
            return "unknown"
        text = messages[-1]["content"]
        for kind, start in (("answer", STAGE1_START), ("review", STAGE2_START),
                            ("chairman", STAGE3_START)):
            if text.startswith(start):
                return kind
        return "unknown"

    def kinds(self):
        with self.lock:
            return collections.Counter(kind for kind, _ in self.log)

    def __call__(self, request):
        kind = self.classify(request)
        model = request["model"]
        with self.lock:
            self.log.append((kind, model))
            hook = self.hooks.get(kind)
            reply = self.fail.get((kind, model), self.fail.get((kind, None)))
            checker_reply = None
            if kind == "pass":
                checker_reply = self.checker_replies.pop(0) if self.checker_replies else SUFFICIENT
        if hook is not None:
            hook()
        if reply is not None:
            return reply
        if kind == "pass":
            if not isinstance(checker_reply, dict):
                return checker_reply
            return fake_or.chat_reply(json.dumps(checker_reply), usage=dict(USAGE))
        if kind == "second_look":
            return fake_or.chat_reply(json.dumps({"splits": []}), usage=dict(USAGE))
        text = request["messages"][-1]["content"]
        if kind == "answer":
            return fake_or.chat_reply(
                "Answer from %s.\nBottom line: yes.\nStrongest reason this could be wrong: "
                "none known.\nWhat would change it: a new fact." % model, usage=dict(USAGE))
        if kind == "review":
            labels = re.findall(r"^Response ([A-Z]):$", text, re.M)
            ranking = "\n".join("%d. Response %s" % (i, label) for i, label in enumerate(labels, 1))
            return fake_or.chat_reply("Each is fine.\n\nFINAL RANKING:\n" + ranking,
                                      usage=dict(USAGE))
        if kind == "chairman":
            return fake_or.chat_reply(
                "The council's answer is yes.\n\nCOUNCIL FIELDS:\npositions: 1\nlargest_group: 4\n"
                "objection_stands: no\ngrounded_in_supplied_material: yes\nlower_label: no",
                usage=dict(USAGE))
        raise AssertionError("unexpected prompt")


class FakeGate(object):
    """The gate interface: True passes, a non-empty str refuses."""

    def __init__(self, fake):
        self.fake = fake
        self.log = []
        self.replies = {}
        self.block_in = None
        self.entered = threading.Event()
        self.release = threading.Event()
        self.passes = 0

    def _call(self, name, args):
        self.log.append((name, args, self.fake.count("chat")))
        if self.block_in == name:
            self.entered.set()
            if not self.release.wait(WAIT_SECONDS):
                raise AssertionError("the test never released the gate")
        reply = self.replies.get(name, True)
        if isinstance(reply, BaseException):
            raise reply
        if name == "record_pass" and reply is True:
            self.passes += 1
        return reply

    def create_run_record(self, run_id, session_id, pass_ceiling):
        return self._call("create_run_record", (run_id, session_id, pass_ceiling))

    def record_pass(self, run_id):
        return self._call("record_pass", (run_id,))

    def record_execution(self, run_id):
        return self._call("record_execution", (run_id,))


class RecordingRandom(random.Random):
    """A seeded random source that logs its draws. On Python 3.9 the base
    class takes only the seed at construction, so the log is set after."""

    draws = None

    def getrandbits(self, bits):
        self.draws.append(("getrandbits", bits))
        return super().getrandbits(bits)


def make_env(tmp, overrides):
    env = {
        PREFIX + "OPENROUTER_API_KEY": KEY,
        PREFIX + "COUNCIL_MODELS": ",".join(MEMBERS),
        PREFIX + "CHAIRMAN_MODEL": CHAIRMAN,
        PREFIX + "CHECKER_MODEL": CHAIRMAN,
        PREFIX + "RUNS_DIR": os.path.join(tmp, "runs"),
        PREFIX + "LEDGER_PATH": os.path.join(tmp, "ledger.jsonl"),
        # The figures of these tests were worked out at a pass limit of 2, a
        # 120-second call limit, a 600-second run deadline and an 8,000-token
        # cap, on the karpathy preset (no reasoning effort sent); a test of a
        # shipped default passes that setting as None.
        PREFIX + "PRESET": "karpathy",
        PREFIX + "CHECKER_MAX_PASSES": "2",
        PREFIX + "REQUEST_TIMEOUT_SECONDS": "120",
        PREFIX + "RUN_DEADLINE_SECONDS": "600",
        PREFIX + "MAX_OUTPUT_TOKENS": "8000",
    }
    for key, value in overrides.items():
        if value is None:
            env.pop(PREFIX + key.upper(), None)
        else:
            env[PREFIX + key.upper()] = value
    return env


class Harness(object):
    def __init__(self, test, listing=None, random_source=None, **overrides):
        self.tmp = tempfile.mkdtemp()
        test.addCleanup(shutil.rmtree, self.tmp, True)
        self.cfg = config.load_config(make_env(self.tmp, overrides))
        self.fake = fake_or.FakeOpenRouter().serve_model_list(listing or model_list())
        self.responder = Responder()
        for model in MEMBERS:
            self.fake.script_chat(model, *([self.responder] * 200))
        self.gate = FakeGate(self.fake)
        self.clock = Clock(NOW)
        self.random_source = random_source or random.Random(7)
        self.orch = orchestrator.Orchestrator(
            self.cfg, transport=self.fake, gate=self.gate, clock=self.clock,
            random_source=self.random_source, rng=random.Random(11))

    @staticmethod
    def package(content="The plan costs little.", date="2026-11-20", **extra):
        raw = {"question": "Should the team adopt the plan?",
               "facts": ["The team has four people."],
               "sources": [{"label": "user-quoted", "date": date, "content": content}]}
        raw.update(extra)
        return raw

    def start(self, raw=None, session_id="session-1", **kw):
        return self.orch.start(raw if raw is not None else self.package(), session_id, **kw)

    def check(self, run_id, raw=None, dont_know=(), **kw):
        return self.orch.check(run_id, raw if raw is not None else self.package(), dont_know, **kw)

    def ledger_lines(self):
        try:
            with open(self.cfg.ledger_path, encoding="utf-8") as handle:
                return [json.loads(line) for line in handle if line.strip()]
        except FileNotFoundError:
            return []

    def run_files(self):
        folder = self.cfg.runs_dir
        if not os.path.isdir(folder):
            return []
        return sorted(n for n in os.listdir(folder) if n.endswith(".json"))

    def saved(self, run_id):
        with open(os.path.join(self.cfg.runs_dir, run_id + ".json"), encoding="utf-8") as handle:
            return json.load(handle)

    def chats(self):
        return self.fake.count("chat")


def fault(error_type, spent):
    return orchestrator.INTERNAL_FAULT_MESSAGE.format(
        error_type=error_type,
        spend=orchestrator.MAY_HAVE_SPENT_SENTENCE if spent else orchestrator.NOTHING_SPENT_SENTENCE)


class Base(unittest.TestCase):
    def harness(self, **kw):
        return Harness(self, **kw)

    def assertRefused(self, outcome, sentence):
        self.assertEqual(outcome.status, orchestrator.OUTCOME_REFUSED, outcome)
        self.assertEqual(outcome.sentences[0], sentence)
        self.assertNotIn("run_id", outcome.parts)

    def full_run(self, h, checks=1):
        started = h.start()
        self.assertEqual(started.status, orchestrator.OUTCOME_RESULT, started)
        run_id = started.parts["run_id"]
        for _ in range(checks):
            checked = h.check(run_id)
            self.assertEqual(checked.status, orchestrator.OUTCOME_RESULT, checked)
        return run_id, h.orch.run(run_id)


# -- Criterion 1: module contract -------------------------------------------

class TestModuleContract(unittest.TestCase):
    def test_imports_only_named_modules_and_the_standard_library(self):
        with open(ORCHESTRATOR_PATH, encoding="utf-8") as handle:
            source = handle.read()
        allowed = {"config", "openrouter", "package", "costs", "checker", "council",
                   "confidence", "storage"}
        for node in ast.walk(ast.parse(source)):
            if isinstance(node, ast.ImportFrom):
                if node.level:
                    self.assertIn(node.module, (None,))
                    self.assertLessEqual({alias.name for alias in node.names}, allowed)
                else:
                    self.assertIn(node.module.split(".")[0], sys.stdlib_module_names
                                  if hasattr(sys, "stdlib_module_names") else {node.module})
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    self.assertNotEqual(alias.name.split(".")[0], "backend")
                    if hasattr(sys, "stdlib_module_names"):
                        self.assertIn(alias.name.split(".")[0], sys.stdlib_module_names)
        self.assertNotIn("UrllibTransport(", source)
        self.assertNotIn("os.environ", source)
        self.assertNotIn("getenv", source)

    def test_gated_handlers_run_only_after_an_accepted_ticket(self):
        # A paid tool's handler is reached only through the server's dispatch,
        # after the gate's ticket check accepted that very call: no ticket, a
        # ticket for another tool and a ticket for another run id reach no
        # handler and make no request.
        import io
        import subprocess
        import test_tool_wiring as wiring
        server_module = wiring.SERVER
        tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp, True)
        env = {"PATH": os.environ.get("PATH", ""), "HOME": tmp, "CLAUDE_PLUGIN_DATA": tmp,
               PREFIX + "OPENROUTER_API_KEY": wiring.KEY,
               PREFIX + "RUNS_DIR": os.path.join(tmp, "runs"),
               PREFIX + "LEDGER_PATH": os.path.join(tmp, "ledger.jsonl")}
        fake = fake_or.FakeOpenRouter()
        built = server_module.build_server(fake, env, server_module.Output(io.BytesIO()),
                                           server_module.ProtocolLog(None))
        seen = []

        def spy(call, arguments, params, accepted):
            seen.append((accepted.tool, accepted.session_id, accepted.run_id))
            return server_module.text_result("spy ran")

        def ticket(tool, tool_use_id, run_id=None):
            payload = wiring.pre_input(tool, session=wiring.SESSION, tool_use_id=tool_use_id,
                                       run_id=run_id)
            proc = subprocess.run([sys.executable, "-I", wiring.HOOK_PATH, "pre-tool-use"],
                                  input=json.dumps(payload).encode("utf-8"),
                                  stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env,
                                  cwd=tmp, timeout=60)
            decision = json.loads(proc.stdout.decode("utf-8"))["hookSpecificOutput"]
            self.assertIn(decision["permissionDecision"], ("allow", "ask"))

        def dispatch(name, arguments, tool_use_id):
            call = server_module.Call("r", built)
            result = built.run_gated(call, name, arguments,
                                     {"_meta": {"claudecode/toolUseId": tool_use_id}})
            return result["isError"], result["content"][0]["text"]

        run_a = "20261126T120000Z-0123456789abcdef"
        run_b = "20261126T120500Z-fedcba9876543210"
        gated = ("council_start", "council_check", "council_run")
        with mock.patch.dict(server_module.GATED_HANDLERS, {name: spy for name in gated}):
            self.assertEqual(dispatch("council_start", {}, "toolu_none"),
                             (True, gate_module.REFUSE_NO_TICKET))
            ticket("council_start", "toolu_start")
            self.assertEqual(dispatch("council_run", {"run_id": run_a}, "toolu_start"),
                             (True, gate_module.REFUSE_TICKET_OTHER_TOOL))
            self.assertIs(built.gate.create_run_record(run_a, wiring.SESSION, 2), True)
            ticket("council_check", "toolu_check", run_id=run_a)
            self.assertEqual(dispatch("council_check", {"run_id": run_b}, "toolu_check"),
                             (True, gate_module.REFUSE_TICKET_OTHER_RUN))
            self.assertEqual(seen, [])
            self.assertEqual(fake.count(), 0)
            # The control: an accepted ticket reaches the handler, once.
            ticket("council_start", "toolu_start_2")
            self.assertEqual(dispatch("council_start", {}, "toolu_start_2"), (False, "spy ran"))
            self.assertEqual(seen, [("council_start", wiring.SESSION, None)])
        self.assertEqual(fake.count(), 0)


# -- Criteria 2 and 33: full runs, counts and saved forms --------------------

class TestFullRun(Base):
    def test_two_passes_give_twelve_paid_calls(self):
        h = self.harness()
        run_id, outcome = self.full_run(h, checks=1)
        self.assertEqual(outcome.status, orchestrator.OUTCOME_RESULT, outcome)
        # 4 answers + 4 reviews + 1 chairman + 2 passes + 1 second look = 12
        self.assertEqual(h.responder.kinds(), collections.Counter(
            {"answer": 4, "review": 4, "chairman": 1, "pass": 2, "second_look": 1}))
        self.assertEqual(h.chats(), 12)
        self.assertEqual(h.fake.count("models"), 1)
        self.assertEqual(len(h.ledger_lines()), 12)
        self.assertEqual(h.saved(run_id)["costs"]["calls"], 12)

    def test_one_pass_gives_eleven(self):
        h = self.harness()
        run_id, outcome = self.full_run(h, checks=0)
        self.assertEqual(outcome.status, orchestrator.OUTCOME_RESULT, outcome)
        # 4 + 4 + 1 + 1 pass + 1 second look = 11
        self.assertEqual(h.chats(), 11)
        self.assertEqual(h.responder.kinds()["pass"], 1)
        self.assertEqual(len(h.ledger_lines()), 11)
        self.assertEqual(h.saved(run_id)["costs"]["calls"], 11)

    def test_three_passes_give_thirteen(self):
        h = self.harness(checker_max_passes="3")
        run_id, outcome = self.full_run(h, checks=2)
        self.assertEqual(outcome.status, orchestrator.OUTCOME_RESULT, outcome)
        # 4 + 4 + 1 + 3 passes + 1 second look = 13
        self.assertEqual(h.chats(), 13)
        self.assertEqual(h.responder.kinds()["pass"], 3)
        self.assertEqual(len(h.ledger_lines()), 13)
        self.assertEqual(h.saved(run_id)["costs"]["calls"], 13)

    def test_saved_forms(self):
        h = self.harness()
        results = []
        real = storage.save_run

        def spy(**kw):
            result = real(**kw)
            results.append(result)
            return result

        with mock.patch.object(storage, "save_run", side_effect=spy):
            run_id, outcome = self.full_run(h, checks=1)
        self.assertEqual(outcome.status, orchestrator.OUTCOME_RESULT, outcome)
        unserializable = storage.UNSERIALIZABLE.split("{", 1)[0]
        for result in results:
            self.assertTrue(result.saved, result)
            for message in result.messages:
                self.assertFalse(message.startswith(unserializable), message)
        for section in storage.SECTIONS:
            text = storage.run_details(runs_dir=h.cfg.runs_dir, save_runs=True, run_id=run_id,
                                       section=section, details_max_chars=40000)
            self.assertNotIn("is damaged", text, section)
            self.assertNotIn("could not read", text, section)
        saved = h.saved(run_id)
        self.assertEqual(saved["phase"], storage.PHASE_FINISHED)
        expected_keys = {s.key for s in config.SETTINGS} - {"openrouter_api_key"}
        self.assertEqual(set(saved["settings"]), expected_keys)
        self.assertEqual(len(saved["settings"]), len(config.SETTINGS) - 1)
        # Prompt price 0 and completion price 0.000001 per token; each call is
        # expected to write min(1500 * 3, 8000) = 4500 tokens: 0.0045 a call.
        # Planned calls: 4 + 4 + 1 + 2 passes + 1 second look = 12.
        # total = 12 * 0.0045 = 0.054; at the cap 12 * 8000 * 0.000001 = 0.096.
        import decimal
        self.assertEqual(decimal.Decimal(saved["estimate"]["total"]), decimal.Decimal("0.054"))
        self.assertEqual(decimal.Decimal(saved["estimate"]["total_at_cap"]),
                         decimal.Decimal("0.096"))
        self.assertEqual(saved["estimate"]["paid_calls"], 12)
        # Each of the 12 calls reported 0.001: 12 * 0.001 = 0.012.
        self.assertEqual(decimal.Decimal(saved["costs"]["known_cost"]), decimal.Decimal("0.012"))
        self.assertEqual(saved["costs"]["message"], "This run cost $0.012 over 12 calls.")
        self.assertEqual(outcome.parts["cost"], "This run cost $0.012 over 12 calls.")


# -- Criterion 3: seam inputs -------------------------------------------------

class TestSeamInputs(Base):
    def test_each_module_gets_the_named_inputs(self):
        h = self.harness()
        spies = {}
        targets = [
            (package, "validate_package"), (openrouter, "list_models"),
            (costs, "estimate_run"), (costs, "check_limits"), (costs, "append_call"),
            (storage, "new_run_id"), (storage, "check_runs_dir"), (storage, "save_run"),
            (checker, "run_pass"), (checker, "second_look"), (council, "run_council"),
            (confidence, "compute_confidence"), (costs, "run_total"),
        ]
        patches = []
        for module, name in targets:
            spy = mock.MagicMock(side_effect=getattr(module, name))
            spies[name] = spy
            patches.append(mock.patch.object(module, name, spy))
        for p in patches:
            p.start()
        try:
            run_id, outcome = self.full_run(h, checks=0)
        finally:
            for p in patches:
                p.stop()
        self.assertEqual(outcome.status, orchestrator.OUTCOME_RESULT, outcome)
        expected = package.validate_package(h.package(), staleness_days=30, now=NOW,
                                            runs_dir=h.cfg.runs_dir)
        for call in spies["validate_package"].call_args_list:
            self.assertIsInstance(call.kwargs["now"], datetime.datetime)
            self.assertEqual(call.kwargs["staleness_days"], 30)
            self.assertEqual(call.kwargs["runs_dir"], h.cfg.runs_dir)
        listing = spies["list_models"].call_args
        self.assertIs(listing.kwargs["transport"], h.fake)
        self.assertEqual(listing.kwargs["timeout"], 120.0)
        estimate = spies["estimate_run"].call_args
        self.assertEqual(estimate.kwargs["package_bytes"], len(expected.rendering.encode("utf-8")))
        self.assertEqual(estimate.kwargs["checker_max_passes"], 2)
        self.assertEqual(estimate.kwargs["answer_tokens"], 1500)
        self.assertEqual(set(estimate.kwargs["prompt_overhead_bytes"]), set(costs.CALL_KINDS))
        for call in spies["check_limits"].call_args_list + spies["append_call"].call_args_list:
            clock = call.kwargs.get("clock", call.args[3] if len(call.args) > 3 else None)
            self.assertIs(clock, h.clock)
        for name in ("new_run_id",):
            self.assertIsInstance(spies[name].call_args.args[0], datetime.datetime)
        for call in spies["save_run"].call_args_list:
            kw = call.kwargs
            self.assertIsInstance(kw["now"], datetime.datetime)
            self.assertEqual(kw["secret"], KEY)
            self.assertIs(type(kw["settings"]), dict)
            self.assertNotIn("openrouter_api_key", kw["settings"])
            self.assertIs(type(kw["estimate"]), dict)
            self.assertTrue(kw["costs"] is None or type(kw["costs"]) is dict)
        rc = spies["run_council"].call_args
        self.assertIsInstance(rc.args[0], str)
        self.assertEqual(rc.args[0], expected.rendering)
        self.assertIs(rc.kwargs["clock"], h.clock)
        self.assertEqual(rc.kwargs["unresolved_gaps"], [])
        self.assertEqual(list(rc.kwargs["council_models"]), list(MEMBERS))
        self.assertEqual(rc.kwargs["api_key"], KEY)
        pairs = spies["second_look"].call_args.args[1]
        self.assertEqual(len(pairs), 4)
        for pair in pairs:
            self.assertIsInstance(pair, tuple)
            self.assertEqual(len(pair), 2)
        cc = spies["compute_confidence"].call_args
        self.assertEqual(cc.args[2], ["user-quoted"])
        self.assertEqual(cc.kwargs, {"high_agreement": 1.0, "medium_agreement": 0.75,
                                     "ranking_consensus": 0.6666, "ranking_min_voters": 2})


# -- Criteria 4 and 5: refusals before spending and their order --------------

class TestRefusalsBeforeSpending(Base):
    def assertNothingDone(self, h, outcome, ledger_lines=0):
        self.assertEqual(outcome.status, orchestrator.OUTCOME_REFUSED, outcome)
        self.assertNotIn("run_id", outcome.parts)
        self.assertEqual(h.chats(), 0)
        self.assertEqual(h.gate.log, [])
        self.assertEqual(h.run_files(), [])
        self.assertEqual(len(h.ledger_lines()), ledger_lines)

    def test_stale_source(self):
        h = self.harness()
        outcome = h.start(h.package(date="2026-01-01"))
        self.assertNothingDone(h, outcome)
        self.assertFalse(os.path.exists(h.cfg.ledger_path))
        with self.assertRaises(package.PackageError) as caught:
            package.validate_package(h.package(date="2026-01-01"), staleness_days=30, now=NOW,
                                     runs_dir=h.cfg.runs_dir)
        self.assertEqual(outcome.sentences[0], str(caught.exception))

    def test_unknown_model_id(self):
        h = self.harness(listing=model_list()[:3])
        outcome = h.start()
        self.assertNothingDone(h, outcome)
        self.assertIn("lab-d/four", outcome.sentences[0])

    def test_unreachable_model_list(self):
        h = self.harness()
        h.fake.script_model_list(fake_or.timeout())
        outcome = h.start()
        self.assertNothingDone(h, outcome)
        self.assertTrue(outcome.sentences[0].startswith(
            "OpenRouter's public model list could not be fetched"))

    def test_per_run_limit(self):
        h = self.harness(per_run_limit_usd="0.01")
        outcome = h.start()
        self.assertNothingDone(h, outcome)
        self.assertIn("per_run_limit_usd", outcome.sentences[0])
        self.assertFalse(os.path.exists(h.cfg.ledger_path))

    def write_ledger(self, h, text):
        os.makedirs(os.path.dirname(h.cfg.ledger_path), exist_ok=True)
        with open(h.cfg.ledger_path, "w", encoding="utf-8") as handle:
            handle.write(text)

    def test_monthly_limit(self):
        h = self.harness()
        # 19.99 already spent + 0.054 estimated = 20.044 > 20.
        self.write_ledger(h, '{"at": "2026-11-25T08:00:00Z", "cost": 19.99, '
                             '"estimated": false, "byok": false}\n')
        outcome = h.start()
        self.assertNothingDone(h, outcome, ledger_lines=1)
        self.assertIn("monthly_limit_usd", outcome.sentences[0])

    def test_unreadable_ledger(self):
        h = self.harness()
        self.write_ledger(h, "this is not a ledger line\n")
        outcome = h.start()
        self.assertEqual(outcome.status, orchestrator.OUTCOME_REFUSED, outcome)
        self.assertEqual(h.chats(), 0)
        self.assertEqual(h.gate.log, [])
        self.assertEqual(h.run_files(), [])

    def test_refused_runs_folder(self):
        h = self.harness()
        with open(h.cfg.runs_dir, "w", encoding="utf-8") as handle:
            handle.write("a file where the runs folder should be")
        outcome = h.start()
        self.assertEqual(outcome.status, orchestrator.OUTCOME_REFUSED, outcome)
        self.assertEqual(h.chats(), 0)
        self.assertEqual(h.gate.log, [])
        self.assertNotIn("run_id", outcome.parts)
        self.assertIn("cannot be used", outcome.sentences[0])

    def test_unset_key(self):
        h = self.harness(openrouter_api_key=None)
        outcome = h.start()
        self.assertNothingDone(h, outcome)
        self.assertEqual(outcome.sentences, (orchestrator.API_KEY_UNSET_MESSAGE,))
        self.assertEqual(h.fake.count("models"), 0)


class TestOrderOfWork(Base):
    def test_stale_and_unknown_model_gives_only_the_package_sentence(self):
        h = self.harness(listing=model_list()[:3])
        outcome = h.start(h.package(date="2026-01-01"))
        self.assertIn("2026-01-01", outcome.sentences[0])
        self.assertEqual(len(outcome.sentences), 1)
        self.assertEqual(h.fake.count("models"), 0)

    def test_unknown_model_makes_no_estimate(self):
        h = self.harness(listing=model_list()[:3])
        with mock.patch.object(costs, "estimate_run", side_effect=costs.estimate_run) as spy:
            h.start()
        spy.assert_not_called()

    def test_per_run_limit_draws_no_id_and_checks_no_folder(self):
        h = self.harness(per_run_limit_usd="0.01")
        with mock.patch.object(storage, "check_runs_dir") as folder, \
                mock.patch.object(storage, "new_run_id") as new_id:
            h.start()
        folder.assert_not_called()
        new_id.assert_not_called()

    def test_id_drawn_before_the_folder_probe_when_saving_is_on(self):
        draws = []
        source = RecordingRandom(3)
        source.draws = draws
        h = self.harness(random_source=source)
        outcome = h.start()
        self.assertEqual(outcome.status, orchestrator.OUTCOME_RESULT, outcome)
        # The run id takes 16 hex digits (64 bits); the folder probe's name 8 (32 bits).
        self.assertEqual(draws[:2], [("getrandbits", 64), ("getrandbits", 32)])

    def test_id_drawn_after_the_limits_when_saving_is_off(self):
        h = self.harness(save_runs="false")
        order = []
        real_limits, real_id = costs.check_limits, storage.new_run_id

        def limits(*a, **kw):
            order.append("check_limits")
            return real_limits(*a, **kw)

        def new_id(*a, **kw):
            order.append("new_run_id")
            return real_id(*a, **kw)

        with mock.patch.object(costs, "check_limits", side_effect=limits), \
                mock.patch.object(storage, "new_run_id", side_effect=new_id), \
                mock.patch.object(storage, "check_runs_dir") as folder:
            outcome = h.start()
        self.assertEqual(outcome.status, orchestrator.OUTCOME_RESULT, outcome)
        folder.assert_not_called()
        self.assertEqual(order, ["check_limits", "new_run_id"])

    def test_folder_check_gets_the_run_id_that_start_returns(self):
        h = self.harness()
        seen = []
        real = storage.check_runs_dir

        def spy(*args, **kw):
            seen.append(kw.get("run_id"))
            return real(*args, **kw)

        with mock.patch.object(storage, "check_runs_dir", side_effect=spy):
            outcome = h.start()
        self.assertEqual(outcome.status, orchestrator.OUTCOME_RESULT, outcome)
        self.assertEqual(seen, [outcome.parts["run_id"]])


# -- Criterion 6: run state ---------------------------------------------------

class TestRunState(Base):
    def test_two_checks_at_once_give_one_pass_and_one_busy(self):
        h = self.harness()
        run_id = h.start().parts["run_id"]
        h.gate.block_in = "record_pass"
        results = {}
        thread = threading.Thread(target=lambda: results.setdefault("first", h.check(run_id)))
        thread.start()
        self.assertTrue(h.gate.entered.wait(WAIT_SECONDS))
        second = h.check(run_id)
        h.gate.release.set()
        thread.join(WAIT_SECONDS)
        self.assertRefused(second, orchestrator.BUSY_MESSAGE)
        self.assertEqual(results["first"].status, orchestrator.OUTCOME_RESULT)
        self.assertEqual(h.responder.kinds()["pass"], 2)

    def test_run_while_another_call_holds_the_lock_is_refused(self):
        h = self.harness()
        run_id = h.start().parts["run_id"]
        h.gate.block_in = "record_pass"
        thread = threading.Thread(target=lambda: h.check(run_id))
        thread.start()
        self.assertTrue(h.gate.entered.wait(WAIT_SECONDS))
        refused = h.orch.run(run_id)
        h.gate.release.set()
        thread.join(WAIT_SECONDS)
        self.assertRefused(refused, orchestrator.BUSY_MESSAGE)

    def test_used_up_after_run(self):
        h = self.harness()
        run_id, outcome = self.full_run(h, checks=0)
        self.assertEqual(outcome.status, orchestrator.OUTCOME_RESULT)
        chats = h.chats()
        self.assertRefused(h.orch.run(run_id), orchestrator.RUN_USED_UP_MESSAGE)
        self.assertRefused(h.check(run_id), orchestrator.RUN_USED_UP_MESSAGE)
        self.assertEqual(h.chats(), chats)

    def test_check_beyond_the_limit(self):
        h = self.harness()
        run_id = h.start().parts["run_id"]
        self.assertEqual(h.check(run_id).status, orchestrator.OUTCOME_RESULT)
        log = list(h.gate.log)
        outcome = h.check(run_id)
        self.assertRefused(outcome, checker.LIMIT_REACHED_MESSAGE.format(used=2, limit=2))
        self.assertEqual(h.chats(), 2)
        self.assertEqual(h.gate.log, log)

    def test_restart_does_not_hold_the_run(self):
        h = self.harness()
        run_id = h.start().parts["run_id"]
        again = orchestrator.Orchestrator(h.cfg, transport=h.fake, gate=h.gate, clock=h.clock,
                                          random_source=random.Random(1), rng=random.Random(2))
        self.assertRefused(again.check(run_id, h.package()), orchestrator.RUN_NOT_HELD_MESSAGE)
        self.assertRefused(again.run(run_id), orchestrator.RUN_NOT_HELD_MESSAGE)

    def test_pass_limit_pinned_at_start(self):
        h = self.harness()
        run_id = h.start().parts["run_id"]
        h.orch.config = config.load_config(make_env(h.tmp, {"checker_max_passes": "3"}))
        with mock.patch.object(checker, "run_pass", side_effect=checker.run_pass) as spy:
            self.assertEqual(h.check(run_id).status, orchestrator.OUTCOME_RESULT)
            self.assertRefused(h.check(run_id),
                               checker.LIMIT_REACHED_MESSAGE.format(used=2, limit=2))
        self.assertEqual(spy.call_args.kwargs["pass_limit"], 2)

    def test_every_run_is_held(self):
        h = self.harness()
        ids = [h.start().parts["run_id"] for _ in range(4)]
        self.assertEqual(len(set(ids)), 4)
        for run_id in ids:
            self.assertEqual(h.check(run_id).status, orchestrator.OUTCOME_RESULT)


# -- Criterion 7: limit re-checks ----------------------------------------------

class TestLimitRechecks(Base):
    def test_check_with_a_larger_package_over_the_per_run_limit(self):
        # Prompt price 0.001 a token. At start the forwarded answers dominate:
        # the chairman reads 4 answers and 4 reviews of 1,500 tokens (12,000
        # tokens, $12), each review 3 answers (4,500 tokens, $4.50, so $18 for
        # 4), the second look 4 answers (6,000 tokens, $6); the rendering and the
        # fixed prompt text add under 2,000 tokens ($2) to each of the 12 calls,
        # under $24 in all. So the start is under 12 + 18 + 6 + 24 = $60, within
        # the $100 limit. A 400,000-byte package is 100,000 tokens at 4 bytes a
        # token: at least $100 for each of 12 calls, far above the limit.
        h = self.harness(listing=model_list(prompt_price="0.001"), per_run_limit_usd="100",
                         monthly_limit_usd="1000")
        started = h.start()
        self.assertEqual(started.status, orchestrator.OUTCOME_RESULT, started)
        run_id = started.parts["run_id"]
        outcome = h.check(run_id, h.package(content="x" * 400000))
        self.assertEqual(outcome.status, orchestrator.OUTCOME_REFUSED)
        self.assertIn("per_run_limit_usd", outcome.sentences[0])
        self.assertEqual(h.chats(), 1)
        self.assertEqual(h.gate.passes, 1)
        followed = h.check(run_id)
        self.assertEqual(followed.parts["pass_number"], 2)
        self.assertEqual(followed.parts["estimate"], started.parts["estimate"])

    def test_run_rechecks_the_month(self):
        h = self.harness()
        run_id = h.start().parts["run_id"]
        with open(h.cfg.ledger_path, encoding="utf-8") as handle:
            before = handle.read()
        # Spent: 0.001 (the pass) + 19.99 from another session; + 0.054 estimated
        # = 20.045 > 20.
        with open(h.cfg.ledger_path, "a", encoding="utf-8") as handle:
            handle.write('{"at": "2026-11-25T11:00:00Z", "cost": 19.99, '
                         '"estimated": false, "byok": false}\n')
        outcome = h.orch.run(run_id)
        self.assertEqual(outcome.status, orchestrator.OUTCOME_REFUSED)
        self.assertIn("monthly_limit_usd", outcome.sentences[0])
        self.assertEqual(h.chats(), 1)
        self.assertNotIn("record_execution", [name for name, _, _ in h.gate.log])
        with open(h.cfg.ledger_path, "w", encoding="utf-8") as handle:
            handle.write(before)
        again = h.orch.run(run_id)
        self.assertEqual(again.status, orchestrator.OUTCOME_RESULT, again)

    def test_successful_check_stores_the_new_estimate(self):
        # Prompt price 0.00001 a token. The check's source is the start's content
        # with 20,000 more bytes of "x" on the same quoted line, so the rendering
        # grows by exactly 20,000 bytes. At 4 bytes a token every planned call
        # reads the rendering once, so each reads 20,000 / 4 = 5,000 more prompt
        # tokens (a whole number: the rounding up adds nothing), which is
        # 5,000 * 0.00001 = $0.05 more a call. The plan is 4 answers + 4 reviews
        # + 1 chairman + 2 passes + 1 second look = 12 calls: 12 * 0.05 = $0.60
        # more in total, and $0.60 more at the cap (the output side is unchanged).
        # The run then stays far below the default limits.
        extra = "x" * 20000
        h = self.harness(listing=model_list(prompt_price="0.00001"))
        # The first member's answer reports no cost, so its ledger line carries the
        # held estimate's figure for that call.
        h.responder.fail[("answer", MEMBERS[0])] = fake_or.chat_reply(
            "Answer from %s.\nBottom line: yes.\nStrongest reason this could be wrong: "
            "none known.\nWhat would change it: a new fact." % MEMBERS[0],
            usage={"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15})
        started = h.start()
        self.assertEqual(started.status, orchestrator.OUTCOME_RESULT, started)
        run_id = started.parts["run_id"]
        old = h.orch._runs[run_id].estimate
        old_answer = old.cost_for(costs.CALL_ANSWER, MEMBERS[0])
        checked = h.check(run_id, h.package(content="The plan costs little." + extra))
        self.assertEqual(checked.status, orchestrator.OUTCOME_RESULT, checked)

        held = h.orch._runs[run_id].estimate
        self.assertEqual(held.total - old.total, decimal.Decimal("0.6"))
        self.assertEqual(held.total_at_cap - old.total_at_cap, decimal.Decimal("0.6"))
        self.assertEqual(held.cost_for(costs.CALL_ANSWER, MEMBERS[0]) - old_answer,
                         decimal.Decimal("0.05"))

        saved = h.saved(run_id)["estimate"]
        self.assertEqual(decimal.Decimal(saved["total"]) - old.total, decimal.Decimal("0.6"))
        self.assertEqual(decimal.Decimal(saved["total_at_cap"]) - old.total_at_cap,
                         decimal.Decimal("0.6"))

        outcome = h.orch.run(run_id)
        self.assertEqual(outcome.status, orchestrator.OUTCOME_RESULT, outcome)
        with open(h.cfg.ledger_path, encoding="utf-8") as handle:
            lines = [json.loads(line, parse_float=decimal.Decimal)
                     for line in handle if line.strip()]
        estimated = [line for line in lines if line["estimated"] is True]
        # 2 passes + 4 answers + 1 second look + 4 reviews + 1 chairman = 12
        # lines; only the first member's answer is priced from the estimate.
        self.assertEqual(len(lines), 12)
        self.assertEqual(len(estimated), 1)
        self.assertEqual(estimated[0]["cost"] - old_answer, decimal.Decimal("0.05"))


# -- Criterion 8: marks ---------------------------------------------------------

class TestMarks(Base):
    def started(self, h, reply=TWO_GAPS):
        h.responder.checker_replies.append(reply)
        outcome = h.start()
        self.assertEqual(outcome.status, orchestrator.OUTCOME_RESULT, outcome)
        return outcome.parts["run_id"]

    def assertMarkRefused(self, h, run_id, dont_know, sentence):
        passes, chats = h.gate.passes, h.chats()
        self.assertRefused(h.check(run_id, dont_know=dont_know), sentence)
        self.assertEqual(h.gate.passes, passes)
        self.assertEqual(h.chats(), chats)

    def test_bad_marks(self):
        h = self.harness()
        run_id = self.started(h)
        bad = checker.DONT_KNOW_BAD_RANK_MESSAGE.format(count=2)
        for marks in ([0], [3], [True], [1.0]):
            with self.subTest(marks=marks):
                self.assertMarkRefused(h, run_id, marks, bad)
        self.assertMarkRefused(h, run_id, [1, 1],
                               checker.DONT_KNOW_REPEATED_MESSAGE.format(rank=1))
        # Ranks are checked one by one in list order, as the checker does.
        self.assertMarkRefused(h, run_id, [1, 1, 99],
                               checker.DONT_KNOW_REPEATED_MESSAGE.format(rank=1))
        self.assertMarkRefused(h, run_id, "1", checker.DONT_KNOW_NOT_A_LIST_MESSAGE)

    def test_mark_after_a_failed_pass(self):
        h = self.harness()
        run_id = self.started(h, reply=fake_or.error_reply(500, "synthetic failure"))
        self.assertMarkRefused(h, run_id, [1], orchestrator.MARK_AFTER_FAILED_PASS_MESSAGE)

    def test_mark_after_a_pass_with_no_gaps(self):
        h = self.harness()
        run_id = self.started(h, reply=SUFFICIENT)
        self.assertMarkRefused(h, run_id, [1], checker.NO_PREVIOUS_GAPS_MESSAGE)

    def test_mark_when_no_pass_is_left(self):
        h = self.harness(checker_max_passes="1")
        run_id = self.started(h)
        self.assertMarkRefused(
            h, run_id, [1], checker.LIMIT_REACHED_MESSAGE.format(used=1, limit=1)
            + " " + orchestrator.MARKS_NOT_RECORDED_MESSAGE)

    def test_start_fault_after_the_pass_was_recorded(self):
        # A checker refusal or an unexpected error after the gate recorded the
        # first pass: no run id, no working state, no run file; the pass stands.
        cases = [(checker.CheckerError("A synthetic refusal."), "A synthetic refusal."),
                 (RuntimeError("synthetic"), fault("RuntimeError", spent=False))]
        for error, sentence in cases:
            with self.subTest(error=type(error).__name__):
                h = self.harness()
                with mock.patch.object(checker, "run_pass", side_effect=error):
                    outcome = h.start()
                self.assertEqual(outcome.sentences[0], sentence)
                self.assertNotEqual(outcome.status, orchestrator.OUTCOME_RESULT)
                self.assertNotIn("run_id", outcome.parts)
                self.assertEqual(h.gate.passes, 1)
                self.assertEqual(h.run_files(), [])
                self.assertEqual(h.chats(), 0)
                run_id = h.gate.log[0][1][0]
                self.assertRefused(h.check(run_id), orchestrator.RUN_NOT_HELD_MESSAGE)

    def test_fault_after_the_chat_call_says_a_paid_call_may_have_been_made(self):
        h = self.harness()
        real = checker.run_pass

        def sent_then_failed(*args, **kwargs):
            real(*args, **kwargs)
            raise RuntimeError("synthetic")

        with mock.patch.object(checker, "run_pass", side_effect=sent_then_failed):
            outcome = h.start()
        self.assertEqual(h.chats(), 1)
        self.assertEqual(outcome.sentences[0], fault("RuntimeError", spent=True))

    def test_checker_error_after_the_pass_was_recorded(self):
        h = self.harness()
        run_id = self.started(h)
        with mock.patch.object(checker, "run_pass",
                               side_effect=checker.CheckerError("A synthetic refusal.")):
            outcome = h.check(run_id, dont_know=[1])
        self.assertEqual(outcome.sentences[0], "A synthetic refusal.")
        self.assertEqual(h.gate.passes, 2)
        # The stored state is unchanged: the next pass is still number 2.
        h.responder.checker_replies.append(SUFFICIENT)
        self.assertEqual(h.check(run_id).parts["pass_number"], 2)

    def test_gap_marked_and_reported_again_word_for_word_appears_once(self):
        h = self.harness()
        run_id = self.started(h)
        h.responder.checker_replies.append(TWO_GAPS)
        checked = h.check(run_id, dont_know=[1])
        self.assertEqual(checked.status, orchestrator.OUTCOME_RESULT, checked)
        with mock.patch.object(council, "run_council", side_effect=council.run_council) as spy:
            outcome = h.orch.run(run_id)
        self.assertEqual(outcome.status, orchestrator.OUTCOME_RESULT, outcome)
        gaps = spy.call_args.kwargs["unresolved_gaps"]
        # The repeat has the marked gap's needed text, so it is treated as marked
        # and listed once, after the gap still open; every gap is unresolved.
        self.assertEqual([g["needed"] for g in gaps], ["the deadline", "the team's budget"])
        self.assertEqual([g["user_does_not_know"] for g in gaps], [False, True])
        self.assertIn(orchestrator.CONDITIONAL_ANSWER_NOTE, outcome.sentences)


# -- Criterion 9: result parts ---------------------------------------------------

class TestShippedPassLimit(Base):
    def test_the_estimate_plans_four_passes_at_the_shipped_default(self):
        h = self.harness(checker_max_passes=None)
        with mock.patch.object(costs, "estimate_run", side_effect=costs.estimate_run) as spy:
            self.assertEqual(h.start().status, orchestrator.OUTCOME_RESULT)
        self.assertEqual(spy.call_args.kwargs["checker_max_passes"], 4)


class TestResultParts(Base):
    def test_start_and_check_parts(self):
        h = self.harness()
        h.responder.checker_replies.append(TWO_GAPS)
        raw = h.package()
        raw["sources"].append({"label": "outside-source", "date": "2026-11-20",
                               "content": "Someone wrote this."})
        validated = package.validate_package(raw, staleness_days=30, now=NOW,
                                             runs_dir=h.cfg.runs_dir)
        outcome = h.start(raw)
        parts = outcome.parts
        self.assertEqual(outcome.status, orchestrator.OUTCOME_RESULT, outcome)
        self.assertEqual(parts["pass_number"], 1)
        self.assertEqual(parts["pass_status"], "ok")
        self.assertEqual(parts["verdict"], "insufficient")
        self.assertEqual([g["number"] for g in parts["gaps"]], [1, 2])
        self.assertEqual(parts["gaps"][0]["needed"], "the team's budget")
        self.assertEqual(parts["leading_language"], ["obviously"])
        self.assertNotIn("askable", parts)
        self.assertEqual(parts["open"], [1, 2])
        self.assertNotIn("notes", parts)
        self.assertEqual(parts["dont_know"], [])
        self.assertEqual((parts["passes_used"], parts["passes_allowed"]), (1, 2))
        self.assertEqual(len(parts["adjustments"]), len(validated.adjustments))
        self.assertEqual(set(parts["estimate"]), {"total", "total_at_cap", "message"})
        self.assertEqual(parts["estimate"]["total"], "0.054")
        self.assertEqual(parts["cost"], "This run cost $0.001 over 1 call.")
        self.assertTrue(parts["saved_path"].endswith(parts["run_id"] + ".json"))

    def test_failed_and_malformed_passes_are_not_refusals(self):
        for reply in (fake_or.error_reply(500, "synthetic failure"),
                      fake_or.chat_reply("not json at all", usage=dict(USAGE))):
            with self.subTest(reply=reply.status):
                h = self.harness()
                h.responder.checker_replies.append(reply)
                outcome = h.start()
                self.assertEqual(outcome.status, orchestrator.OUTCOME_RESULT, outcome)
                self.assertIn(orchestrator.PASS_FAILED_MESSAGE, outcome.sentences)
                self.assertIsInstance(outcome.parts["pass_reason"], str)
                self.assertEqual((outcome.parts["passes_used"],
                                  outcome.parts["passes_allowed"]), (1, 2))
                self.assertEqual(h.gate.passes, 1)

    def test_run_parts(self):
        h = self.harness()
        run_id, outcome = self.full_run(h, checks=0)
        parts = outcome.parts
        self.assertEqual(parts["answer"], "The council's answer is yes.")
        self.assertIn(parts["confidence_label"], confidence.LABELS)
        saved = h.saved(run_id)
        self.assertEqual(parts["confidence_sentence"], saved["confidence"]["sentence"])
        self.assertEqual(parts["dropped"], [])
        self.assertNotIn(orchestrator.CONDITIONAL_ANSWER_NOTE, outcome.sentences)
        self.assertEqual(parts["cost"], "This run cost $0.011 over 11 calls.")
        self.assertTrue(parts["saved_path"].endswith(run_id + ".json"))
        for name in ("answers", "reviews", "calls", "aggregate"):
            self.assertNotIn(name, parts)

    def test_run_without_an_answer(self):
        h = self.harness()
        h.responder.fail[("chairman", None)] = fake_or.error_reply(500, "synthetic failure")
        run_id, outcome = self.full_run(h, checks=0)
        self.assertEqual(outcome.status, orchestrator.OUTCOME_ERROR)
        self.assertEqual(outcome.sentences[0], orchestrator.RUN_NO_ANSWER_MESSAGE.format(
            status="chairman_failed"))
        self.assertNotIn("confidence_label", outcome.parts)
        self.assertIn("cost", outcome.parts)
        self.assertIn("saved_path", outcome.parts)
        self.assertIsNotNone(h.saved(run_id)["confidence"])


# -- Criterion 10: failure cases ----------------------------------------------------

class TestFailureCases(Base):
    def test_one_model_dropped(self):
        h = self.harness()
        h.responder.fail[("answer", "lab-d/four")] = fake_or.error_reply(500, "synthetic failure")
        run_id, outcome = self.full_run(h, checks=0)
        self.assertEqual(outcome.status, orchestrator.OUTCOME_RESULT, outcome)
        self.assertEqual([d["model"] for d in outcome.parts["dropped"]], ["lab-d/four"])
        self.assertIn("lab-d/four", outcome.parts["dropped"][0]["reason"])
        self.assertEqual(h.saved(run_id)["council"]["status"], "complete")

    def test_below_min_answers(self):
        h = self.harness()
        for model in ("lab-c/three", "lab-d/four"):
            h.responder.fail[("answer", model)] = fake_or.error_reply(500, "synthetic failure")
        run_id, outcome = self.full_run(h, checks=0)
        self.assertEqual(outcome.status, orchestrator.OUTCOME_ERROR)
        self.assertEqual(outcome.sentences[0], orchestrator.RUN_NO_ANSWER_MESSAGE.format(
            status="stopped_below_min_answers"))
        self.assertEqual(outcome.parts["status"], "stopped_below_min_answers")
        self.assertIn("cost", outcome.parts)
        self.assertEqual(h.saved(run_id)["council"]["status"], "stopped_below_min_answers")

    def test_chairman_failed(self):
        h = self.harness()
        h.responder.fail[("chairman", None)] = fake_or.error_reply(500, "synthetic failure")
        run_id, outcome = self.full_run(h, checks=0)
        self.assertEqual(outcome.parts["status"], "chairman_failed")
        self.assertEqual(h.saved(run_id)["council"]["status"], "chairman_failed")


# -- Criterion 11: money spent and a later failure --------------------------------

class TestLaterFailures(Base):
    def test_failed_save(self):
        h = self.harness()
        run_id = h.start().parts["run_id"]
        broken = storage.SaveResult(False, None, ("The synthetic save failed.",))
        with mock.patch.object(storage, "save_run", return_value=broken):
            outcome = h.orch.run(run_id)
        self.assertEqual(outcome.status, orchestrator.OUTCOME_RESULT)
        self.assertEqual(outcome.parts["answer"], "The council's answer is yes.")
        self.assertEqual(outcome.sentences.count("The synthetic save failed."), 1)

    def test_failed_ledger_write(self):
        h = self.harness()
        run_id = h.start().parts["run_id"]
        import decimal
        broken = costs.LedgerWrite(False, decimal.Decimal("0.001"), False, False,
                                   "The synthetic ledger write failed.")
        with mock.patch.object(costs, "append_call", return_value=broken):
            outcome = h.orch.run(run_id)
        self.assertEqual(outcome.status, orchestrator.OUTCOME_RESULT)
        self.assertEqual(outcome.sentences.count("The synthetic ledger write failed."), 1)

    def test_second_look_fails(self):
        h = self.harness()
        h.responder.fail[("second_look", None)] = fake_or.error_reply(500, "synthetic failure")
        run_id, outcome = self.full_run(h, checks=0)
        self.assertEqual(outcome.status, orchestrator.OUTCOME_RESULT)
        self.assertEqual(outcome.sentences.count(orchestrator.SECOND_LOOK_FAILED_MESSAGE), 1)

    def test_second_look_raises(self):
        h = self.harness()
        run_id = h.start().parts["run_id"]
        with mock.patch.object(checker, "second_look", side_effect=TypeError("synthetic")):
            outcome = h.orch.run(run_id)
        self.assertEqual(outcome.status, orchestrator.OUTCOME_RESULT)
        self.assertEqual(outcome.parts["answer"], "The council's answer is yes.")
        expected = orchestrator.STEP_FAULT_MESSAGE.format(
            step=orchestrator.STEP_SECOND_LOOK, error_type="TypeError")
        self.assertEqual(outcome.sentences.count(expected), 1)


# -- Criterion 12: the key ------------------------------------------------------

class TestKey(Base):
    def test_key_reaches_no_value_ledger_or_saved_run(self):
        h = self.harness()
        h.responder.fail[("answer", "lab-d/four")] = fake_or.error_reply(
            401, "invalid key " + KEY)
        outcomes = []
        started = h.start()
        outcomes.append(started)
        run_id = started.parts["run_id"]
        outcomes.append(h.check(run_id))
        outcomes.append(h.orch.run(run_id))
        for outcome in outcomes:
            self.assertNotIn(KEY, repr(outcome))
            self.assertNotIn(KEY, json.dumps(outcome.parts, default=str))
        with open(h.cfg.ledger_path, encoding="utf-8") as handle:
            self.assertNotIn(KEY, handle.read())
        for name in h.run_files():
            with open(os.path.join(h.cfg.runs_dir, name), encoding="utf-8") as handle:
                self.assertNotIn(KEY, handle.read())
        self.assertNotIn("openrouter_api_key", h.saved(run_id)["settings"])


# -- Criterion 13: progress, cancel, deadline ----------------------------------------

class TestProgressCancelDeadline(Base):
    def test_progress_after_ledger_line_and_save(self):
        h = self.harness()
        seen = []

        def progress(done, total):
            phases = [h.saved(n[:-5])["phase"] for n in h.run_files()]
            seen.append((done, total, len(h.ledger_lines()), phases))

        started = h.start(on_progress=progress)
        run_id = started.parts["run_id"]
        self.assertEqual(seen, [(1, 1, 1, [storage.PHASE_CHECKER])])
        del seen[:]
        h.check(run_id, on_progress=progress)
        self.assertEqual(seen, [(1, 1, 2, [storage.PHASE_CHECKER])])
        del seen[:]
        h.orch.run(run_id, on_progress=progress)
        # 4 answers + 1 second look + 4 reviews + 1 chairman = 10 planned at run;
        # each line already holds the 2 pass lines plus this call's.
        self.assertEqual([(d, t, n) for d, t, n, _ in seen],
                         [(k, 10, 2 + k) for k in range(1, 11)])
        for _, _, _, phases in seen:
            self.assertEqual(phases, [storage.PHASE_COUNCIL_RUNNING])

    def test_progress_fault_does_not_stop_the_call(self):
        h = self.harness()

        def progress(done, total):
            raise RuntimeError("synthetic")

        outcome = h.start(on_progress=progress)
        self.assertEqual(outcome.status, orchestrator.OUTCOME_RESULT)

    def test_cancel_before_the_pass(self):
        h = self.harness()
        outcome = h.start(is_cancelled=lambda: True)
        self.assertRefused(outcome, orchestrator.CANCELLED_MESSAGE)
        self.assertEqual([name for name, _, _ in h.gate.log], ["create_run_record"])
        self.assertEqual(h.chats(), 0)
        self.assertEqual(h.run_files(), [])
        run_id = h.start().parts["run_id"]
        log = list(h.gate.log)

        def broken():
            raise RuntimeError("synthetic")

        self.assertRefused(h.check(run_id, is_cancelled=broken), orchestrator.CANCELLED_MESSAGE)
        self.assertEqual(h.gate.log, log)
        self.assertEqual(h.chats(), 1)

    def test_cancel_before_the_execution(self):
        h = self.harness()
        run_id = h.start().parts["run_id"]
        self.assertRefused(h.orch.run(run_id, is_cancelled=lambda: True),
                           orchestrator.CANCELLED_MESSAGE)
        self.assertNotIn("record_execution", [name for name, _, _ in h.gate.log])
        self.assertEqual(h.saved(run_id)["phase"], storage.PHASE_CHECKER)
        self.assertEqual(h.orch.run(run_id).status, orchestrator.OUTCOME_RESULT)

    def test_cancel_during_stage_1(self):
        h = self.harness()
        run_id = h.start().parts["run_id"]
        cancel = threading.Event()
        h.responder.hooks["answer"] = cancel.set
        outcome = h.orch.run(run_id, is_cancelled=cancel.is_set)
        kinds = h.responder.kinds()
        self.assertEqual((kinds["review"], kinds["second_look"], kinds["chairman"]), (0, 0, 0))
        self.assertEqual(outcome.status, orchestrator.OUTCOME_ERROR)
        # All 4 stage 1 records were handled before the stop: 4 of 10.
        self.assertEqual(outcome.sentences[0],
                         orchestrator.CANCEL_STOP_MESSAGE.format(done=4, total=10))
        saved = h.saved(run_id)
        self.assertEqual(saved["phase"], storage.PHASE_FINISHED)
        self.assertEqual(saved["council"]["status"], "aborted")
        self.assertEqual(len(h.ledger_lines()), 1 + 4)
        self.assertRefused(h.orch.run(run_id), orchestrator.RUN_USED_UP_MESSAGE)

    def one_shot(self, h, seconds):
        fired = []

        def hook():
            if not fired:
                fired.append(True)
                h.clock.advance(seconds)
        return hook

    def test_deadline_during_stage_1(self):
        h = self.harness()
        run_id = h.start().parts["run_id"]
        h.responder.hooks["answer"] = self.one_shot(h, 601)
        outcome = h.orch.run(run_id)
        kinds = h.responder.kinds()
        self.assertEqual((kinds["answer"], kinds["review"], kinds["second_look"],
                          kinds["chairman"]), (4, 0, 0, 0))
        self.assertEqual(outcome.sentences[0], orchestrator.DEADLINE_STOP_MESSAGE.format(
            seconds="600", done=4, total=10))
        saved = h.saved(run_id)
        self.assertEqual(saved["council"]["status"], "aborted")
        self.assertEqual(len(saved["council"]["calls"]), 4)
        # 1 pass line + 4 stage 1 lines, the crossing record's line included.
        self.assertEqual(len(h.ledger_lines()), 5)
        self.assertEqual(saved["costs"]["calls"], 5)

    def test_deadline_during_the_second_look(self):
        h = self.harness()
        run_id = h.start().parts["run_id"]
        h.responder.hooks["second_look"] = self.one_shot(h, 601)
        outcome = h.orch.run(run_id)
        kinds = h.responder.kinds()
        self.assertEqual((kinds["second_look"], kinds["review"], kinds["chairman"]), (1, 0, 0))
        self.assertEqual(outcome.sentences[0], orchestrator.DEADLINE_STOP_MESSAGE.format(
            seconds="600", done=5, total=10))
        self.assertEqual(len(h.ledger_lines()), 1 + 5)

    def test_deadline_between_stage_1_and_the_second_look(self):
        # The clock passes the deadline after the last stage 1 record was
        # checked, while the council assigns its labels: the check that opens
        # the stage 1 callable stops the run before the second look.
        h = self.harness()
        run_id = h.start().parts["run_id"]
        real = council.assign_labels

        def late(*args, **kwargs):
            h.clock.advance(601)
            return real(*args, **kwargs)

        with mock.patch.object(council, "assign_labels", side_effect=late):
            outcome = h.orch.run(run_id)
        kinds = h.responder.kinds()
        self.assertEqual((kinds["answer"], kinds["second_look"], kinds["review"],
                          kinds["chairman"]), (4, 0, 0, 0))
        # 4 answers done of the 10 planned.
        self.assertEqual(outcome.sentences[0], orchestrator.DEADLINE_STOP_MESSAGE.format(
            seconds="600", done=4, total=10))
        # 1 pass line + 4 stage 1 lines.
        self.assertEqual(len(h.ledger_lines()), 1 + 4)

    def test_deadline_during_stage_2(self):
        h = self.harness()
        run_id = h.start().parts["run_id"]
        h.responder.hooks["review"] = self.one_shot(h, 601)
        outcome = h.orch.run(run_id)
        kinds = h.responder.kinds()
        self.assertEqual((kinds["review"], kinds["chairman"]), (4, 0))
        self.assertEqual(outcome.status, orchestrator.OUTCOME_ERROR)
        # 4 answers + 1 second look + 4 reviews = 9 of 10.
        self.assertEqual(outcome.sentences[0], orchestrator.DEADLINE_STOP_MESSAGE.format(
            seconds="600", done=9, total=10))
        saved = h.saved(run_id)
        self.assertEqual(saved["council"]["status"], "aborted")
        self.assertEqual(sum(1 for c in saved["council"]["calls"] if c["stage"] == 2), 4)
        self.assertEqual(len(h.ledger_lines()), 1 + 9)

    def test_deadline_while_the_chairman_is_in_flight(self):
        h = self.harness()
        run_id = h.start().parts["run_id"]
        h.responder.hooks["chairman"] = self.one_shot(h, 601)
        outcome = h.orch.run(run_id)
        self.assertEqual(outcome.status, orchestrator.OUTCOME_RESULT, outcome)
        self.assertEqual(outcome.parts["answer"], "The council's answer is yes.")
        self.assertEqual(h.saved(run_id)["council"]["status"], "complete")


# -- Criterion 14: unexpected faults ------------------------------------------------
    def set_once(self, h, at):
        fired = []

        def hook():
            if not fired:
                fired.append(True)
                h.clock.now = at
        return hook

    def assertCompleted(self, h, outcome):
        self.assertEqual(outcome.status, orchestrator.OUTCOME_RESULT, outcome)
        self.assertEqual(outcome.parts["answer"], "The council's answer is yes.")
        kinds = h.responder.kinds()
        self.assertEqual((kinds["answer"], kinds["review"], kinds["second_look"],
                          kinds["chairman"]), (4, 4, 1, 1))

    def test_fractional_deadline_is_not_reached_early(self):
        # run_deadline_seconds 0.5: the deadline is NOW + 0.5 s. The clock moves
        # to NOW + 0.4 s at the first answer and stays there: 0.4 < 0.5, so every
        # stage runs and the run completes.
        h = self.harness(run_deadline_seconds="0.5")
        run_id = h.start().parts["run_id"]
        h.responder.hooks["answer"] = self.one_shot(h, 0.4)
        self.assertCompleted(h, h.orch.run(run_id))

    def test_fractional_deadline_stops_and_is_named_as_written(self):
        # The clock moves to NOW + 0.6 s at the first answer: 0.6 >= 0.5, so the
        # run stops after stage 1 (4 of its 10 council calls done), and the
        # sentence names the setting's value as 0.5, not a rounded 0 or 1.
        h = self.harness(run_deadline_seconds="0.5")
        run_id = h.start().parts["run_id"]
        h.responder.hooks["answer"] = self.one_shot(h, 0.6)
        outcome = h.orch.run(run_id)
        self.assertEqual(outcome.status, orchestrator.OUTCOME_ERROR, outcome)
        self.assertEqual(outcome.sentences[0], orchestrator.DEADLINE_STOP_MESSAGE.format(
            seconds="0.5", done=4, total=10))
        self.assertIn("0.5 seconds", outcome.sentences[0])
        kinds = h.responder.kinds()
        self.assertEqual((kinds["answer"], kinds["review"], kinds["chairman"]), (4, 0, 0))

    def test_deadline_stops_at_exactly_the_deadline(self):
        # The default deadline is NOW + 600 s. A clock reading of exactly that
        # stops the run after stage 1 (4 of 10 council calls done).
        h = self.harness()
        run_id = h.start().parts["run_id"]
        h.responder.hooks["answer"] = self.set_once(h, NOW + datetime.timedelta(seconds=600))
        outcome = h.orch.run(run_id)
        self.assertEqual(outcome.sentences[0], orchestrator.DEADLINE_STOP_MESSAGE.format(
            seconds="600", done=4, total=10))
        kinds = h.responder.kinds()
        self.assertEqual((kinds["answer"], kinds["review"], kinds["chairman"]), (4, 0, 0))

    def test_deadline_one_tick_before_does_not_stop(self):
        # One microsecond (the clock's smallest step) before NOW + 600 s, the
        # deadline has not been reached, so the run completes.
        h = self.harness()
        run_id = h.start().parts["run_id"]
        h.responder.hooks["answer"] = self.set_once(
            h, NOW + datetime.timedelta(seconds=600) - datetime.timedelta(microseconds=1))
        self.assertCompleted(h, h.orch.run(run_id))

    def test_deadline_past_the_end_of_the_calendar_is_no_deadline(self):
        # 300,000,000,000 s is about 9,506 years (/ 86,400 / 365.25): NOW (2026)
        # plus that is past 9999, the last year a date can hold. 10^20 s is more
        # days than a time span can hold at all. Both are accepted values, and
        # each gives a run that can never pass its deadline, so it completes.
        for text in ("300000000000", "100000000000000000000"):
            with self.subTest(text=text):
                h = self.harness(run_deadline_seconds=text)
                run_id = h.start().parts["run_id"]
                h.responder.hooks["answer"] = self.one_shot(h, 86400)
                self.assertCompleted(h, h.orch.run(run_id))
                again = h.orch.run(run_id)
                self.assertRefused(again, orchestrator.RUN_USED_UP_MESSAGE)


class TestUnexpectedFaults(Base):
    def test_fault_before_any_chat_call(self):
        h = self.harness()
        with mock.patch.object(costs, "estimate_run", side_effect=TypeError("synthetic")):
            outcome = h.start()
        self.assertEqual(outcome.status, orchestrator.OUTCOME_ERROR)
        self.assertEqual(outcome.sentences[0], fault("TypeError", spent=False))
        self.assertNotIn("Internal error", outcome.sentences[0])

    def test_fault_after_a_chat_call(self):
        h = self.harness()
        with mock.patch.object(costs, "run_total", side_effect=TypeError("synthetic")):
            outcome = h.start()
        self.assertEqual(h.chats(), 1)
        self.assertEqual(outcome.sentences[0], fault("TypeError", spent=True))

    def test_exception_out_of_run_council(self):
        h = self.harness()
        run_id = h.start().parts["run_id"]
        with mock.patch.object(council, "run_council", side_effect=RuntimeError("synthetic")):
            outcome = h.orch.run(run_id)
        self.assertEqual(outcome.status, orchestrator.OUTCOME_ERROR)
        self.assertEqual(outcome.sentences[0], fault("RuntimeError", spent=True))
        self.assertEqual(h.saved(run_id)["phase"], storage.PHASE_FINISHED)
        self.assertRefused(h.orch.run(run_id), orchestrator.RUN_USED_UP_MESSAGE)


# -- Criterion 15: the setting ----------------------------------------------------

class TestRunDeadlineSetting(unittest.TestCase):
    def load(self, text):
        env = {"HOME": "/home/example"}
        if text is not None:
            env[PREFIX + "RUN_DEADLINE_SECONDS"] = text
        return config.load_config(env)

    def test_default_and_bounds(self):
        self.assertEqual(self.load(None).run_deadline_seconds, 1200)
        self.assertEqual(self.load("0.5").run_deadline_seconds, 0.5)
        for text in ("0", "-5", "soon"):
            with self.subTest(text=text):
                with self.assertRaises(config.ConfigError) as caught:
                    self.load(text)
                self.assertIn("run_deadline_seconds", str(caught.exception))
        # The sentence never quotes the value it refused.
        for text in ("-5", "soon"):
            with self.assertRaises(config.ConfigError) as caught:
                self.load(text)
            self.assertNotIn(text, str(caught.exception))

    def test_declared_everywhere(self):
        setting = config.SETTINGS_BY_KEY["run_deadline_seconds"]
        self.assertEqual((setting.kind, setting.default, setting.above, setting.maximum),
                         (config.KIND_NUMBER, 1200.0, 0, None))
        with open(MANIFEST_PATH, encoding="utf-8") as handle:
            manifest = json.load(handle)
        option = manifest["userConfig"]["run_deadline_seconds"]
        self.assertEqual((option["type"], option["default"], option["min"]), ("number", 1200, 0))
        env = manifest["mcpServers"]["council"]["env"]
        self.assertEqual(env["CLAUDE_PLUGIN_OPTION_RUN_DEADLINE_SECONDS"],
                         "${user_config.run_deadline_seconds}")
        with open(README_PATH, encoding="utf-8") as handle:
            self.assertIn("run_deadline_seconds", handle.read())


# -- Criterion 31: the gate interface ----------------------------------------------

BAD_RETURNS = (None, False, 1, "")


class TestGateInterface(Base):
    def test_full_run_gate_calls_and_order(self):
        h = self.harness()
        run_id, outcome = self.full_run(h, checks=1)
        self.assertEqual(outcome.status, orchestrator.OUTCOME_RESULT, outcome)
        # (name, arguments, chat calls already sent when the gate was asked)
        self.assertEqual(h.gate.log, [
            ("create_run_record", (run_id, "session-1", 2), 0),
            ("record_pass", (run_id,), 0),
            ("record_pass", (run_id,), 1),
            ("record_execution", (run_id,), 2),
        ])

    def prepare(self, h, point):
        if point in ("create_run_record", "pass_at_start"):
            return None
        return h.start().parts["run_id"]

    def act(self, h, point, run_id):
        if point in ("create_run_record", "pass_at_start"):
            return h.start()
        if point == "pass_at_check":
            return h.check(run_id)
        return h.orch.run(run_id)

    POINTS = {"create_run_record": "create_run_record", "pass_at_start": "record_pass",
              "pass_at_check": "record_pass", "execution": "record_execution"}

    def test_each_point_refuses_raises_and_bad_returns(self):
        cases = [(GATE_REFUSAL, GATE_REFUSAL),
                 (RuntimeError("synthetic"), fault("RuntimeError", spent=False))]
        cases += [(bad, fault("GateReturnError", spent=False)) for bad in BAD_RETURNS]
        for point, name in self.POINTS.items():
            for reply, sentence in cases:
                with self.subTest(point=point, reply=reply):
                    h = self.harness()
                    run_id = self.prepare(h, point)
                    chats = h.chats()
                    h.gate.replies[name] = reply
                    outcome = self.act(h, point, run_id)
                    self.assertEqual(outcome.sentences[0], sentence)
                    self.assertNotEqual(outcome.status, orchestrator.OUTCOME_RESULT)
                    self.assertEqual(h.chats(), chats)
                    del h.gate.replies[name]
                    if point in ("create_run_record", "pass_at_start"):
                        self.assertNotIn("run_id", outcome.parts)
                        self.assertEqual(h.run_files(), [])
                    elif point == "pass_at_check":
                        self.assertEqual(h.check(run_id).parts["pass_number"], 2)
                    else:
                        self.assertRefused(h.orch.run(run_id), orchestrator.RUN_USED_UP_MESSAGE)

    def test_check_refused_at_the_gate_keeps_the_stored_estimate(self):
        # At a prompt price of 0.000001 a token the estimate grows with the
        # package: 40,000 more bytes are 10,000 more tokens, $0.01 more for each
        # of the 12 planned calls. A newer estimate kept after the refusal would
        # show in the saved run.
        h = self.harness(listing=model_list(prompt_price="0.000001"))
        started = h.start()
        run_id = started.parts["run_id"]
        h.gate.replies["record_pass"] = GATE_REFUSAL
        refused = h.check(run_id, h.package(content="y" * 40000))
        self.assertEqual(refused.sentences[0], GATE_REFUSAL)
        del h.gate.replies["record_pass"]
        outcome = h.orch.run(run_id)
        self.assertEqual(outcome.status, orchestrator.OUTCOME_RESULT, outcome)
        self.assertEqual(h.saved(run_id)["estimate"]["total"], started.parts["estimate"]["total"])

    def test_gate_calls_are_made_under_the_lock(self):
        for point, name in self.POINTS.items():
            with self.subTest(point=point):
                h = self.harness()
                run_id = self.prepare(h, point)
                h.gate.block_in = name
                h.gate.entered.clear()
                results = []
                thread = threading.Thread(target=lambda: results.append(self.act(h, point, run_id)))
                thread.start()
                self.assertTrue(h.gate.entered.wait(WAIT_SECONDS))
                self.assertRefused(h.start(session_id="session-2"), orchestrator.BUSY_MESSAGE)
                h.gate.release.set()
                thread.join(WAIT_SECONDS)
                self.assertEqual(results[0].status, orchestrator.OUTCOME_RESULT, results[0])


# -- Criterion 32: the unset key -------------------------------------------------

class TestUnsetKey(Base):
    def test_unset_key_wins_over_busy(self):
        h = self.harness()
        run_id = h.start().parts["run_id"]
        h.gate.block_in = "record_pass"
        thread = threading.Thread(target=lambda: h.check(run_id))
        thread.start()
        self.assertTrue(h.gate.entered.wait(WAIT_SECONDS))
        h.orch.config = config.load_config(make_env(h.tmp, {"openrouter_api_key": None}))
        log, models, chats = list(h.gate.log), h.fake.count("models"), h.chats()
        try:
            for outcome in (h.start(), h.check(run_id), h.orch.run(run_id)):
                self.assertRefused(outcome, orchestrator.API_KEY_UNSET_MESSAGE)
            self.assertEqual(h.gate.log, log)
            self.assertEqual(h.fake.count("models"), models)
        finally:
            h.gate.release.set()
            thread.join(WAIT_SECONDS)
        self.assertEqual(h.chats(), chats + 1)


# -- Criterion 34: named sentences ---------------------------------------------------

class TestNamedSentences(Base):
    NAMES = ("BUSY_MESSAGE", "RUN_NOT_HELD_MESSAGE", "RUN_USED_UP_MESSAGE",
             "MARK_AFTER_FAILED_PASS_MESSAGE", "MARKS_NOT_RECORDED_MESSAGE",
             "DEADLINE_STOP_MESSAGE", "CANCEL_STOP_MESSAGE", "INTERNAL_FAULT_MESSAGE",
             "CONDITIONAL_ANSWER_NOTE", "WRONG_ARGUMENT_TYPE_MESSAGE", "PASS_FAILED_MESSAGE",
             "API_KEY_UNSET_MESSAGE")

    def test_each_sentence_is_a_named_constant(self):
        for name in self.NAMES:
            with self.subTest(name=name):
                value = getattr(orchestrator, name)
                self.assertIsInstance(value, str)
                self.assertTrue(value.rstrip().endswith("."))
                self.assertNotIn("—", value)
        self.assertEqual(orchestrator.MARKS_NOT_RECORDED_MESSAGE,
                         "The marks were not recorded; those gaps stay open and will be "
                         "answered conditionally.")
        self.assertIn("openrouter_api_key", orchestrator.API_KEY_UNSET_MESSAGE)

    def test_wrong_argument_types(self):
        h = self.harness()
        self.assertRefused(h.start(session_id=7),
                           orchestrator.WRONG_ARGUMENT_TYPE_MESSAGE.format(name="session_id"))
        self.assertRefused(h.check(None),
                           orchestrator.WRONG_ARGUMENT_TYPE_MESSAGE.format(name="run_id"))
        self.assertRefused(h.orch.run(b"id"),
                           orchestrator.WRONG_ARGUMENT_TYPE_MESSAGE.format(name="run_id"))
        self.assertEqual(h.gate.log, [])
        self.assertEqual(h.chats(), 0)



# -- Kind and model per ledger line; bytes and times per saved call -------------

CHAIR_ONLY = "lab-x/chair-only"
CHECK_ONLY = "lab-y/check-only"
RESPONDER_KIND = {"answer": costs.CALL_ANSWER, "review": costs.CALL_REVIEW,
                  "chairman": costs.CALL_CHAIRMAN, "pass": costs.CALL_CHECKER_PASS,
                  "second_look": costs.CALL_SECOND_LOOK}


def sent_bytes(request):
    """The UTF-8 bytes of every message text the fake transport received."""
    return sum(len(m["content"].encode("utf-8")) for m in request.json["messages"])


class TestLedgerKindAndSavedCallFields(Base):
    def apart(self):
        """A harness whose chairman and checker models are not council members."""
        listing = model_list() + [{"id": m, "pricing": {"prompt": "0", "completion": "0.000001"}}
                                  for m in (CHAIR_ONLY, CHECK_ONLY)]
        h = self.harness(listing=listing, chairman_model=CHAIR_ONLY, checker_model=CHECK_ONLY)
        for model in (CHAIR_ONLY, CHECK_ONLY):
            h.fake.script_chat(model, *([h.responder] * 20))
        return h

    def test_each_kind_writes_its_kind_and_the_model_it_was_sent_to(self):
        h = self.apart()
        run_id, outcome = self.full_run(h, checks=1)
        self.assertEqual(outcome.status, orchestrator.OUTCOME_RESULT, outcome)
        expected = collections.Counter({("checker_pass", CHECK_ONLY): 2,
                                        ("second_look", CHECK_ONLY): 1,
                                        ("chairman", CHAIR_ONLY): 1})
        for model in MEMBERS:
            expected[("answer", model)] += 1
            expected[("review", model)] += 1
        lines = h.ledger_lines()
        self.assertEqual(collections.Counter((l["kind"], l["model"]) for l in lines), expected)
        # The requests the fake received, by the kind of prompt and the model.
        received = collections.Counter((RESPONDER_KIND[k], m) for k, m in h.responder.log)
        self.assertEqual(received, expected)
        self.assertEqual([(l["kind"], l["model"]) for l in lines[:2]],
                         [("checker_pass", CHECK_ONLY)] * 2)
        with open(h.cfg.ledger_path, encoding="utf-8") as handle:
            for raw in handle:
                pairs = json.loads(raw, object_pairs_hook=list)
                self.assertEqual([key for key, _ in pairs],
                                 ["at", "cost", "estimated", "byok", "kind", "model"])

    def test_saved_run_holds_the_bytes_and_times_of_every_call(self):
        h = self.apart()
        run_id, outcome = self.full_run(h, checks=1)
        self.assertEqual(outcome.status, orchestrator.OUTCOME_RESULT, outcome)
        saved = h.saved(run_id)
        sent = collections.defaultdict(set)
        for request in h.fake.requests_of("chat"):
            sent[Responder.classify(request.json)].add(sent_bytes(request))
        passes = saved["checker"]["passes"]
        look = saved["checker"]["second_look"]
        calls = saved["council"]["calls"]
        self.assertEqual((len(passes), len(calls)), (2, 9))
        # Both passes sent the same package, so one byte count for the two.
        self.assertEqual({p["prompt_bytes"] for p in passes}, sent["pass"])
        self.assertEqual({look["prompt_bytes"]}, sent["second_look"])
        for kind in ("answer", "review", "chairman"):
            self.assertEqual({c["prompt_bytes"] for c in calls
                              if RESPONDER_KIND[kind] == orchestrator.CALL_KIND_BY_STAGE_ROLE[
                                  (c["stage"], c["role"])]}, sent[kind])
        # The harness clock stands at 2026-11-25 12:00:00 UTC throughout the run.
        for record in passes + [look] + calls:
            self.assertEqual((record["started_at"], record["finished_at"]),
                             ("2026-11-25T12:00:00+00:00", "2026-11-25T12:00:00+00:00"))

    def test_checker_calls_read_the_orchestrator_clock(self):
        h = self.harness()
        with mock.patch.object(checker, "run_pass", side_effect=checker.run_pass) as passes, \
                mock.patch.object(checker, "second_look", side_effect=checker.second_look) as looks:
            run_id, outcome = self.full_run(h, checks=1)
        self.assertEqual(outcome.status, orchestrator.OUTCOME_RESULT, outcome)
        self.assertEqual((passes.call_count, looks.call_count), (2, 1))
        for call in passes.call_args_list + looks.call_args_list:
            self.assertIs(call.kwargs["clock"], h.clock)


if __name__ == "__main__":
    unittest.main()
