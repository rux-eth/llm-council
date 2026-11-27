"""Tests for backend/gate.py: the gate key, gate records and their clean-up,
the tool server's ticket check and its three gate functions, and the two
lifetime settings.

Standard library only. Runs on Python 3.9 and later. Every test uses a
made-up key, an injected clock where time matters, and a temporary folder
for gate state. No network, no Claude session, nothing read or written
outside the temporary folders.
"""

import hashlib
import hmac
import json
import os
import shutil
import stat
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from backend import config  # noqa: E402
from backend import gate  # noqa: E402

MANIFEST_PATH = os.path.join(REPO_ROOT, ".claude-plugin", "plugin.json")
README_PATH = os.path.join(REPO_ROOT, "README.md")

# Made-up keys. FAKE_KEY has 24 + 32 = 56 characters.
FAKE_KEY = "sk-or-v1-gate-test-FAKE-0123456789abcdef0123456789abcdef"
OTHER_KEY = "sk-or-v1-gate-test-OTHER-fedcba9876543210fedcba98765432"
KEY_40 = "sk-or-v1-" + "a" * 31  # 9 + 31 = 40 characters
KEY_41 = "sk-or-v1-" + "a" * 32  # 9 + 32 = 41 characters

PREFIX = "CLAUDE_PLUGIN_OPTION_"
DATA_ENV = "CLAUDE_PLUGIN_DATA"

SESSION_A = "session-a-0000-1111"
SESSION_B = "session-b-2222-3333"
PROMPT_1 = "prompt-1-4444"
RUN_1 = "20261126T120000Z-0123456789abcdef"
RUN_2 = "20261126T120500Z-fedcba9876543210"
TOOL_USE_1 = "toolu_test_0001"
TOOL_USE_2 = "toolu_test_0002"
START, CHECK, RUN = "council_start", "council_check", "council_run"

# Written by hand from the settings table: defaults and upper bounds.
TICKET_LIFETIME = 600
RUN_LIFETIME = 3600
TICKET_BOUND = 3600
RUN_BOUND = 86400


class Clock(object):
    def __init__(self, now):
        self.now = now

    def __call__(self):
        return self.now


def make_env(data_dir, key=FAKE_KEY, **options):
    env = {DATA_ENV: data_dir, "HOME": data_dir}
    if key is not None:
        env[PREFIX + "OPENROUTER_API_KEY"] = key
    for name, value in options.items():
        env[PREFIX + name.upper()] = value
    return env


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False).encode("utf-8")


def expected_gate_key(api_key):
    # RFC 5869 section 2, written out here: Extract with the fixed salt, then one
    # Expand block (32 octets is exactly one SHA-256 output, counter byte 0x01).
    prk = hmac.new(b"llm-council/gate/salt/v1", api_key.encode("utf-8"), hashlib.sha256).digest()
    return hmac.new(prk, b"llm-council/gate/key/v1" + b"\x01", hashlib.sha256).digest()


def expected_name(kind, ids):
    return "%s-%s.json" % (kind, hashlib.sha256(canonical(list(ids))).hexdigest())


def put_record(folder, kind, ids, body, api_key=FAKE_KEY):
    """Write a record with its tag computed here, not by the gate."""
    tag = hmac.new(expected_gate_key(api_key), canonical(body), hashlib.sha256).hexdigest()
    if not os.path.isdir(folder):
        os.makedirs(folder)
    path = os.path.join(folder, expected_name(kind, ids))
    with open(path, "w", encoding="utf-8") as handle:
        json.dump({"body": body, "tag": tag}, handle)
    return path


def read_doc(path):
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def ticket_body(tool_use_id, tool, session, issued, run_id=None, version=1):
    body = {"v": version, "kind": "ticket", "session_id": session, "issued_at": issued,
            "tool_use_id": tool_use_id, "tool": tool}
    if run_id is not None:
        body["run_id"] = run_id
    return body


def pending_body(session, prompt, issued):
    return {"v": 1, "kind": "pending", "session_id": session, "issued_at": issued,
            "prompt_id": prompt}


def run_body(run_id, session, issued, ceiling=2, used=0, executed=False):
    return {"v": 1, "kind": "run", "session_id": session, "issued_at": issued, "run_id": run_id,
            "pass_ceiling": ceiling, "passes_used": used, "executed": executed}


def is_gate_answer(value):
    return value is True or (isinstance(value, str) and value != "")


class GateCase(unittest.TestCase):
    def setUp(self):
        self.data = tempfile.mkdtemp()
        self.addCleanup(self._remove)
        self.folder = os.path.join(self.data, "gate")
        # A whole second taken from the real clock plus a quarter: mtimes of files
        # written now stay close to the injected clock.
        self.base = int(time.time())
        self.clock = Clock(self.base + 0.25)

    def _remove(self):
        for root, dirs, _ in os.walk(self.data):
            for name in dirs:
                os.chmod(os.path.join(root, name), 0o700)
        shutil.rmtree(self.data, ignore_errors=True)

    def server(self, key=FAKE_KEY, **options):
        return gate.ServerGate(make_env(self.data, key, **options), clock=self.clock)

    def names(self):
        return sorted(os.listdir(self.folder)) if os.path.isdir(self.folder) else []

    def markers(self):
        return [name for name in self.names() if name.endswith(".used")]

    def put_ticket(self, tool_use_id, tool, session=SESSION_A, run_id=None, issued=None,
                   api_key=FAKE_KEY, version=1):
        issued = self.base if issued is None else issued
        return put_record(self.folder, "ticket", [tool_use_id],
                          ticket_body(tool_use_id, tool, session, issued, run_id, version), api_key)


# -- Key derivation --------------------------------------------------------


class TestKeyDerivation(unittest.TestCase):
    # Hand-copied from RFC 5869, Appendix A.1 to A.3 (the SHA-256 cases).
    def test_rfc5869_case_1(self):
        ikm = bytes.fromhex("0b" * 22)
        salt = bytes.fromhex("000102030405060708090a0b0c")
        info = bytes.fromhex("f0f1f2f3f4f5f6f7f8f9")
        prk = gate.hkdf_extract(salt, ikm)
        self.assertEqual(prk, bytes.fromhex(
            "077709362c2e32df0ddc3f0dc47bba63"
            "90b6c73bb50f9c3122ec844ad7c2b3e5"))
        self.assertEqual(gate.hkdf_expand(prk, info, 42), bytes.fromhex(
            "3cb25f25faacd57a90434f64d0362f2a"
            "2d2d0a90cf1a5a4c5db02d56ecc4c5bf"
            "34007208d5b887185865"))

    def test_rfc5869_case_2(self):
        ikm = bytes(range(0x00, 0x50))
        salt = bytes(range(0x60, 0xb0))
        info = bytes(range(0xb0, 0x100))
        prk = gate.hkdf_extract(salt, ikm)
        self.assertEqual(prk, bytes.fromhex(
            "06a6b88c5853361a06104c9ceb35b45c"
            "ef760014904671014a193f40c15fc244"))
        self.assertEqual(gate.hkdf_expand(prk, info, 82), bytes.fromhex(
            "b11e398dc80327a1c8e7f78c596a4934"
            "4f012eda2d4efad8a050cc4c19afa97c"
            "59045a99cac7827271cb41c65e590e09"
            "da3275600c2f09b8367793a9aca3db71"
            "cc30c58179ec3e87c14c01d5c1f3434f"
            "1d87"))

    def test_rfc5869_case_3_empty_salt_and_info(self):
        ikm = bytes.fromhex("0b" * 22)
        prk = gate.hkdf_extract(b"", ikm)
        self.assertEqual(prk, bytes.fromhex(
            "19ef24a32c717b167f33a91d6f648bdf"
            "96596776afdb6377ac434c1c293ccb04"))
        self.assertEqual(gate.hkdf_expand(prk, b"", 42), bytes.fromhex(
            "8da4e775a563c18f715f802a063c5a31"
            "b8a11f5c5ee1879ec3454e5f3c738d2d"
            "9d201395faa4b61a96c8"))

    def test_gate_key_uses_the_fixed_salt_label_and_length(self):
        key = gate.derive_gate_key(FAKE_KEY)
        self.assertEqual(len(key), 32)
        self.assertEqual(key, expected_gate_key(FAKE_KEY))
        self.assertNotEqual(gate.derive_gate_key(OTHER_KEY), key)

    def test_minimum_key_length_is_41(self):
        self.assertEqual(gate.MIN_KEY_LENGTH, 41)
        self.assertEqual(len(KEY_40), 40)
        self.assertEqual(len(KEY_41), 41)
        self.assertIs(gate.key_is_usable(KEY_40), False)
        self.assertIs(gate.key_is_usable(KEY_41), True)
        self.assertIs(gate.key_is_usable(None), False)


class TestTagComparison(GateCase):
    def test_tag_verification_goes_through_compare_digest(self):
        put_record(self.folder, "pending", [SESSION_A, PROMPT_1],
                   pending_body(SESSION_A, PROMPT_1, self.base))
        with mock.patch.object(gate.hmac, "compare_digest", wraps=hmac.compare_digest) as spy:
            status, body = gate.read_record(
                self.folder, "pending", [SESSION_A, PROMPT_1], gate.derive_gate_key(FAKE_KEY),
                {"session_id": SESSION_A, "prompt_id": PROMPT_1}, RUN_LIFETIME, self.clock())
        self.assertEqual(status, gate.STATUS_OK)
        self.assertTrue(spy.called)


# -- Records, names, modes -------------------------------------------------


class TestRecordForms(GateCase):
    def test_run_record_name_body_tag_and_modes(self):
        clock = Clock(1900000000.25)  # floor: 1,900,000,000
        server = gate.ServerGate(make_env(self.data), clock=clock)
        self.assertIs(server.create_run_record(RUN_1, SESSION_A, 2), True)
        name = expected_name("run", [RUN_1])
        self.assertEqual(self.names(), [name])
        doc = read_doc(os.path.join(self.folder, name))
        self.assertEqual(doc["body"], run_body(RUN_1, SESSION_A, 1900000000))
        self.assertIs(type(doc["body"]["issued_at"]), int)
        self.assertEqual(doc["tag"], hmac.new(expected_gate_key(FAKE_KEY), canonical(doc["body"]),
                                              hashlib.sha256).hexdigest())
        self.assertEqual(stat.S_IMODE(os.stat(self.folder).st_mode), 0o700)
        self.assertEqual(stat.S_IMODE(os.stat(os.path.join(self.folder, name)).st_mode), 0o600)

    def test_name_forms(self):
        self.assertEqual(gate.record_name("pending", [SESSION_A, PROMPT_1]),
                         expected_name("pending", [SESSION_A, PROMPT_1]))
        self.assertEqual(gate.record_name("ticket", [TOOL_USE_1]),
                         expected_name("ticket", [TOOL_USE_1]))
        # Joining as a list keeps ("a", "bc") apart from ("ab", "c").
        self.assertNotEqual(gate.record_name("pending", ["a", "bc"]),
                            gate.record_name("pending", ["ab", "c"]))

    def test_marker_mode(self):
        server = self.server()
        put_record(self.folder, "ticket", [TOOL_USE_1], ticket_body(TOOL_USE_1, START, SESSION_A, self.base))
        self.assertIsInstance(server.consume_ticket(START, TOOL_USE_1, None), gate.TicketAccepted)
        marker = os.path.join(self.folder, expected_name("ticket", [TOOL_USE_1]) + ".used")
        self.assertEqual(stat.S_IMODE(os.stat(marker).st_mode), 0o600)

    def test_record_is_absent_on_every_kind_of_doubt(self):
        key = gate.derive_gate_key(FAKE_KEY)
        identity = {"session_id": SESSION_A, "prompt_id": PROMPT_1}
        ids = [SESSION_A, PROMPT_1]

        def status():
            return gate.read_record(self.folder, "pending", ids, key, identity, RUN_LIFETIME,
                                    self.clock())[0]

        os.makedirs(self.folder)
        self.assertEqual(status(), gate.STATUS_ABSENT)
        path = put_record(self.folder, "pending", ids, pending_body(SESSION_A, PROMPT_1, self.base))
        self.assertEqual(status(), gate.STATUS_OK)
        put_record(self.folder, "pending", ids, pending_body(SESSION_A, PROMPT_1, self.base), OTHER_KEY)
        self.assertEqual(status(), gate.STATUS_INVALID)
        body = dict(pending_body(SESSION_A, PROMPT_1, self.base), v=2)
        put_record(self.folder, "pending", ids, body)
        self.assertEqual(status(), gate.STATUS_INVALID)
        body = dict(pending_body(SESSION_A, PROMPT_1, self.base), kind="run")
        put_record(self.folder, "pending", ids, body)
        self.assertEqual(status(), gate.STATUS_INVALID)
        put_record(self.folder, "pending", ids, pending_body(SESSION_B, PROMPT_1, self.base))
        self.assertEqual(status(), gate.STATUS_INVALID)
        with open(path, "w") as handle:
            handle.write("not json")
        self.assertEqual(status(), gate.STATUS_INVALID)
        # Age 3,600 equals the lifetime: expired.
        put_record(self.folder, "pending", ids, pending_body(SESSION_A, PROMPT_1, self.base - 3600))
        self.clock.now = self.base
        self.assertEqual(status(), gate.STATUS_EXPIRED)


# -- Server gate functions -------------------------------------------------


class TestGateFunctions(GateCase):
    def test_gate_pass_is_true(self):
        self.assertIs(gate.GATE_PASS, True)

    def test_create_records_zero_passes_in_memory_and_on_file(self):
        server = self.server()
        self.assertIs(server.create_run_record(RUN_1, SESSION_A, 2), gate.GATE_PASS)
        doc = read_doc(os.path.join(self.folder, expected_name("run", [RUN_1])))
        self.assertEqual(doc["body"]["passes_used"], 0)
        self.assertIs(doc["body"]["executed"], False)
        self.assertEqual(server.remembered(RUN_1)["passes_used"], 0)
        self.assertIs(server.remembered(RUN_1)["executed"], False)

    def test_create_refuses_an_existing_run(self):
        server = self.server()
        self.assertIs(server.create_run_record(RUN_1, SESSION_A, 2), True)
        self.assertEqual(server.create_run_record(RUN_1, SESSION_A, 2), gate.REFUSE_RUN_EXISTS)
        # A new instance finds the file.
        self.assertEqual(self.server().create_run_record(RUN_1, SESSION_B, 1), gate.REFUSE_RUN_EXISTS)

    def test_create_refuses_bad_arguments(self):
        server = self.server()
        for args in ((None, SESSION_A, 2), ("", SESSION_A, 2), (5, SESSION_A, 2),
                     (RUN_1, None, 2), (RUN_1, "", 2), (RUN_1, SESSION_A, 0),
                     (RUN_1, SESSION_A, -1), (RUN_1, SESSION_A, True), (RUN_1, SESSION_A, 2.0),
                     (RUN_1, SESSION_A, "2"), (RUN_1, SESSION_A, None)):
            with self.subTest(args=args):
                self.assertEqual(server.create_run_record(*args), gate.REFUSE_BAD_ARGUMENT)
        self.assertEqual(self.names(), [])
        self.assertEqual(server.record_pass(None), gate.REFUSE_BAD_ARGUMENT)
        self.assertEqual(server.record_execution(""), gate.REFUSE_BAD_ARGUMENT)

    def test_passes_up_to_the_ceiling(self):
        server = self.server()
        server.create_run_record(RUN_1, SESSION_A, 2)
        self.assertIs(server.record_pass(RUN_1), True)
        self.assertIs(server.record_pass(RUN_1), True)
        self.assertEqual(server.record_pass(RUN_1), gate.REFUSE_PASS_CEILING)
        doc = read_doc(os.path.join(self.folder, expected_name("run", [RUN_1])))
        self.assertEqual(doc["body"]["passes_used"], 2)

    def test_pass_after_execution_and_second_execution(self):
        server = self.server()
        server.create_run_record(RUN_1, SESSION_A, 3)
        self.assertIs(server.record_pass(RUN_1), True)
        self.assertIs(server.record_execution(RUN_1), True)
        self.assertEqual(server.record_pass(RUN_1), gate.REFUSE_PASS_AFTER_EXECUTION)
        self.assertEqual(server.record_execution(RUN_1), gate.REFUSE_SECOND_EXECUTION)

    def test_execution_at_the_ceiling_is_allowed_once(self):
        server = self.server()
        server.create_run_record(RUN_1, SESSION_A, 1)
        self.assertIs(server.record_pass(RUN_1), True)
        self.assertIs(server.record_execution(RUN_1), True)

    def test_unknown_and_expired_runs_are_refused(self):
        server = self.server()
        self.assertEqual(server.record_pass(RUN_1), gate.REFUSE_RUN_UNKNOWN)
        self.assertEqual(server.record_execution(RUN_1), gate.REFUSE_RUN_UNKNOWN)
        server.create_run_record(RUN_1, SESSION_A, 3)
        # Issue time is the floor of base + 0.25, that is base. Age just under 3,600: allowed.
        self.clock.now = self.base + 3600 - 0.001
        self.assertIs(server.record_pass(RUN_1), True)
        # Age exactly 3,600: past the lifetime.
        self.clock.now = self.base + 3600
        self.assertEqual(server.record_pass(RUN_1), gate.REFUSE_RUN_UNKNOWN)
        self.assertEqual(server.record_execution(RUN_1), gate.REFUSE_RUN_UNKNOWN)
        # A fresh instance, reading the file only, says the same.
        self.assertEqual(self.server().record_pass(RUN_1), gate.REFUSE_RUN_UNKNOWN)

    def test_failed_write_refuses_and_the_lost_step_is_not_granted_later(self):
        # The gate puts mode 0o700 back on its folder on every call, so the write
        # failure is forced at the record write itself.
        def failing_write():
            return mock.patch.object(gate, "write_record", side_effect=OSError("forced by the test"))

        server = self.server()
        server.create_run_record(RUN_1, SESSION_A, 2)
        self.assertIs(server.record_pass(RUN_1), True)
        with failing_write():
            self.assertEqual(server.record_pass(RUN_1), gate.REFUSE_STATE_WRITE)
        self.assertEqual(server.record_pass(RUN_1), gate.REFUSE_PASS_CEILING)
        with failing_write():
            self.assertEqual(server.record_execution(RUN_1), gate.REFUSE_STATE_WRITE)
        self.assertEqual(server.record_execution(RUN_1), gate.REFUSE_SECOND_EXECUTION)
        with failing_write():
            self.assertEqual(server.create_run_record(RUN_2, SESSION_A, 2), gate.REFUSE_STATE_WRITE)
        self.assertEqual(server.create_run_record(RUN_2, SESSION_A, 2), gate.REFUSE_RUN_EXISTS)

    def test_folder_mode_is_put_back(self):
        server = self.server()
        server.create_run_record(RUN_1, SESSION_A, 2)
        os.chmod(self.folder, 0o755)
        self.assertIs(server.record_pass(RUN_1), True)
        self.assertEqual(stat.S_IMODE(os.stat(self.folder).st_mode), 0o700)

    def test_key_and_settings_refusals(self):
        self.assertEqual(self.server(key=None).create_run_record(RUN_1, SESSION_A, 2),
                         gate.REFUSE_MISSING_KEY)
        self.assertEqual(self.server(key=KEY_40).create_run_record(RUN_1, SESSION_A, 2),
                         gate.REFUSE_MISSING_KEY)
        refusal = self.server(run_lifetime_seconds="5").record_pass(RUN_1)
        self.assertTrue(refusal.startswith(gate.REFUSE_SETTINGS), refusal)
        self.assertIn("run_lifetime_seconds", refusal)
        self.assertIs(self.server(key=KEY_41).create_run_record(RUN_1, SESSION_A, 2), True)

    def test_every_answer_is_gate_pass_or_a_sentence(self):
        server = self.server()
        answers = [
            server.create_run_record(RUN_1, SESSION_A, 1),
            server.create_run_record(RUN_1, SESSION_A, 1),
            server.create_run_record(None, SESSION_A, 1),
            server.record_pass(RUN_1), server.record_pass(RUN_1),
            server.record_execution(RUN_1), server.record_execution(RUN_1),
            server.record_pass(RUN_1), server.record_pass(RUN_2), server.record_execution(RUN_2),
            self.server(key=None).record_pass(RUN_1),
        ]
        for answer in answers:
            self.assertTrue(is_gate_answer(answer), repr(answer))
            self.assertIsNot(answer, None)
            self.assertIsNot(answer, False)


class TestConcurrency(GateCase):
    ROUNDS = 40

    def race(self, function):
        barrier = threading.Barrier(2)
        results = []
        lock = threading.Lock()

        def worker():
            barrier.wait()
            outcome = function()
            with lock:
                results.append(outcome)

        threads = [threading.Thread(target=worker) for _ in range(2)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(30)
        return results

    def test_two_passes_at_ceiling_minus_one(self):
        for round_number in range(self.ROUNDS):
            run_id = "%s-%d" % (RUN_1, round_number)
            server = self.server()
            server.create_run_record(run_id, SESSION_A, 2)
            self.assertIs(server.record_pass(run_id), True)
            results = self.race(lambda: server.record_pass(run_id))
            self.assertEqual(sorted(results, key=repr), sorted([True, gate.REFUSE_PASS_CEILING], key=repr))
            self.assertEqual(server.remembered(run_id)["passes_used"], 2)
            doc = read_doc(os.path.join(self.folder, expected_name("run", [run_id])))
            self.assertEqual(doc["body"]["passes_used"], 2)

    def test_lock_is_held_through_the_file_write(self):
        # The record on file must be written before the lock is let go, or two
        # writes can land in the wrong order and a restarted server reads the older.
        server = self.server()
        held = []
        real_write = gate.write_record

        def watching_write(*args):
            held.append(server._lock.locked())
            return real_write(*args)

        with mock.patch.object(gate, "write_record", side_effect=watching_write):
            self.assertIs(server.create_run_record(RUN_1, SESSION_A, 2), True)
            self.assertIs(server.record_pass(RUN_1), True)
            self.assertIs(server.record_execution(RUN_1), True)
        self.assertEqual(held, [True, True, True])

    def test_two_executions(self):
        for round_number in range(self.ROUNDS):
            run_id = "%s-%d" % (RUN_2, round_number)
            server = self.server()
            server.create_run_record(run_id, SESSION_A, 2)
            results = self.race(lambda: server.record_execution(run_id))
            self.assertEqual(sorted(results, key=repr),
                             sorted([True, gate.REFUSE_SECOND_EXECUTION], key=repr))


class TestServerMemory(GateCase):
    def test_old_record_copied_back_grants_nothing_more(self):
        server = self.server()
        server.create_run_record(RUN_1, SESSION_A, 2)
        path = os.path.join(self.folder, expected_name("run", [RUN_1]))
        with open(path, "rb") as handle:
            old = handle.read()
        self.assertIs(server.record_pass(RUN_1), True)
        self.assertIs(server.record_pass(RUN_1), True)
        self.assertIs(server.record_execution(RUN_1), True)
        with open(path, "wb") as handle:
            handle.write(old)
        self.assertEqual(server.record_pass(RUN_1), gate.REFUSE_PASS_AFTER_EXECUTION)
        self.assertEqual(server.record_execution(RUN_1), gate.REFUSE_SECOND_EXECUTION)

    def test_old_record_copied_back_before_execution(self):
        server = self.server()
        server.create_run_record(RUN_1, SESSION_A, 1)
        path = os.path.join(self.folder, expected_name("run", [RUN_1]))
        with open(path, "rb") as handle:
            old = handle.read()
        self.assertIs(server.record_pass(RUN_1), True)
        with open(path, "wb") as handle:
            handle.write(old)
        self.assertEqual(server.record_pass(RUN_1), gate.REFUSE_PASS_CEILING)

    def test_memory_takes_the_stricter_ceiling_and_issue_time(self):
        server = self.server()
        server.create_run_record(RUN_1, SESSION_A, 3)
        # A record on file with a lower ceiling and an earlier issue time, signed by hand.
        put_record(self.folder, "run", [RUN_1], run_body(RUN_1, SESSION_A, self.base - 10, ceiling=1))
        self.assertIs(server.record_pass(RUN_1), True)
        self.assertEqual(server.record_pass(RUN_1), gate.REFUSE_PASS_CEILING)
        self.assertEqual(server.remembered(RUN_1)["issued_at"], self.base - 10)


class TestRestart(GateCase):
    def test_new_instance_reads_the_file(self):
        first = self.server()
        first.create_run_record(RUN_1, SESSION_A, 1)
        self.assertIs(first.record_pass(RUN_1), True)
        self.put_ticket(TOOL_USE_1, CHECK, run_id=RUN_1)
        second = self.server()
        accepted = second.consume_ticket(CHECK, TOOL_USE_1, RUN_1)
        self.assertEqual(accepted, gate.TicketAccepted(CHECK, SESSION_A, RUN_1))
        self.assertEqual(second.record_pass(RUN_1), gate.REFUSE_PASS_CEILING)


# -- Server ticket check ---------------------------------------------------


class TestTicketCheck(GateCase):
    def test_valid_start_ticket_is_accepted_once(self):
        server = self.server()
        self.put_ticket(TOOL_USE_1, START)
        self.assertEqual(server.consume_ticket(START, TOOL_USE_1, None),
                         gate.TicketAccepted(START, SESSION_A, None))
        self.assertEqual(server.consume_ticket(START, TOOL_USE_1, None), gate.REFUSE_TICKET_USED)

    def test_no_ticket(self):
        server = self.server()
        self.assertEqual(server.consume_ticket(START, TOOL_USE_1, None), gate.REFUSE_NO_TICKET)
        self.assertEqual(self.markers(), [])

    def test_call_after_a_hook_deny_has_no_ticket(self):
        payload = json.dumps({
            "hook_event_name": "PreToolUse", "session_id": SESSION_A, "prompt_id": PROMPT_1,
            "tool_use_id": TOOL_USE_1, "permission_mode": "bypassPermissions",
            "tool_name": gate.FULL_NAME_PREFIX + CHECK, "tool_input": {"run_id": RUN_1},
        }).encode("utf-8")
        output = gate.pre_tool_use(payload, make_env(self.data), clock=self.clock)
        self.assertEqual(output["hookSpecificOutput"]["permissionDecision"], "deny")
        self.assertEqual(self.server().consume_ticket(CHECK, TOOL_USE_1, RUN_1), gate.REFUSE_NO_TICKET)

    def test_missing_tool_use_id(self):
        server = self.server()
        self.put_ticket(TOOL_USE_1, START)
        self.assertEqual(server.consume_ticket(START, None, None), gate.REFUSE_NO_TOOL_USE_ID)
        self.assertEqual(server.consume_ticket(START, "", None), gate.REFUSE_NO_TOOL_USE_ID)
        self.assertEqual(self.markers(), [])

    def test_bad_tag_version_kind_and_identity(self):
        server = self.server()
        path = self.put_ticket(TOOL_USE_1, START, api_key=OTHER_KEY)
        self.assertEqual(server.consume_ticket(START, TOOL_USE_1, None), gate.REFUSE_TICKET_INVALID)
        self.put_ticket(TOOL_USE_1, START, version=2)
        self.assertEqual(server.consume_ticket(START, TOOL_USE_1, None), gate.REFUSE_TICKET_INVALID)
        # The body altered after signing.
        self.put_ticket(TOOL_USE_1, START)
        doc = read_doc(path)
        doc["body"]["session_id"] = SESSION_B
        with open(path, "w") as handle:
            json.dump(doc, handle)
        self.assertEqual(server.consume_ticket(START, TOOL_USE_1, None), gate.REFUSE_TICKET_INVALID)
        # A pending authorization put in a ticket's place.
        put_record(self.folder, "ticket", [TOOL_USE_1], pending_body(SESSION_A, PROMPT_1, self.base))
        self.assertEqual(server.consume_ticket(START, TOOL_USE_1, None), gate.REFUSE_TICKET_INVALID)
        # A valid ticket for another call copied under this call's name.
        put_record(self.folder, "ticket", [TOOL_USE_1],
                   ticket_body(TOOL_USE_2, START, SESSION_A, self.base))
        self.assertEqual(server.consume_ticket(START, TOOL_USE_1, None), gate.REFUSE_TICKET_INVALID)
        self.assertEqual(self.markers(), [])

    def test_ticket_for_another_tool_use_id(self):
        server = self.server()
        self.put_ticket(TOOL_USE_1, START)
        self.assertEqual(server.consume_ticket(START, TOOL_USE_2, None), gate.REFUSE_NO_TICKET)

    def test_expired_ticket(self):
        server = self.server()
        self.put_ticket(TOOL_USE_1, START)
        self.put_ticket(TOOL_USE_2, START)
        # Issued at base; age 600 equals the default lifetime.
        self.clock.now = self.base + 600
        self.assertEqual(server.consume_ticket(START, TOOL_USE_1, None), gate.REFUSE_TICKET_EXPIRED)
        self.clock.now = self.base + 600 - 0.001
        self.assertIsInstance(server.consume_ticket(START, TOOL_USE_2, None), gate.TicketAccepted)

    def test_ticket_for_another_tool(self):
        server = self.server()
        server.create_run_record(RUN_1, SESSION_A, 2)
        self.put_ticket(TOOL_USE_1, START)
        self.assertEqual(server.consume_ticket(CHECK, TOOL_USE_1, RUN_1), gate.REFUSE_TICKET_OTHER_TOOL)
        self.put_ticket(TOOL_USE_2, CHECK, run_id=RUN_1)
        self.assertEqual(server.consume_ticket(RUN, TOOL_USE_2, RUN_1), gate.REFUSE_TICKET_OTHER_TOOL)
        self.assertEqual(self.markers(), [])

    def test_ticket_for_another_run_id(self):
        server = self.server()
        server.create_run_record(RUN_1, SESSION_A, 2)
        server.create_run_record(RUN_2, SESSION_A, 2)
        self.put_ticket(TOOL_USE_1, CHECK, run_id=RUN_1)
        self.assertEqual(server.consume_ticket(CHECK, TOOL_USE_1, RUN_2), gate.REFUSE_TICKET_OTHER_RUN)
        self.put_ticket(TOOL_USE_2, START)
        self.assertEqual(server.consume_ticket(START, TOOL_USE_2, RUN_1), gate.REFUSE_TICKET_OTHER_RUN)
        self.assertEqual(self.markers(), [])

    def test_run_record_checks(self):
        server = self.server()
        self.put_ticket(TOOL_USE_1, CHECK, run_id=RUN_1)
        self.assertEqual(server.consume_ticket(CHECK, TOOL_USE_1, RUN_1), gate.REFUSE_RUN_UNKNOWN)
        self.server().create_run_record(RUN_1, SESSION_B, 2)
        self.assertEqual(server.consume_ticket(CHECK, TOOL_USE_1, RUN_1), gate.REFUSE_RUN_OTHER_SESSION)
        # An expired run: issued 3,600 seconds before the clock.
        put_record(self.folder, "run", [RUN_2], run_body(RUN_2, SESSION_A, self.base - 3600))
        self.put_ticket(TOOL_USE_2, RUN, run_id=RUN_2)
        self.clock.now = self.base
        self.assertEqual(server.consume_ticket(RUN, TOOL_USE_2, RUN_2), gate.REFUSE_RUN_UNKNOWN)
        self.assertEqual(self.markers(), [])

    def test_accepting_a_check_ticket_moves_no_count(self):
        server = self.server()
        server.create_run_record(RUN_1, SESSION_A, 2)
        path = os.path.join(self.folder, expected_name("run", [RUN_1]))
        with open(path, "rb") as handle:
            before = handle.read()
        self.put_ticket(TOOL_USE_1, CHECK, run_id=RUN_1)
        self.assertIsInstance(server.consume_ticket(CHECK, TOOL_USE_1, RUN_1), gate.TicketAccepted)
        with open(path, "rb") as handle:
            self.assertEqual(handle.read(), before)
        self.assertEqual(server.remembered(RUN_1)["passes_used"], 0)

    def test_settings_error_and_missing_key(self):
        self.put_ticket(TOOL_USE_1, START)
        refusal = self.server(ticket_lifetime_seconds="10").consume_ticket(START, TOOL_USE_1, None)
        self.assertTrue(refusal.startswith(gate.REFUSE_SETTINGS), refusal)
        self.assertIn("ticket_lifetime_seconds", refusal)
        self.assertEqual(self.server(key=None).consume_ticket(START, TOOL_USE_1, None),
                         gate.REFUSE_MISSING_KEY)
        self.assertEqual(self.server(key=KEY_40).consume_ticket(START, TOOL_USE_1, None),
                         gate.REFUSE_MISSING_KEY)
        self.assertEqual(self.markers(), [])

    def test_key_of_41_characters_is_accepted(self):
        self.put_ticket(TOOL_USE_1, START, api_key=KEY_41)
        self.assertIsInstance(self.server(key=KEY_41).consume_ticket(START, TOOL_USE_1, None),
                              gate.TicketAccepted)

    def test_malformed_call(self):
        server = self.server()
        self.assertEqual(server.consume_ticket(CHECK, TOOL_USE_1, None), gate.REFUSE_MALFORMED_CALL)
        self.assertEqual(server.consume_ticket("council_ping", TOOL_USE_1, None),
                         gate.REFUSE_MALFORMED_CALL)

    def test_two_sessions_share_one_folder(self):
        server = self.server()
        server.create_run_record(RUN_1, SESSION_A, 2)
        self.put_ticket(TOOL_USE_1, CHECK, session=SESSION_B, run_id=RUN_1)
        self.assertEqual(server.consume_ticket(CHECK, TOOL_USE_1, RUN_1), gate.REFUSE_RUN_OTHER_SESSION)
        self.put_ticket(TOOL_USE_2, START, session=SESSION_B)
        self.assertEqual(server.consume_ticket(START, TOOL_USE_2, None),
                         gate.TicketAccepted(START, SESSION_B, None))


TICKET_DRIVER = r'''
import json, sys
sys.path.insert(0, sys.argv[1])
from backend import gate
server = gate.ServerGate(json.loads(sys.argv[2]))
sys.stdout.write("ready\n")
sys.stdout.flush()
sys.stdin.readline()
result = server.consume_ticket("council_start", sys.argv[3], None)
sys.stdout.write("accepted\n" if isinstance(result, gate.TicketAccepted) else "refused\n")
'''


class TestTicketTwoProcesses(GateCase):
    def test_exactly_one_process_wins(self):
        env = json.dumps(make_env(self.data))
        for round_number in range(5):
            tool_use_id = "%s-%d" % (TOOL_USE_1, round_number)
            self.put_ticket(tool_use_id, START, issued=int(time.time()))
            procs = [subprocess.Popen([sys.executable, "-I", "-c", TICKET_DRIVER, REPO_ROOT, env,
                                       tool_use_id],
                                      stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                      stderr=subprocess.PIPE)
                     for _ in range(2)]
            for proc in procs:
                self.assertEqual(proc.stdout.readline(), b"ready\n")
            for proc in procs:
                proc.stdin.write(b"go\n")
                proc.stdin.flush()
            outcomes = []
            for proc in procs:
                out, err = proc.communicate(timeout=30)
                self.assertEqual(err, b"")
                outcomes.append(out.strip())
            self.assertEqual(sorted(outcomes), [b"accepted", b"refused"])


# -- Clean-up --------------------------------------------------------------


class TestCleanUp(GateCase):
    def clean(self, now):
        gate.clean_up(self.folder, gate.derive_gate_key(FAKE_KEY), now)

    def age_file(self, path, seconds):
        when = self.clock() - seconds
        os.utime(path, (when, when))

    def test_consumed_unexpired_records_stay(self):
        path = put_record(self.folder, "pending", [SESSION_A, PROMPT_1],
                          pending_body(SESSION_A, PROMPT_1, self.base))
        open(path + ".used", "w").close()
        self.clean(self.clock())
        self.assertTrue(os.path.exists(path))
        self.assertTrue(os.path.exists(path + ".used"))
        # Older than the current lifetime but younger than the bound: kept.
        path2 = put_record(self.folder, "pending", [SESSION_B, PROMPT_1],
                           pending_body(SESSION_B, PROMPT_1, self.base - 7200))
        open(path2 + ".used", "w").close()
        self.clean(self.clock())
        self.assertTrue(os.path.exists(path2))
        self.assertTrue(os.path.exists(path2 + ".used"))

    def test_records_past_the_bound_go_with_their_markers(self):
        now = self.base + 0.25
        cases = [
            # (kind, ids, body, kept): 86,400 is the bound for pending and run records,
            # 3,600 for tickets; removal needs an age greater than the bound.
            ("pending", [SESSION_A, "p-old"], pending_body(SESSION_A, "p-old", self.base - 86401), False),
            ("pending", [SESSION_A, "p-edge"], pending_body(SESSION_A, "p-edge", self.base - 86400), True),
            ("run", ["r-old"], run_body("r-old", SESSION_A, self.base - 86401), False),
            ("run", ["r-edge"], run_body("r-edge", SESSION_A, self.base - 86400), True),
            ("ticket", ["t-old"], ticket_body("t-old", START, SESSION_A, self.base - 3601), False),
            ("ticket", ["t-edge"], ticket_body("t-edge", START, SESSION_A, self.base - 3600), True),
            ("ticket", ["t-day"], ticket_body("t-day", START, SESSION_A, self.base - 7200), False),
        ]
        paths = []
        for kind, ids, body, kept in cases:
            path = put_record(self.folder, kind, ids, body)
            open(path + ".used", "w").close()
            paths.append((path, kept))
        # At the clock "base" the edge records are exactly at their bound and stay;
        # a quarter of a second later they are past it and go.
        self.clean(self.base)
        for path, kept in paths:
            with self.subTest(path=os.path.basename(path)):
                self.assertEqual(os.path.exists(path), kept)
                self.assertEqual(os.path.exists(path + ".used"), kept)
        self.clean(now)
        for path, _ in paths:
            self.assertFalse(os.path.exists(path))

    def test_unverifiable_records_orphan_markers_and_temporary_files_go_by_mtime(self):
        bad = put_record(self.folder, "run", ["r-bad"], run_body("r-bad", SESSION_A, self.base),
                         OTHER_KEY)
        orphan = os.path.join(self.folder, expected_name("pending", [SESSION_A, "gone"]) + ".used")
        open(orphan, "w").close()
        ticket_orphan = os.path.join(self.folder, expected_name("ticket", ["gone"]) + ".used")
        open(ticket_orphan, "w").close()
        temp = os.path.join(self.folder, expected_name("run", ["r-tmp"]) + ".0a1b2c3d.tmp")
        open(temp, "w").close()
        self.age_file(bad, 86399)
        self.age_file(orphan, 86399)
        self.age_file(ticket_orphan, 3599)
        self.age_file(temp, 86399)
        self.clean(self.clock())
        for path in (bad, orphan, ticket_orphan, temp):
            self.assertTrue(os.path.exists(path), path)
        self.age_file(bad, 86401)
        self.age_file(orphan, 86401)
        self.age_file(ticket_orphan, 3601)
        self.age_file(temp, 86401)
        self.clean(self.clock())
        for path in (bad, orphan, ticket_orphan, temp):
            self.assertFalse(os.path.exists(path), path)

    def test_names_outside_the_gate_forms_are_never_deleted(self):
        os.makedirs(self.folder)
        hexes = "a" * 64
        names = ["notes.txt", "pending-abc.json", "run-%s.json.bak" % hexes,
                 "run-%s.json" % ("A" * 64), "other-%s.json" % hexes,
                 "ticket-%s.json.0a1b2c3d.tmp.x" % hexes, "ticket-%s.json.used.used" % hexes,
                 "ticket-%s.json.0A1B2C3D.tmp" % hexes]
        for name in names:
            path = os.path.join(self.folder, name)
            open(path, "w").close()
            self.age_file(path, 10 ** 7)
        outside = os.path.join(self.data, "pending-%s.json" % hexes)
        open(outside, "w").close()
        self.age_file(outside, 10 ** 7)
        self.clean(self.clock())
        self.assertEqual(self.names(), sorted(names))
        self.assertTrue(os.path.exists(outside))

    def test_server_clean_up_keeps_a_consumed_pending_authorization(self):
        path = put_record(self.folder, "pending", [SESSION_A, PROMPT_1],
                          pending_body(SESSION_A, PROMPT_1, self.base - 7200))
        open(path + ".used", "w").close()
        self.put_ticket(TOOL_USE_1, START)
        self.server().consume_ticket(START, TOOL_USE_1, None)
        self.assertTrue(os.path.exists(path))
        self.assertTrue(os.path.exists(path + ".used"))


# -- Secrecy ---------------------------------------------------------------


class TestSecrecy(GateCase):
    def secrets(self):
        gate_key = expected_gate_key(FAKE_KEY)
        return [FAKE_KEY.encode("utf-8"), FAKE_KEY.encode("utf-8").hex().encode("ascii"),
                gate_key, gate_key.hex().encode("ascii")]

    def test_no_key_in_state_or_sentences(self):
        env = make_env(self.data)
        expansion = json.dumps({
            "hook_event_name": "UserPromptExpansion", "command_name": "llm-council:council",
            "expansion_type": "slash_command", "command_source": "plugin",
            "session_id": SESSION_A, "prompt_id": PROMPT_1}).encode("utf-8")
        self.assertIs(gate.prompt_expansion(expansion, env, clock=self.clock), True)
        start = json.dumps({
            "hook_event_name": "PreToolUse", "session_id": SESSION_A, "prompt_id": PROMPT_1,
            "tool_use_id": TOOL_USE_1, "permission_mode": "default",
            "tool_name": gate.FULL_NAME_PREFIX + START, "tool_input": {}}).encode("utf-8")
        outputs = [gate.pre_tool_use(start, env, clock=self.clock)]
        self.assertEqual(outputs[0]["hookSpecificOutput"]["permissionDecision"], "allow")
        server = gate.ServerGate(env, clock=self.clock)
        answers = [server.consume_ticket(START, TOOL_USE_1, None),
                   server.create_run_record(RUN_1, SESSION_A, 2), server.record_pass(RUN_1)]
        check = json.loads(start.decode("utf-8"))
        check.update(tool_name=gate.FULL_NAME_PREFIX + CHECK, tool_input={"run_id": RUN_1},
                     tool_use_id=TOOL_USE_2)
        outputs.append(gate.pre_tool_use(json.dumps(check).encode("utf-8"), env, clock=self.clock))
        answers.append(server.consume_ticket(CHECK, TOOL_USE_2, RUN_1))
        blobs = [json.dumps(o).encode("utf-8") for o in outputs]
        blobs += [repr(a).encode("utf-8") for a in answers]
        for root, _, files in os.walk(self.data):
            for name in files:
                blobs.append(name.encode("utf-8"))
                with open(os.path.join(root, name), "rb") as handle:
                    blobs.append(handle.read())
        blobs += [value.encode("utf-8") for name, value in vars(gate).items()
                  if isinstance(value, str) and name.isupper()]
        for secret in self.secrets():
            for blob in blobs:
                self.assertNotIn(secret, blob)

    def test_sentences_never_mention_the_key_length_or_form(self):
        for name, value in vars(gate).items():
            if name.startswith(("REASON_", "REFUSE_")):
                with self.subTest(name=name):
                    self.assertTrue(value.endswith("."), value)
                    self.assertNotIn("41", value)
                    self.assertNotIn("characters", value)
                    self.assertNotIn("—", value)


# -- Settings and README ---------------------------------------------------


class TestLifetimeSettings(unittest.TestCase):
    def load(self, **options):
        env = {"HOME": "/home/example"}
        for name, value in options.items():
            env[PREFIX + name.upper()] = value
        return config.load_config(env)

    def test_defaults(self):
        loaded = self.load()
        self.assertEqual(loaded.ticket_lifetime_seconds, 600)
        self.assertEqual(loaded.run_lifetime_seconds, 3600)
        self.assertIs(type(loaded.ticket_lifetime_seconds), int)

    def test_bounds(self):
        for key, good, bad in (("ticket_lifetime_seconds", ("30", "3600"), ("29", "3601", "600.5")),
                               ("run_lifetime_seconds", ("60", "86400"), ("59", "86401", "0"))):
            for text in good:
                with self.subTest(key=key, text=text):
                    self.assertEqual(getattr(self.load(**{key: text}), key), int(text))
            for text in bad:
                with self.subTest(key=key, text=text):
                    with self.assertRaises(config.ConfigError) as caught:
                        self.load(**{key: text})
                    self.assertIn(key, str(caught.exception))

    def test_manifest(self):
        with open(MANIFEST_PATH, encoding="utf-8") as handle:
            manifest = json.load(handle)
        options = manifest["userConfig"]
        self.assertEqual((options["ticket_lifetime_seconds"]["type"],
                          options["ticket_lifetime_seconds"]["default"],
                          options["ticket_lifetime_seconds"]["min"],
                          options["ticket_lifetime_seconds"]["max"]), ("number", 600, 30, 3600))
        self.assertEqual((options["run_lifetime_seconds"]["type"],
                          options["run_lifetime_seconds"]["default"],
                          options["run_lifetime_seconds"]["min"],
                          options["run_lifetime_seconds"]["max"]), ("number", 3600, 60, 86400))
        env = manifest["mcpServers"]["council"]["env"]
        self.assertEqual(env["CLAUDE_PLUGIN_OPTION_TICKET_LIFETIME_SECONDS"],
                         "${user_config.ticket_lifetime_seconds}")
        self.assertEqual(env["CLAUDE_PLUGIN_OPTION_RUN_LIFETIME_SECONDS"],
                         "${user_config.run_lifetime_seconds}")


class TestReadme(unittest.TestCase):
    def test_known_limits_and_settings(self):
        with open(README_PATH, encoding="utf-8") as handle:
            text = handle.read()
        self.assertIn(
            "Known limit: code you install can answer the council's Yes/No prompt for you. A "
            "PermissionRequest hook that approves requests, or a mod that approves tool calls "
            "(possible on an account without managed settings and outside a Team or Enterprise "
            "organization), lets a council run that Claude started go ahead with no prompt, and "
            "the run spends money. Such a mod can also let a paid call through after the gate "
            "refused it; the tool server then refuses that call, because the gate issued no "
            "ticket for it.", text)
        self.assertIn(
            "Calls made from Code Mode have not been tested; if Claude Code reports them "
            "differently, the council tools refuse them rather than run without your approval.",
            text)
        self.assertIn("`ticket_lifetime_seconds`", text)
        self.assertIn("`run_lifetime_seconds`", text)
        self.assertNotIn("—", text)


# -- Tags of the wrong length or nearly right --------------------------------


def put_record_with_tag(folder, kind, ids, body, tag):
    """Write a record with a valid body and the tag given here."""
    if not os.path.isdir(folder):
        os.makedirs(folder)
    path = os.path.join(folder, expected_name(kind, ids))
    with open(path, "w", encoding="utf-8") as handle:
        json.dump({"body": body, "tag": tag}, handle)
    return path


def right_tag(body, api_key=FAKE_KEY):
    return hmac.new(expected_gate_key(api_key), canonical(body), hashlib.sha256).hexdigest()


def wrong_tags(body, api_key=FAKE_KEY):
    """(label, tag) pairs that are each one small step from the right tag."""
    right = right_tag(body, api_key)
    # The right tag is 64 lowercase hex characters; the changed last character
    # is "0", or "1" when the right one is already "0".
    changed = right[:-1] + ("1" if right[-1] == "0" else "0")
    return [
        ("empty", ""),                                   # 0 characters
        ("without its last character", right[:-1]),      # 63 characters
        ("last character changed", changed),             # 64 characters, one differs
        ("plus one character", right + "0"),             # 65 characters
        ("first 16 characters only", right[:16]),        # 16 characters
        ("null", None),
        ("a number", 0),
        ("a list holding the right tag", [right]),
    ]


class TestNearlyRightTags(GateCase):
    def test_ticket_with_a_nearly_right_tag_is_refused(self):
        body = ticket_body(TOOL_USE_1, START, SESSION_A, self.base)
        server = self.server()
        for label, tag in wrong_tags(body):
            put_record_with_tag(self.folder, "ticket", [TOOL_USE_1], body, tag)
            self.assertEqual(server.consume_ticket(START, TOOL_USE_1, None),
                             gate.REFUSE_TICKET_INVALID, label)
            self.assertEqual(self.markers(), [], label)
        # The same body with its right tag is accepted, so the refusals above come from the tag.
        put_record_with_tag(self.folder, "ticket", [TOOL_USE_1], body, right_tag(body))
        self.assertIsInstance(server.consume_ticket(START, TOOL_USE_1, None), gate.TicketAccepted)

    def test_run_record_with_a_nearly_right_tag_is_absent(self):
        body = run_body(RUN_1, SESSION_A, self.base)
        for index, (label, tag) in enumerate(wrong_tags(body)):
            put_record_with_tag(self.folder, "run", [RUN_1], body, tag)
            tool_use_id = "toolu_tag_%d" % index
            self.put_ticket(tool_use_id, CHECK, run_id=RUN_1)
            server = self.server()
            self.assertEqual(server.consume_ticket(CHECK, tool_use_id, RUN_1),
                             gate.REFUSE_RUN_UNKNOWN, label)
            self.assertEqual(server.record_pass(RUN_1), gate.REFUSE_RUN_UNKNOWN, label)
            self.assertEqual(server.record_execution(RUN_1), gate.REFUSE_RUN_UNKNOWN, label)
            self.assertIsNone(server.remembered(RUN_1), label)
        self.assertEqual(self.markers(), [])
        put_record_with_tag(self.folder, "run", [RUN_1], body, right_tag(body))
        self.assertIs(self.server().record_pass(RUN_1), True)


class TestRunIdentityInTheStricterRead(GateCase):
    def test_record_of_another_run_under_this_name_is_refused(self):
        # A valid record of RUN_2, signed with the right key, under RUN_1's file name.
        put_record(self.folder, "run", [RUN_1], run_body(RUN_2, SESSION_A, self.base))
        server = self.server()
        self.assertEqual(server.record_pass(RUN_1), gate.REFUSE_RUN_UNKNOWN)
        self.assertEqual(server.record_execution(RUN_1), gate.REFUSE_RUN_UNKNOWN)
        self.assertIsNone(server.remembered(RUN_1))
        self.assertFalse(os.path.exists(os.path.join(self.folder, expected_name("run", [RUN_2]))))


# -- Record names that are not regular files ---------------------------------

FORMS = ("fifo", "directory", "symbolic link")


class TestNonRegularRecordNames(GateCase):
    def setUp(self):
        super().setUp()
        os.makedirs(self.folder)
        self.outside = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.outside, True)

    def place(self, form, kind, ids, body):
        """Put a non-regular entry at the record's name. The link points to a
        valid record of the same name kept outside the gate folder."""
        path = os.path.join(self.folder, expected_name(kind, ids))
        if form == "fifo":
            os.mkfifo(path, 0o600)
        elif form == "directory":
            os.mkdir(path)
            open(os.path.join(path, "inside.txt"), "w").close()
        else:
            os.symlink(put_record(self.outside, kind, ids, body), path)
        return path

    def bounded(self, function, *args):
        """Call in a thread so that a blocking open fails the test instead of stalling it."""
        box = []
        worker = threading.Thread(target=lambda: box.append(function(*args)), daemon=True)
        worker.start()
        worker.join(10)
        self.assertFalse(worker.is_alive(), "the gate blocked on a record name")
        return box[0]

    def test_ticket_name(self):
        for index, form in enumerate(FORMS):
            tool_use_id = "toolu_form_%d" % index
            self.place(form, "ticket", [tool_use_id],
                       ticket_body(tool_use_id, START, SESSION_A, self.base))
            server = self.server()
            self.assertEqual(self.bounded(server.consume_ticket, START, tool_use_id, None),
                             gate.REFUSE_STATE_UNREADABLE, form)
            self.assertEqual(self.markers(), [], form)

    def test_run_name(self):
        for index, form in enumerate(FORMS):
            run_id = "20261126T120000Z-%016x" % index
            self.place(form, "run", [run_id], run_body(run_id, SESSION_A, self.base))
            tool_use_id = "toolu_form_%d" % index
            self.put_ticket(tool_use_id, CHECK, run_id=run_id)
            server = self.server()
            self.assertEqual(self.bounded(server.consume_ticket, CHECK, tool_use_id, run_id),
                             gate.REFUSE_STATE_UNREADABLE, form)
            self.assertEqual(self.bounded(server.create_run_record, run_id, SESSION_A, 2),
                             gate.REFUSE_STATE_UNREADABLE, form)
            self.assertEqual(self.bounded(server.record_pass, run_id),
                             gate.REFUSE_STATE_UNREADABLE, form)
            self.assertEqual(self.bounded(server.record_execution, run_id),
                             gate.REFUSE_STATE_UNREADABLE, form)
            # The lock is free afterwards: another run on the same instance goes ahead.
            other = "run-other-%d" % index
            self.assertIs(self.bounded(server.create_run_record, other, SESSION_A, 2), True, form)
            self.assertIs(self.bounded(server.record_pass, other), True, form)
        self.assertEqual(self.markers(), [])

    def test_clean_up_returns_and_keeps_what_it_should(self):
        placed = []
        for index, form in enumerate(FORMS):
            prompt = "prompt-form-%d" % index
            placed.append((form, self.place(form, "pending", [SESSION_A, prompt],
                                            pending_body(SESSION_A, prompt, self.base))))
            placed.append((form, self.place(form, "run", ["run-form-%d" % index],
                                            run_body("run-form-%d" % index, SESSION_A, self.base))))
            placed.append((form, self.place(form, "ticket", ["toolu_form_%d" % index],
                                            ticket_body("toolu_form_%d" % index, START, SESSION_A,
                                                        self.base))))
        gate_key = expected_gate_key(FAKE_KEY)
        # Within the bounds nothing is removed.
        self.bounded(gate.clean_up, self.folder, gate_key, self.clock())
        for form, path in placed:
            self.assertTrue(os.path.lexists(path), form)
        # Past the larger bound (86,400 + 10 seconds) an unreadable entry may go by its own
        # modification time, but a directory and its content, and a link's target, stay.
        self.bounded(gate.clean_up, self.folder, gate_key, self.base + RUN_BOUND + 10)
        for form, path in placed:
            if form == "directory":
                self.assertTrue(os.path.exists(os.path.join(path, "inside.txt")))
        self.assertEqual(len(os.listdir(self.outside)), 3)


class TestLinkedGateFolder(GateCase):
    def test_a_gate_folder_that_is_a_link_is_refused_and_not_followed(self):
        outside = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, outside, True)
        os.chmod(outside, 0o755)
        open(os.path.join(outside, "keep.txt"), "w").close()
        # A valid start ticket, and one issued past the ticket bound (3,600 + 10 seconds ago)
        # that clean-up would remove if it ran there.
        put_record(outside, "ticket", [TOOL_USE_1], ticket_body(TOOL_USE_1, START, SESSION_A, self.base))
        put_record(outside, "ticket", [TOOL_USE_2],
                   ticket_body(TOOL_USE_2, START, SESSION_A, self.base - TICKET_BOUND - 10))
        before = sorted(os.listdir(outside))
        os.makedirs(self.data, exist_ok=True)
        os.symlink(outside, self.folder)
        server = self.server()
        self.assertEqual(server.consume_ticket(START, TOOL_USE_1, None), gate.REFUSE_STATE_UNREADABLE)
        self.assertEqual(server.create_run_record(RUN_1, SESSION_A, 2), gate.REFUSE_STATE_UNREADABLE)
        self.assertEqual(server.record_pass(RUN_1), gate.REFUSE_STATE_UNREADABLE)
        self.assertEqual(server.record_execution(RUN_1), gate.REFUSE_STATE_UNREADABLE)
        self.assertEqual(stat.S_IMODE(os.stat(outside).st_mode), 0o755)
        self.assertEqual(sorted(os.listdir(outside)), before)
        self.assertTrue(os.path.islink(self.folder))



class TestRunIdForm(unittest.TestCase):
    def test_run_id_of_another_form_is_malformed_before_any_file_is_read(self):
        # No gate folder is configured: any check that reached a file would get
        # another refusal than the malformed-call one.
        server = gate.ServerGate({"CLAUDE_PLUGIN_OPTION_OPENROUTER_API_KEY": FAKE_KEY})
        for run_id in ("run-1", RUN_1 + "\n", RUN_1.upper(), "../" + RUN_1, RUN_1 + "0", ""):
            for tool in (CHECK, RUN):
                self.assertEqual(server.consume_ticket(tool, TOOL_USE_1, run_id),
                                 gate.REFUSE_MALFORMED_CALL, run_id)
        self.assertNotEqual(server.consume_ticket(CHECK, TOOL_USE_1, RUN_1),
                            gate.REFUSE_MALFORMED_CALL)


class TestModelStartedReason(unittest.TestCase):
    def test_reason_says_that_nothing_runs_without_an_answer(self):
        self.assertTrue(gate.REASON_MODEL_STARTED.endswith(
            "typing /llm-council:council. If nobody answers, nothing runs."))


if __name__ == "__main__":
    unittest.main()
