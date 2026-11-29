"""Tests for OpenRouter's credit and limit refusals: which refusals stop a run,
which are booked at zero in the spend ledger, and that OpenRouter's key
identifier is scrubbed from everything stored or returned.

No network: the only transport is the fake in tests/fake_openrouter.py. Every
identifier and key here is made up. Expected sentences and figures are
written out by hand.
"""

import datetime
import decimal
import json
import os
import shutil
import sys
import tempfile
import unittest

TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(TESTS_DIR)
for _path in (REPO_ROOT, TESTS_DIR):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import netguard  # noqa: E402,F401
import fake_openrouter as fo  # noqa: E402
import test_mcp_server as mt  # noqa: E402
import test_orchestrator as ot  # noqa: E402
from backend import costs, openrouter, orchestrator  # noqa: E402

SERVER = mt.load_server_module()

CREDITS_SENTENCE = (
    "OpenRouter refused a call because the account's credit cannot cover it, so the run was "
    "stopped and no further call was sent; add credits to the OpenRouter account or lower "
    "max_output_tokens in the plugin's settings for llm-council, then start a new run.")
KEY_LIMIT_SENTENCE = (
    "OpenRouter refused a call because the API key's credit limit is used up, so the run was "
    "stopped and no further call was sent; raise the key's limit on OpenRouter or wait for it "
    "to reset, then start a new run.")
BUDGET_SENTENCE = (
    "OpenRouter refused a call because a budget set on OpenRouter is used up, so the run was "
    "stopped and no further call was sent; raise that budget or wait for it to reset, then "
    "start a new run.")
STOPPED_SENTENCE = (
    "This run was stopped because OpenRouter refused a call for lack of credit or a spent "
    "limit, so it cannot be checked or run again. Start a new run once the credit or the "
    "limit allows.")
REFUSED_LEDGER_SENTENCE = (
    "Recorded a call that OpenRouter refused before it reached a model, at $0, in the spend "
    "ledger.")
RETRY_AFTER_SENTENCE = ("OpenRouter asked to wait 30 seconds (Retry-After); the client does "
                        "not retry.")

# The five refusals that stop a run, with the sentence each gives.
STOPS = (
    (402, "openrouter_credits", "credits", CREDITS_SENTENCE),
    (402, "openrouter_key_limit", "key_limit", KEY_LIMIT_SENTENCE),
    (403, "openrouter_key_limit", "key_limit", KEY_LIMIT_SENTENCE),
    (403, "openrouter_guardrail_budget", "budget", BUDGET_SENTENCE),
    (403, "openrouter_workspace_budget", "budget", BUDGET_SENTENCE),
)
IN_FLIGHT = "openrouter_in_flight_budget"
MODERATION = {"reasons": ["synthetic"], "flagged_input": "synthetic text",
              "provider_name": "example", "model_slug": "lab-a/one"}

# A made-up key identifier of the real shape: 64 hex characters after
# /workspaces/default/keys/.
HEX = "0f" * 32
IDENTIFIER = "/workspaces/default/keys/" + HEX
LINKED = ("Synthetic refusal: add credits, see https://openrouter.ai" + IDENTIFIER
          + " for this key.")

NOW = datetime.datetime(2026, 11, 25, 12, 0, 0, tzinfo=datetime.timezone.utc)


def clock():
    return NOW


def limit_reply(status, source, message="Synthetic refusal.", headers=None, extra=None):
    metadata = None if source is None else {"limit_source": source}
    if extra is not None:
        metadata = dict(metadata or {}, **extra)
    return fo.error_reply(status, message, metadata=metadata, headers=headers)


def failure(status, source, kind=openrouter.KIND_HTTP_STATUS):
    metadata = None if source is None else {"limit_source": source}
    return openrouter.Failure(kind, "Synthetic refusal.", http_status=status,
                              error_metadata=metadata)


def record_of(fail=None, cost=None, model="lab-a/one"):
    ok = fail is None
    return openrouter.ChatResult(
        model=model, ok=ok, content="text" if ok else None, finish_reason="stop" if ok else None,
        usage=None if cost is None else {"cost": cost}, cost=cost, reasoning_details=None,
        failure=fail).as_dict()


# -- The table and its two predicates -----------------------------------------------

class TestRefusalTable(unittest.TestCase):
    def test_each_stop_gives_its_cause_in_both_forms(self):
        for status, source, cause, _ in STOPS:
            with self.subTest(status=status, source=source):
                item = failure(status, source)
                self.assertEqual(openrouter.limit_refusal(item), cause)
                self.assertEqual(openrouter.limit_refusal(record_of(item)["failure"]), cause)
                self.assertTrue(openrouter.refused_unpaid(item))
                self.assertTrue(openrouter.refused_unpaid(record_of(item)["failure"]))

    def test_the_in_flight_refusal_is_unpaid_but_no_stop(self):
        item = failure(402, IN_FLIGHT)
        self.assertIsNone(openrouter.limit_refusal(item))
        self.assertTrue(openrouter.refused_unpaid(item))

    def test_others_are_neither(self):
        others = (
            failure(403, None), failure(403, "openrouter_something_else"), failure(402, None),
            failure(500, None), failure(401, "openrouter_credits"),
            failure(402, "openrouter_credits", kind=openrouter.KIND_ERROR_IN_BODY),
            openrouter.Failure(openrouter.KIND_TIMEOUT, "Synthetic timeout."),
            openrouter.Failure(openrouter.KIND_HTTP_STATUS, "Synthetic.", http_status=402,
                               error_metadata={"limit_source": 7}),
            # The words of a credit refusal with no metadata decide nothing.
            openrouter.Failure(openrouter.KIND_HTTP_STATUS,
                               "This request requires more credits.", http_status=402,
                               error_message="This request requires more credits."),
            None, "openrouter_credits", {}, {"kind": "http_status"},
        )
        for item in others:
            with self.subTest(item=item):
                self.assertIsNone(openrouter.limit_refusal(item))
                self.assertFalse(openrouter.refused_unpaid(item))

    def test_a_client_failure_carries_the_cause(self):
        fake = fo.FakeOpenRouter().script_chat(
            "lab-a/one", limit_reply(402, "openrouter_credits",
                                     extra={"reason": "weight_exceeds_budget"}))
        result = openrouter.chat_completion(
            "lab-a/one", [{"role": "user", "content": "q"}], api_key=ot.KEY, timeout=30,
            max_output_tokens=100, transport=fake)
        self.assertEqual(openrouter.limit_refusal(result.failure), "credits")
        self.assertEqual(fake.count("chat"), 1)


# -- The stop ----------------------------------------------------------------------

class TestStopOnAPass(ot.Base):
    def test_each_refusal_on_pass_one_stops_the_run(self):
        for status, source, _, sentence in STOPS:
            with self.subTest(status=status, source=source):
                h = self.harness()
                h.responder.checker_replies = [limit_reply(status, source)]
                outcome = h.start()
                self.assertEqual(outcome.status, orchestrator.OUTCOME_ERROR, outcome)
                self.assertEqual(outcome.sentences[0], sentence)
                self.assertNotIn(orchestrator.PASS_FAILED_MESSAGE, outcome.sentences)
                for part in ("run_id", "cost", "saved_path", "pass_reason"):
                    self.assertIn(part, outcome.parts)
                self.assertEqual(h.chats(), 1)
                run_id = outcome.parts["run_id"]
                gate_calls = len(h.gate.log)
                self.assertRefused(h.check(run_id), STOPPED_SENTENCE)
                self.assertRefused(h.orch.run(run_id), STOPPED_SENTENCE)
                self.assertEqual(h.chats(), 1)
                self.assertEqual(len(h.gate.log), gate_calls)

    def test_a_stop_on_a_later_pass(self):
        h = self.harness()
        h.responder.checker_replies = [ot.TWO_GAPS, limit_reply(403, "openrouter_workspace_budget")]
        run_id = h.start().parts["run_id"]
        outcome = h.check(run_id)
        self.assertEqual(outcome.sentences[0], BUDGET_SENTENCE)
        self.assertRefused(h.orch.run(run_id), STOPPED_SENTENCE)
        self.assertEqual(h.chats(), 2)

    def test_refusals_that_do_not_stop_a_pass(self):
        for reply in (limit_reply(402, IN_FLIGHT, headers={"Retry-After": "30"}),
                      limit_reply(403, None, extra=MODERATION),
                      limit_reply(403, "openrouter_something_else"),
                      fo.error_reply(402, "This request requires more credits."),
                      fo.error_reply(500, "Synthetic server fault.")):
            with self.subTest(status=reply.status):
                h = self.harness()
                h.responder.checker_replies = [reply]
                outcome = h.start()
                self.assertEqual(outcome.status, orchestrator.OUTCOME_RESULT, outcome)
                self.assertEqual(outcome.sentences[0], orchestrator.PASS_FAILED_MESSAGE)
                checked = h.check(outcome.parts["run_id"])
                self.assertEqual(checked.status, orchestrator.OUTCOME_RESULT, checked)
                self.assertEqual(h.chats(), 2)


class TestStopInTheCouncil(ot.Base):
    def run_with(self, kind, model, reply):
        h = self.harness()
        h.responder.fail[(kind, model)] = reply
        run_id = h.start().parts["run_id"]
        return h, run_id, h.orch.run(run_id)

    def test_a_member_refused_in_stage_one_ends_the_run_after_the_batch(self):
        h, run_id, outcome = self.run_with("answer", "lab-c/three",
                                           limit_reply(402, "openrouter_credits"))
        kinds = h.responder.kinds()
        # The pass, then the four answers of the batch in flight; nothing after.
        self.assertEqual((kinds["pass"], kinds["answer"], kinds["second_look"],
                          kinds["review"], kinds["chairman"]), (1, 4, 0, 0, 0))
        self.assertEqual(h.chats(), 5)
        self.assertEqual(outcome.status, orchestrator.OUTCOME_ERROR, outcome)
        self.assertEqual(outcome.sentences[0], CREDITS_SENTENCE)
        self.assertNotIn("confidence_label", outcome.parts)
        self.assertNotIn("answer", outcome.parts)
        self.assertEqual(outcome.parts["stop_reason"], CREDITS_SENTENCE)
        saved = h.saved(run_id)
        self.assertEqual(saved["council"]["stop_reason"], CREDITS_SENTENCE)
        text = json.dumps(saved)
        for name in ("_RunStop", "on_call_record", "on_stage1_answers", "raised"):
            self.assertNotIn(name, saved["council"]["stop_reason"])
        self.assertNotIn("_RunStop", text)

    def test_a_refused_second_look_stops_before_stage_two(self):
        h, _, outcome = self.run_with("second_look", None,
                                      limit_reply(403, "openrouter_guardrail_budget"))
        kinds = h.responder.kinds()
        self.assertEqual((kinds["answer"], kinds["second_look"], kinds["review"],
                          kinds["chairman"]), (4, 1, 0, 0))
        self.assertEqual(outcome.sentences[0], BUDGET_SENTENCE)
        self.assertNotIn("confidence_label", outcome.parts)

    def test_a_refused_chairman_gives_the_sentence(self):
        h, run_id, outcome = self.run_with("chairman", None,
                                           limit_reply(403, "openrouter_key_limit"))
        kinds = h.responder.kinds()
        self.assertEqual((kinds["answer"], kinds["review"], kinds["chairman"]), (4, 4, 1))
        self.assertEqual(outcome.status, orchestrator.OUTCOME_ERROR, outcome)
        self.assertEqual(outcome.sentences[0], KEY_LIMIT_SENTENCE)
        self.assertNotIn("answer", outcome.parts)
        self.assertEqual(h.saved(run_id)["council"]["stop_reason"], KEY_LIMIT_SENTENCE)

    def test_refusals_that_do_not_stop_the_council(self):
        for reply in (limit_reply(402, IN_FLIGHT, headers={"Retry-After": "30"}),
                      limit_reply(403, None, extra=MODERATION),
                      limit_reply(403, "openrouter_something_else"),
                      fo.error_reply(402, "This request requires more credits."),
                      fo.error_reply(500, "Synthetic server fault.")):
            with self.subTest(status=reply.status, body=reply.body[:60]):
                h, _, outcome = self.run_with("answer", "lab-c/three", reply)
                self.assertEqual(outcome.status, orchestrator.OUTCOME_RESULT, outcome)
                self.assertIn("answer", outcome.parts)
                self.assertFalse(any(s.startswith("OpenRouter refused a call because")
                                     for s in outcome.sentences))
                # One request per call: no retry.
                self.assertEqual(h.responder.kinds()["answer"], 4)
                self.assertEqual([d["model"] for d in outcome.parts["dropped"]], ["lab-c/three"])
        h, _, outcome = self.run_with("answer", "lab-c/three",
                                      limit_reply(402, IN_FLIGHT, headers={"Retry-After": "30"}))
        self.assertIn(RETRY_AFTER_SENTENCE, outcome.parts["dropped"][0]["reason"])

    def test_the_sentences_quote_nothing_from_openrouter(self):
        sentences = (orchestrator.CREDIT_STOP_MESSAGE, orchestrator.KEY_LIMIT_STOP_MESSAGE,
                     orchestrator.BUDGET_STOP_MESSAGE)
        self.assertEqual(sentences, (CREDITS_SENTENCE, KEY_LIMIT_SENTENCE, BUDGET_SENTENCE))
        self.assertEqual(orchestrator.RUN_STOPPED_MESSAGE, STOPPED_SENTENCE)
        for sentence in sentences:
            self.assertTrue(sentence.startswith("OpenRouter refused a call because"))
            for text in ("limit_source", "openrouter_", "Synthetic", "://", "http", "{"):
                self.assertNotIn(text, sentence)


# -- The ledger ---------------------------------------------------------------------

class Ledger(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.path = os.path.join(self.tmp, "ledger.jsonl")

    def book(self, record, kind=costs.CALL_ANSWER):
        return costs.append_call(self.path, record, decimal.Decimal("0.25"), clock, kind=kind,
                                 model="lab-a/one")

    def lines(self):
        with open(self.path, encoding="utf-8") as handle:
            return [json.loads(line) for line in handle]


class TestLedger(Ledger):
    def test_refused_calls_are_booked_at_zero(self):
        cases = [failure(status, source) for status, source, _, _ in STOPS]
        cases.append(failure(402, IN_FLIGHT))
        for item in cases:
            write = self.book(record_of(item))
            self.assertTrue(write.ok)
            self.assertFalse(write.estimated)
            self.assertEqual(write.cost, 0)
            self.assertEqual(write.message, REFUSED_LEDGER_SENTENCE)
        for line in self.lines():
            self.assertEqual(sorted(line), ["at", "byok", "cost", "estimated", "kind", "model"])
            self.assertEqual(line["cost"], 0)
            self.assertIs(line["estimated"], False)

    def test_a_run_shaped_like_the_first_real_run(self):
        # One checker 402, three member 402s, one paid member at 0.00110435.
        refused = record_of(failure(402, "openrouter_credits"))
        paid = record_of(cost=0.00110435)
        records = [refused, refused, refused, refused, paid]
        self.book(refused, kind=costs.CALL_CHECKER_PASS)
        for record in records[1:]:
            self.book(record)
        spend = costs.read_month_spend(self.path, clock)
        # 0 + 0 + 0 + 0 + 0.00110435 = 0.00110435, none estimated.
        self.assertEqual(spend.total, decimal.Decimal("0.00110435"))
        self.assertEqual(spend.estimated_entries, 0)
        total = costs.run_total(records)
        self.assertEqual(total.message,
                         "This run cost $0.00110435 over 5 calls. 4 of them were refused by "
                         "OpenRouter before reaching a model and cost nothing.")
        self.assertEqual(total.unknown_calls, 0)
        self.assertEqual(total.known_cost, decimal.Decimal("0.00110435"))

    def test_one_refused_call_is_singular(self):
        total = costs.run_total([record_of(failure(403, "openrouter_workspace_budget"))])
        self.assertEqual(total.message,
                         "This run cost $0 over 1 call. 1 of them was refused by OpenRouter "
                         "before reaching a model and cost nothing.")

    def test_every_other_unknown_cost_is_booked_at_its_estimate(self):
        others = (
            record_of(openrouter.Failure(openrouter.KIND_TIMEOUT, "Synthetic timeout.")),
            record_of(failure(500, None)),
            record_of(failure(403, None)),
            record_of(failure(402, None)),
            record_of(cost=None),
            record_of(openrouter.Failure(openrouter.KIND_INTERNAL_ERROR, "Synthetic error.")),
        )
        for record in others:
            write = self.book(record)
            self.assertTrue(write.estimated)
            self.assertEqual(write.cost, decimal.Decimal("0.25"))
        for line in self.lines():
            self.assertEqual(line["cost"], 0.25)
            self.assertIs(line["estimated"], True)
        total = costs.run_total(others)
        self.assertEqual(total.unknown_calls, 6)
        self.assertNotIn("refused", total.message)


# -- The key identifier ----------------------------------------------------------------

class TestIdentifierScrub(unittest.TestCase):
    def test_the_identifier_is_replaced(self):
        self.assertEqual(openrouter.scrub_key_identifier("see " + IDENTIFIER + "."),
                         "see /workspaces/default/keys/[redacted].")
        upper = "/keys/" + "AB" * 32
        self.assertEqual(openrouter.scrub_key_identifier(upper), "/keys/[redacted]")

    def test_ordinary_text_is_left_alone(self):
        for text in ("https://openrouter.ai/settings/credits",
                     "digest " + "cd" * 32, "/keys/" + "cd" * 31, "/keys/" + "cd" * 33):
            with self.subTest(text=text):
                self.assertEqual(openrouter.scrub_key_identifier(text), text)

    def test_an_excerpt_cut_inside_the_identifier_holds_none_of_it(self):
        body = (b"x" * 470 + IDENTIFIER.encode("utf-8") + b" and more text") * 3
        excerpt = openrouter._excerpt(body, None)
        self.assertEqual(len(excerpt), 500)
        self.assertNotIn("0f0f", excerpt)
        fake = fo.FakeOpenRouter().script_chat("lab-a/one", fo.FakeResponse(502, {}, body))
        result = openrouter.chat_completion(
            "lab-a/one", [{"role": "user", "content": "q"}], api_key=ot.KEY, timeout=30,
            max_output_tokens=100, transport=fake)
        self.assertNotIn("0f0f", result.failure.body_excerpt)

    def test_the_dict_form_is_scrubbed_with_no_key_given(self):
        item = openrouter.Failure(openrouter.KIND_HTTP_STATUS, LINKED, http_status=402,
                                  error_message=LINKED)
        data = record_of(item)
        self.assertNotIn(HEX, json.dumps(data))
        self.assertIn("/keys/[redacted]", data["failure"]["message"])


class TestIdentifierNowhere(ot.Base):
    def refusal(self, status=402, source="openrouter_credits", headers=None, echo_key=False):
        message = LINKED + ((" Key: " + ot.KEY) if echo_key else "")
        metadata = {"limit_source": source, "previous_errors": [{"message": message}] * 6}
        return fo.error_reply(status, message, metadata=metadata, headers=headers)

    def texts(self, h, outcome, run_id):
        found = [json.dumps(outcome.parts), " ".join(outcome.sentences),
                 json.dumps(SERVER.text_result(SERVER.compose_outcome(outcome)))]
        with open(h.cfg.ledger_path, encoding="utf-8") as handle:
            found.append(handle.read())
        with open(os.path.join(h.cfg.runs_dir, run_id + ".json"), encoding="utf-8") as handle:
            saved = handle.read()
        found.append(saved)
        return found, saved

    def assert_nowhere(self, h, outcome, run_id, *secrets):
        found, saved = self.texts(h, outcome, run_id)
        for text in found:
            for secret in secrets:
                self.assertNotIn(secret, text)
        self.assertIn("/keys/[redacted]", saved)

    def test_a_refused_pass(self):
        for echo in (False, True):
            with self.subTest(echo_key=echo):
                h = self.harness()
                h.responder.checker_replies = [self.refusal(echo_key=echo)]
                outcome = h.start()
                run_id = outcome.parts["run_id"]
                self.assert_nowhere(h, outcome, run_id, HEX, ot.KEY)
                record = h.orch._runs[run_id].checker_state["passes"][0]
                self.assertNotIn(HEX, json.dumps(record))
                self.assertNotIn(HEX, record["reason"])

    def test_refused_member_calls(self):
        for echo in (False, True):
            with self.subTest(echo_key=echo):
                h = self.harness()
                h.responder.fail[("answer", "lab-c/three")] = self.refusal(
                    402, IN_FLIGHT, headers={"Retry-After": "30"}, echo_key=echo)
                h.responder.fail[("answer", "lab-d/four")] = self.refusal(echo_key=echo)
                run_id = h.start().parts["run_id"]
                outcome = h.orch.run(run_id)
                self.assertEqual(outcome.sentences[0], CREDITS_SENTENCE)
                self.assertEqual(len(outcome.parts["dropped"]), 2)
                for item in outcome.parts["dropped"]:
                    self.assertIn("/keys/[redacted]", item["reason"])
                self.assert_nowhere(h, outcome, run_id, HEX, ot.KEY)
                saved = h.saved(run_id)
                for call in saved["council"]["calls"]:
                    self.assertNotIn(HEX, json.dumps(call))

    def test_a_save_scrubs_the_identifier_silently(self):
        import random
        from backend import storage
        tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp, True)
        runs_dir = os.path.join(tmp, "runs")
        run_id, _ = storage.new_run_id(NOW, random.Random(3))
        result = storage.save_run(
            runs_dir=runs_dir, save_runs=True, run_id=run_id, phase=storage.PHASE_CHECKER,
            now=NOW, random_source=random.Random(4), settings={}, package={"note": LINKED},
            checker={"reason": LINKED}, estimate={}, secret=ot.KEY)
        self.assertTrue(result.saved, result.messages)
        with open(result.path, encoding="utf-8") as handle:
            text = handle.read()
        self.assertNotIn(HEX, text)
        self.assertEqual(text.count("/keys/[redacted]"), 2)
        self.assertNotIn(storage.REDACTED_SENTENCE, result.messages)

    def test_an_older_saved_run_read_through_details(self):
        h = self.harness()
        h.responder.checker_replies = [ot.TWO_GAPS]
        run_id, outcome = self.full_run(h, checks=0)
        path = os.path.join(h.cfg.runs_dir, run_id + ".json")
        with open(path, encoding="utf-8") as handle:
            saved = json.load(handle)
        saved["checker"]["passes"][0]["gaps"][0]["needed"] = LINKED
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(saved, handle)
        server = SERVER.Server(None, None, settings=h.cfg)
        result = server.run_details({"run_id": run_id, "section": "gaps"})
        text = result["content"][0]["text"]
        self.assertNotIn(HEX, text)
        self.assertIn("/keys/[redacted]", text)


if __name__ == "__main__":
    unittest.main()
