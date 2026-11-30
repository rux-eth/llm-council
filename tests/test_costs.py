"""Tests for backend/costs.py: the run estimate, the two spending limits, the
spend ledger and the run total.

Standard library only. Runs on Python 3.9 and later. No network: the only
transport is the fake in tests/fake_openrouter.py. Prices, model ids and
paths are synthetic. Every expected dollar figure is worked out by hand in a
comment next to it, from prices in dollars per token.
"""

import ast
import datetime
import json
import os
import shutil
import stat
import subprocess
import sys
import tempfile
import unittest
from decimal import Decimal

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)
if TESTS_DIR not in sys.path:
    sys.path.insert(0, TESTS_DIR)

import netguard  # noqa: E402,F401
import fake_openrouter as fake_or  # noqa: E402
from backend import config  # noqa: E402
from backend import costs  # noqa: E402
from backend import openrouter  # noqa: E402

COSTS_PATH = os.path.join(REPO_ROOT, "backend", "costs.py")
FAKE_KEY = "sk-or-v1-test-FAKE-0a1b2c3d4e5f60718293a4b5c6d7e8f9"
UTC = datetime.timezone.utc

# Synthetic price list, dollars per token, written as the public list writes
# prices: decimal text.
PRICED = [
    {"id": "lab-a/one", "pricing": {"prompt": "0.000001", "completion": "0.000002"}},
    {"id": "lab-b/two", "pricing": {"prompt": "0.000003", "completion": "0.000005"}},
    {"id": "lab-c/three", "pricing": {"prompt": "0.000002", "completion": "0.000004"}},
    {"id": "lab-d/four", "pricing": {"prompt": "0.000004", "completion": "0.00001"}},
    {"id": "lab-e/five", "pricing": {"prompt": "0.0000005", "completion": "0.000001"}},
]


def at(*parts, tz=UTC):
    return datetime.datetime(*parts, tzinfo=tz)


def clock_at(*parts, tz=UTC):
    moment = at(*parts, tz=tz)
    return lambda: moment


NOW = clock_at(2026, 11, 25, 12, 0, 0)
# The configured id a ledger line names; the record's own "model" field is
# not what the ledger writes.
LEDGER_MODEL = "lab-e/five"


def estimate(**overrides):
    args = dict(
        package_bytes=8000,
        council_models=("lab-a/one", "lab-b/two", "lab-c/three"),
        chairman_model="lab-d/four",
        checker_model="lab-e/five",
        checker_max_passes=2,
        models=PRICED,
        max_output_tokens=4000,
        answer_tokens=500,
        reasoning_multiplier=3,
        bytes_per_token=4,
    )
    args.update(overrides)
    return costs.estimate_run(**args)


def record(cost, byok=None, **extra):
    usage = {"prompt_tokens": 10, "completion_tokens": 5}
    if cost is not None:
        usage["cost"] = cost
    if byok is not None:
        usage["is_byok"] = byok
    out = {"model": "lab-a/one", "cost": cost, "usage": usage,
           "content": "a synthetic answer about the question"}
    out.update(extra)
    return out


class LedgerCase(unittest.TestCase):
    def setUp(self):
        self.home = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.home)
        self.ledger = os.path.join(self.home, ".llm-council", "ledger.jsonl")

    def write_ledger(self, text):
        os.makedirs(os.path.dirname(self.ledger), exist_ok=True)
        with open(self.ledger, "wb") as handle:
            handle.write(text if isinstance(text, bytes) else text.encode("utf-8"))

    def append(self, cost, clock=NOW, estimated_cost=None, byok=None,
               kind=costs.CALL_ANSWER, model=LEDGER_MODEL):
        result = costs.append_call(self.ledger, record(cost, byok), estimated_cost, clock,
                                   kind=kind, model=model)
        self.assertTrue(result.ok, result.message)
        return result

    def check(self, est=None, per_run="5", monthly="50", clock=NOW):
        return costs.check_limits(
            est if est is not None else estimate(),
            per_run_limit_usd=float(per_run), monthly_limit_usd=float(monthly),
            ledger_path=self.ledger, clock=clock)

    def lines(self):
        with open(self.ledger, encoding="utf-8") as handle:
            return [json.loads(line) for line in handle.read().splitlines()]


class TestEstimate(unittest.TestCase):
    def test_hand_computed_estimate(self):
        # 8000 bytes / 4 = 2000 package tokens. Expected output per call:
        # 500 x 3 = 1500 tokens (under the 4000 cap). Three council models.
        # Stage 1, prompt 2000:   a 2000x0.000001 + 1500x0.000002 = 0.002 + 0.003   = 0.005
        #                         b 2000x0.000003 + 1500x0.000005 = 0.006 + 0.0075  = 0.0135
        #                         c 2000x0.000002 + 1500x0.000004 = 0.004 + 0.006   = 0.010
        # Stage 2, prompt 2000 + 2x500 = 3000:
        #                         a 0.003 + 0.003 = 0.006; b 0.009 + 0.0075 = 0.0165; c 0.006 + 0.006 = 0.012
        # Chairman d, prompt 2000 + 3x500 + 3x500 = 5000: 0.02 + 1500x0.00001 = 0.035
        # Checker e, 2 passes, prompt 2000: 2 x (0.001 + 0.0015) = 0.005
        # Second look e, prompt 2000 + 3x500 = 3500: 0.00175 + 0.0015 = 0.00325
        # Total 0.0285 + 0.0345 + 0.035 + 0.005 + 0.00325 = 0.10625
        result = estimate()
        self.assertTrue(result.ok, result.message)
        self.assertEqual(result.total, Decimal("0.10625"))
        self.assertEqual(result.paid_calls, 10)
        self.assertEqual(len(result.calls), 10)

    def test_at_cap_figure_is_reported_beside_the_expected_one(self):
        # Input part of the total: 0.012 + 0.018 + 0.02 + 0.002 + 0.00175 = 0.05375.
        # Completion prices over the ten calls: 0.000011 (stage 1) + 0.000011 (stage 2)
        # + 0.00001 (chairman) + 3 x 0.000001 (checker) = 0.000035 per token.
        # At the 4000-token cap: 0.05375 + 4000 x 0.000035 = 0.05375 + 0.14 = 0.19375.
        result = estimate()
        self.assertEqual(result.total_at_cap, Decimal("0.19375"))
        self.assertIn("0.10625", result.message)
        self.assertIn("0.19375", result.message)

    def test_each_call_states_its_input(self):
        calls = estimate().calls
        kinds = [c.kind for c in calls]
        self.assertEqual(kinds, [costs.CALL_ANSWER] * 3 + [costs.CALL_REVIEW] * 3
                         + [costs.CALL_CHAIRMAN] + [costs.CALL_CHECKER_PASS] * 2
                         + [costs.CALL_SECOND_LOOK])
        self.assertEqual([c.model for c in calls[:3]], ["lab-a/one", "lab-b/two", "lab-c/three"])
        self.assertEqual([c.prompt_tokens for c in calls],
                         [2000, 2000, 2000, 3000, 3000, 3000, 5000, 2000, 2000, 3500])
        self.assertEqual({c.output_tokens for c in calls}, {1500})
        self.assertEqual({c.output_tokens_at_cap for c in calls}, {4000})
        self.assertEqual(calls[1].cost, Decimal("0.0135"))
        self.assertEqual(calls[4].cost, Decimal("0.0165"))

    def test_cost_for_one_planned_call(self):
        result = estimate()
        self.assertEqual(result.cost_for(costs.CALL_REVIEW, "lab-b/two"), Decimal("0.0165"))
        self.assertEqual(result.cost_for(costs.CALL_SECOND_LOOK, "lab-e/five"), Decimal("0.00325"))
        with self.assertRaises(ValueError):
            result.cost_for(costs.CALL_CHAIRMAN, "lab-a/one")

    def test_call_count_follows_the_settings(self):
        four = ("lab-a/one", "lab-b/two", "lab-c/three", "lab-d/four")
        for passes, expected in ((1, 11), (2, 12), (3, 13)):
            with self.subTest(passes=passes):
                # 4 answers + 4 reviews + 1 chairman + passes + 1 second look.
                result = estimate(council_models=four, chairman_model="lab-d/four",
                                  checker_model="lab-d/four", checker_max_passes=passes)
                self.assertEqual(result.paid_calls, expected)

    def test_shipped_defaults_make_fourteen_calls(self):
        loaded = config.load_config({"HOME": "/home/example"})
        listed = [{"id": model_id, "pricing": {"prompt": "0.000001", "completion": "0.000002"}}
                  for model_id in config.configured_model_ids(loaded)]
        result = costs.estimate_run(
            package_bytes=20000,
            council_models=loaded.council_models, chairman_model=loaded.chairman_model,
            checker_model=loaded.checker_model, checker_max_passes=loaded.checker_max_passes,
            models=listed, max_output_tokens=loaded.max_output_tokens,
            answer_tokens=loaded.estimate_answer_tokens,
            reasoning_multiplier=loaded.estimate_reasoning_multiplier,
            bytes_per_token=loaded.estimate_bytes_per_token)
        # 20000 / 4 = 5000 package tokens; output 1500 x 3 = 4500 (cap 16000).
        # Input tokens: answers 4x5000 = 20000; reviews 4x(5000 + 3x1500) = 38000;
        # chairman 5000 + 4x1500 + 4x1500 = 17000; checker 4x5000 = 20000 at the
        # default of four passes; second look 5000 + 4x1500 = 11000. Sum 106000
        # x 0.000001 = 0.106. Output 14 x 4500 = 63000 x 0.000002 = 0.126.
        # Total 0.232.
        self.assertTrue(result.ok, result.message)
        self.assertEqual(result.paid_calls, 14)
        self.assertEqual(result.total, Decimal("0.232"))
        # At the cap: 14 x 16000 = 224000 x 0.000002 = 0.448, plus 0.106 = 0.554.
        self.assertEqual(result.total_at_cap, Decimal("0.554"))

    def test_expected_output_never_exceeds_the_cap(self):
        # 3000 x 3 = 9000 > 4000, so every call expects the 4000 cap.
        result = estimate(answer_tokens=3000)
        self.assertEqual({c.output_tokens for c in result.calls}, {4000})
        self.assertEqual(result.total, result.total_at_cap)

    def test_forwarded_answers_are_counted_at_most_at_the_cap(self):
        same_price = [{"id": model_id, "pricing": {"prompt": "0.000001", "completion": "0.000002"}}
                      for model_id in ("lab-a/one", "lab-b/two")]
        result = estimate(package_bytes=4000, council_models=("lab-a/one", "lab-b/two"),
                          chairman_model="lab-a/one", checker_model="lab-a/one",
                          checker_max_passes=1, models=same_price, max_output_tokens=1000,
                          answer_tokens=1500, reasoning_multiplier=1)
        # 4000 / 4 = 1000 package tokens. The assumed answer of 1500 tokens is
        # above the 1000 cap, so each answer read by a later call counts 1000.
        # answers a, b: 1000 each
        # reviews a, b: 1000 + 1 x 1000 = 2000 each
        # chairman: 1000 + 2 x 1000 answers + 2 x 1000 reviews = 5000
        # checker pass: 1000
        # second look: 1000 + 2 x 1000 = 3000
        # Input: 1000 + 1000 + 2000 + 2000 + 5000 + 1000 + 3000 = 15000 x 0.000001 = 0.015
        # Output: min(1500 x 1, 1000) = 1000 per call, 7 x 1000 = 7000 x 0.000002 = 0.014
        # Total 0.015 + 0.014 = 0.029; every call is already at the cap, so the
        # at-cap figure is the same.
        self.assertTrue(result.ok, result.message)
        self.assertEqual([c.prompt_tokens for c in result.calls],
                         [1000, 1000, 2000, 2000, 5000, 1000, 3000])
        self.assertEqual(result.total, Decimal("0.029"))
        self.assertEqual(result.total_at_cap, Decimal("0.029"))

    def test_fractions_round_up_to_whole_tokens(self):
        # 10 bytes / 4 = 2.5 -> 3 tokens; 3 x 2.5 = 7.5 -> 8 output tokens.
        result = estimate(package_bytes=10, answer_tokens=3, reasoning_multiplier=2.5)
        self.assertEqual(result.calls[0].prompt_tokens, 3)
        self.assertEqual(result.calls[0].output_tokens, 8)

    def test_settings_arrive_as_floats(self):
        self.assertEqual(estimate(reasoning_multiplier=3.0, bytes_per_token=4.0).total,
                         Decimal("0.10625"))

    def test_prompt_overhead_is_added_per_kind(self):
        # A review's prompt: (8000 + 400) / 4 = 2100 tokens, plus 2 x 500 = 3100.
        result = estimate(prompt_overhead_bytes={costs.CALL_REVIEW: 400})
        self.assertEqual([c.prompt_tokens for c in result.calls if c.kind == costs.CALL_REVIEW],
                         [3100, 3100, 3100])
        self.assertEqual(result.calls[0].prompt_tokens, 2000)
        with self.assertRaises(ValueError):
            estimate(prompt_overhead_bytes={"stage_four": 10})
        with self.assertRaises(ValueError):
            estimate(prompt_overhead_bytes={costs.CALL_REVIEW: -1})

    def test_price_tiers_apply_by_each_call_prompt(self):
        tiered = [
            {"id": "lab-a/one", "pricing": {
                "prompt": "0.000001", "completion": "0.000002",
                "overrides": [
                    {"min_prompt_tokens": 4000, "prompt": "0.0001", "completion": "0.0002"},
                    {"min_prompt_tokens": 3000, "prompt": "0.00001", "completion": "0.00002"},
                ]}},
            {"id": "lab-b/two", "pricing": {"prompt": "0.000001", "completion": "0.000002"}},
        ]
        result = estimate(council_models=("lab-a/one", "lab-b/two"), chairman_model="lab-a/one",
                          checker_model="lab-a/one", checker_max_passes=1, models=tiered,
                          reasoning_multiplier=2)
        # 2000 package tokens, 1000 output tokens per call.
        # answers a, b: 2000x0.000001 + 1000x0.000002 = 0.004 each
        # reviews a, b: (2000 + 500) x 0.000001 + 0.002 = 0.0045 each (below 3000: base price)
        # chairman a: 2000 + 2x500 + 2x500 = 4000 -> the 4000 tier: 0.4 + 1000x0.0002 = 0.6
        # checker pass a: 0.004
        # second look a: 2000 + 2x500 = 3000 -> the 3000 tier: 0.03 + 0.02 = 0.05
        # Total 0.004 + 0.004 + 0.0045 + 0.0045 + 0.6 + 0.004 + 0.05 = 0.671
        self.assertTrue(result.ok, result.message)
        self.assertEqual(result.paid_calls, 7)
        self.assertEqual(result.total, Decimal("0.671"))

    def test_unusable_price_refuses_naming_the_model(self):
        bad_prices = ["-1", "abc", "NaN", "Infinity", "", None, True, -0.5, float("nan"),
                      float("inf"), [], "1e999999999"]
        for bad in bad_prices:
            with self.subTest(price=bad):
                listed = [dict(PRICED[0])] + PRICED[1:]
                listed[0] = {"id": "lab-a/one", "pricing": {"prompt": "0.000001", "completion": bad}}
                result = estimate(models=listed)
                self.assertFalse(result.ok)
                self.assertEqual(result.refusal.reason, costs.REASON_PRICE_UNAVAILABLE)
                self.assertIn("lab-a/one", result.refusal.message)
                self.assertIsNone(result.total)

    def test_missing_pricing_or_model_refuses(self):
        cases = {
            "no pricing": [{"id": "lab-d/four"}] + PRICED[:3] + PRICED[4:],
            "no prompt price": [{"id": "lab-d/four", "pricing": {"completion": "0.1"}}]
            + PRICED[:3] + PRICED[4:],
            "not listed": PRICED[:3] + PRICED[4:],
            "bad tier": PRICED[:3] + PRICED[4:] + [{"id": "lab-d/four", "pricing": {
                "prompt": "0.000004", "completion": "0.00001",
                "overrides": [{"min_prompt_tokens": "many", "prompt": "0.1", "completion": "0.1"}]}}],
            "tier price": PRICED[:3] + PRICED[4:] + [{"id": "lab-d/four", "pricing": {
                "prompt": "0.000004", "completion": "0.00001",
                "overrides": [{"min_prompt_tokens": 100, "prompt": "-1", "completion": "0.1"}]}}],
        }
        for name, listed in cases.items():
            with self.subTest(case=name):
                result = estimate(models=listed)
                self.assertFalse(result.ok)
                self.assertEqual(result.refusal.reason, costs.REASON_PRICE_UNAVAILABLE)
                self.assertIn("lab-d/four", result.refusal.message)
                self.assertIn("chairman_model", result.refusal.message)

    def test_time_of_day_price_refuses_with_its_own_sentence(self):
        listed = PRICED[:3] + PRICED[4:] + [{"id": "lab-d/four", "pricing": {
            "prompt": "0.000004", "completion": "0.00001",
            "overrides": [{"utc_start": "01:00", "utc_end": "07:00",
                           "prompt": "0.000002", "completion": "0.000005"}]}}]
        result = estimate(models=listed)
        self.assertFalse(result.ok)
        self.assertEqual(result.refusal.reason, costs.REASON_PRICE_UNAVAILABLE)
        message = result.refusal.message
        for text in ("lab-d/four", "chairman_model", "time-of-day price",
                     "cannot estimate", "Choose another model"):
            self.assertIn(text, message)
        self.assertNotIn("cannot be read", message)
        self.assertNotIn("listed price", message)

    def test_bad_arguments_are_programming_errors(self):
        for name, value in (("package_bytes", -1), ("package_bytes", True),
                            ("answer_tokens", 0), ("bytes_per_token", 0),
                            ("reasoning_multiplier", -1), ("max_output_tokens", 0),
                            ("checker_max_passes", 0), ("bytes_per_token", float("nan"))):
            with self.subTest(name=name, value=value):
                with self.assertRaises(ValueError):
                    estimate(**{name: value})

    def test_as_dict_is_json_ready(self):
        data = estimate().as_dict()
        json.dumps(data)
        self.assertEqual(data["total"], "0.10625")
        self.assertEqual(data["total_at_cap"], "0.19375")
        refused = estimate(models=PRICED[1:]).as_dict()
        json.dumps(refused)
        self.assertIsNone(refused["total"])
        self.assertEqual(refused["refusal"]["reason"], costs.REASON_PRICE_UNAVAILABLE)


class TestPerRunLimit(LedgerCase):
    def test_equal_and_just_under_pass(self):
        for limit in ("0.10625", "0.10626"):
            with self.subTest(limit=limit):
                result = self.check(per_run=limit)
                self.assertTrue(result.ok, result.message)
                self.assertIsNone(result.refusal)

    def test_just_over_is_refused_with_the_numbers(self):
        result = self.check(per_run="0.10624")
        self.assertFalse(result.ok)
        self.assertEqual(result.refusal.reason, costs.REASON_PER_RUN_LIMIT)
        for text in ("0.10625", "0.10624", "0.19375", "per_run_limit_usd"):
            self.assertIn(text, result.refusal.message)
        self.assertEqual(result.refusal.figures["estimate"], Decimal("0.10625"))
        self.assertEqual(result.refusal.figures["limit"], Decimal("0.10624"))

    def test_per_run_is_checked_before_the_ledger(self):
        self.write_ledger("not json\n")
        result = self.check(per_run="0.1", monthly="0.1")
        self.assertEqual(result.refusal.reason, costs.REASON_PER_RUN_LIMIT)

    def test_price_refusal_passes_through(self):
        result = self.check(est=estimate(models=PRICED[1:]))
        self.assertFalse(result.ok)
        self.assertEqual(result.refusal.reason, costs.REASON_PRICE_UNAVAILABLE)

    def test_refusal_makes_no_call(self):
        fake = fake_or.FakeOpenRouter()
        self.check(per_run="0.01")
        self.assertEqual(fake.count(), 0)
        netguard.check_no_attempts()


class TestMonthlyLimit(LedgerCase):
    def test_sum_plus_estimate_equal_to_the_limit_passes(self):
        self.append(0.1)
        self.append(0.2)
        # In floats 0.1 + 0.2 + 0.10625 lands above 0.40625, so a float sum
        # would refuse this run. The ledger's sum is 0.3 exactly.
        self.assertGreater(0.1 + 0.2 + 0.10625, 0.40625)
        result = self.check(monthly="0.40625")
        self.assertTrue(result.ok, result.message)
        self.assertEqual(result.month_spend.total, Decimal("0.3"))
        self.assertEqual(result.month_spend.entries, 2)

    def test_just_over_is_refused_with_the_numbers(self):
        self.append(0.1)
        self.append(0.2)
        result = self.check(monthly="0.40624")
        self.assertFalse(result.ok)
        self.assertEqual(result.refusal.reason, costs.REASON_MONTHLY_LIMIT)
        for text in ("0.3", "0.10625", "0.40625", "0.40624", "monthly_limit_usd", "UTC"):
            self.assertIn(text, result.refusal.message)

    def test_previous_month_is_not_counted(self):
        self.append(1.5, clock=clock_at(2026, 11, 30, 23, 59, 59))
        self.append(0.25, clock=clock_at(2026, 12, 1, 0, 0, 0))
        december = costs.read_month_spend(self.ledger, clock_at(2026, 12, 1, 0, 0, 0))
        self.assertEqual(december.total, Decimal("0.25"))
        self.assertEqual(december.month, "2026-12")
        november = costs.read_month_spend(self.ledger, clock_at(2026, 11, 30, 23, 59, 59))
        self.assertEqual(november.total, Decimal("1.5"))
        # The same month a year later counts nothing from 2026.
        later = costs.read_month_spend(self.ledger, clock_at(2027, 11, 15, 12, 0, 0))
        self.assertEqual(later.total, Decimal("0"))
        self.assertEqual(later.entries, 0)

    def test_month_is_the_utc_month(self):
        # 01:00 on 1 December at UTC+2 is 23:00 on 30 November in UTC.
        self.append(0.5, clock=clock_at(2026, 11, 30, 22, 0, 0))
        plus_two = datetime.timezone(datetime.timedelta(hours=2))
        spend = costs.read_month_spend(self.ledger, clock_at(2026, 12, 1, 1, 0, 0, tz=plus_two))
        self.assertEqual(spend.month, "2026-11")
        self.assertEqual(spend.total, Decimal("0.5"))
        line = self.lines()[0]
        self.assertEqual(line["at"], "2026-11-30T22:00:00Z")

    def test_naive_clock_is_refused(self):
        with self.assertRaises(ValueError):
            costs.read_month_spend(self.ledger, lambda: datetime.datetime(2026, 11, 25))

    def test_missing_ledger_counts_as_zero(self):
        spend = costs.read_month_spend(self.ledger, NOW)
        self.assertTrue(spend.ok)
        self.assertEqual(spend.total, Decimal("0"))
        self.assertEqual(spend.entries, 0)
        self.assertFalse(os.path.exists(self.ledger))
        self.assertTrue(self.check().ok)

    def test_estimated_entries_are_counted_and_said(self):
        self.append(None, estimated_cost=Decimal("0.3"))
        result = self.check(monthly="0.4")
        # 0.3 recorded at its estimate + 0.10625 = 0.40625 > 0.4.
        self.assertEqual(result.refusal.reason, costs.REASON_MONTHLY_LIMIT)
        self.assertEqual(result.refusal.figures["estimated_entries"], 1)
        self.assertIn("estimate", result.refusal.message)
        passed = self.check(monthly="1")
        self.assertTrue(passed.ok)
        self.assertEqual(passed.month_spend.estimated_entries, 1)
        self.assertIn("estimate", passed.message)

    def test_month_spend_message_says_how_many_entries_are_estimates(self):
        self.append(0.1)
        plain = costs.read_month_spend(self.ledger, NOW)
        self.assertNotIn("estimate", plain.message)
        self.append(None, estimated_cost=Decimal("0.3"))
        self.append(None, estimated_cost=Decimal("0.2"))
        spend = costs.read_month_spend(self.ledger, NOW)
        # Three calls: 0.1 reported, 0.3 and 0.2 at their estimates; 0.6 in all.
        self.assertEqual(spend.estimated_entries, 2)
        self.assertEqual(spend.total, Decimal("0.6"))
        self.assertIn("2 of these calls are counted at their estimates", spend.message)

    def test_byok_entries_are_counted_for_the_month(self):
        self.append(0.01, byok=True)
        self.append(0.02, byok=False)
        self.append(0.03, byok=True)
        self.append(0.04)
        self.append(0.05, byok=True, clock=clock_at(2026, 10, 31, 23, 0, 0))
        spend = costs.read_month_spend(self.ledger, NOW)
        # November: four calls, two of them BYOK (0.01 and 0.03); the October
        # BYOK call is not in this month. Total 0.01 + 0.02 + 0.03 + 0.04 = 0.1.
        self.assertEqual(spend.entries, 4)
        self.assertEqual(spend.byok_entries, 2)
        self.assertEqual(spend.total, Decimal("0.1"))

    def test_refusal_by_a_limit_creates_no_ledger(self):
        # The ledger's folder does not exist yet. 0.10625 is above a per-run
        # limit of 0.1, and 0 + 0.10625 is above a monthly limit of 0.1.
        folder = os.path.dirname(self.ledger)
        for name, limits in (("monthly", {"monthly": "0.1"}), ("per run", {"per_run": "0.1"})):
            with self.subTest(limit=name):
                result = self.check(**limits)
                self.assertFalse(result.ok)
                self.assertFalse(os.path.exists(self.ledger))
                self.assertFalse(os.path.exists(folder))
        self.assertTrue(self.check().ok)
        self.assertTrue(os.path.exists(self.ledger))


class TestLedgerTrust(LedgerCase):
    def assert_unreadable(self, text, line=None):
        self.write_ledger(text)
        result = self.check()
        self.assertFalse(result.ok)
        self.assertEqual(result.refusal.reason, costs.REASON_LEDGER_UNREADABLE)
        self.assertIn(self.ledger, result.refusal.message)
        if line is not None:
            self.assertIn("line %d" % line, result.refusal.message)
        return result

    def test_corrupt_lines_refuse_the_run(self):
        good = '{"at": "2026-11-20T10:00:00Z", "cost": 0.01, "estimated": false, "byok": false}\n'
        bad_lines = [
            "not json",
            '{"at": "2026-11',
            '["a list"]',
            '{"at": "2026-11-20", "cost": 0.01, "estimated": false, "byok": false}',
            '{"at": "2026-11-20T10:00:00Z", "cost": -0.01, "estimated": false, "byok": false}',
            '{"at": "2026-11-20T10:00:00Z", "cost": "0.01", "estimated": false, "byok": false}',
            '{"at": "2026-11-20T10:00:00Z", "cost": NaN, "estimated": false, "byok": false}',
            '{"at": "2026-11-20T10:00:00Z", "cost": 0.01, "estimated": "no", "byok": false}',
            '{"at": "2026-11-20T10:00:00Z", "cost": 0.01, "estimated": false}',
            "[" * 100000,
        ]
        for bad in bad_lines:
            with self.subTest(line=bad[:40]):
                self.assert_unreadable(good + bad + "\n", line=2)

    def test_bytes_that_are_not_utf8_refuse(self):
        self.assert_unreadable(b'{"at": "\xff\xfe"}\n', line=1)

    def test_a_huge_cost_is_read_the_same_on_every_python(self):
        # Integer text longer than 4,300 digits: read as a decimal, not an int.
        self.write_ledger('{"at": "2026-11-20T10:00:00Z", "cost": 1%s, "estimated": false, '
                          '"byok": false}\n' % ("0" * 5000))
        result = self.check()
        self.assertFalse(result.ok)
        self.assertEqual(result.refusal.reason, costs.REASON_MONTHLY_LIMIT)
        # 10 to the 5000th, read exactly.
        self.assertEqual(result.refusal.figures["month_spend"], Decimal("1" + "0" * 5000))

    def test_whole_number_costs_are_read_as_exact_decimals(self):
        # A free model's call is written as "cost": 0; a whole-dollar cost as "cost": 2.
        self.append(0)
        self.append(2)
        self.append(0.25)
        with open(self.ledger, encoding="utf-8") as handle:
            text = handle.read()
        self.assertIn('"cost": 0,', text)
        self.assertIn('"cost": 2,', text)
        spend = costs.read_month_spend(self.ledger, NOW)
        # 0 + 2 + 0.25 = 2.25
        self.assertTrue(spend.ok, spend.message)
        self.assertEqual(spend.total, Decimal("2.25"))
        self.assertEqual(spend.entries, 3)

    def test_a_repeated_key_refuses_the_run(self):
        good = '{"at": "2026-11-20T10:00:00Z", "cost": 0.01, "estimated": false, "byok": false}\n'
        repeated = ('{"at": "2026-11-20T10:00:00Z", "cost": 5, "estimated": false, '
                    '"byok": false, "cost": 0}\n')
        result = self.assert_unreadable(good + repeated, line=2)
        self.assertIn("more than once", result.refusal.message)

    def test_extra_keys_are_accepted(self):
        self.write_ledger('{"at": "2026-11-20T10:00:00Z", "cost": 0.01, "estimated": false, '
                          '"byok": false, "note": "written by a later version"}\n')
        spend = costs.read_month_spend(self.ledger, NOW)
        self.assertTrue(spend.ok, spend.message)
        self.assertEqual(spend.total, Decimal("0.01"))

    def test_blank_lines_are_skipped(self):
        self.write_ledger('\n{"at": "2026-11-20T10:00:00Z", "cost": 0.01, "estimated": false, '
                          '"byok": false}\n\n')
        self.assertEqual(costs.read_month_spend(self.ledger, NOW).total, Decimal("0.01"))

    def test_ledger_that_is_a_folder_refuses(self):
        os.makedirs(self.ledger)
        result = self.check()
        self.assertEqual(result.refusal.reason, costs.REASON_LEDGER_UNREADABLE)
        self.assertIn(self.ledger, result.refusal.message)

    def test_unwritable_ledger_refuses_before_any_call(self):
        blocker = os.path.join(self.home, "blocker")
        with open(blocker, "w") as handle:
            handle.write("a file where a folder should be")
        self.ledger = os.path.join(blocker, "ledger.jsonl")
        result = self.check()
        self.assertFalse(result.ok)
        self.assertEqual(result.refusal.reason, costs.REASON_LEDGER_UNWRITABLE)
        self.assertIn("ledger_path", result.refusal.message)


class TestLedgerWrites(LedgerCase):
    def test_one_line_per_call_with_dates_and_costs_only(self):
        self.append(0.0125)
        self.append(None, estimated_cost=Decimal("0.0135"))
        self.append(0.002, byok=True)
        lines = self.lines()
        self.assertEqual(len(lines), 3)
        for line in lines:
            self.assertEqual(set(line), {"at", "cost", "estimated", "byok", "kind", "model"})
            self.assertEqual(line["at"], "2026-11-25T12:00:00Z")
        self.assertEqual([line["cost"] for line in lines], [0.0125, 0.0135, 0.002])
        self.assertEqual([line["estimated"] for line in lines], [False, True, False])
        self.assertEqual([line["byok"] for line in lines], [False, False, True])
        with open(self.ledger, encoding="utf-8") as handle:
            text = handle.read()
        for secret in ("lab-a/one", "synthetic answer", self.home, FAKE_KEY):
            self.assertNotIn(secret, text)

    def test_unusable_reported_cost_is_recorded_at_the_estimate(self):
        for bad in (-1, float("nan"), "0.5", True):
            with self.subTest(cost=bad):
                result = costs.append_call(self.ledger, record(bad), Decimal("0.04"), NOW,
                                           kind=costs.CALL_ANSWER, model=LEDGER_MODEL)
                self.assertTrue(result.ok)
                self.assertTrue(result.estimated)
                self.assertEqual(self.lines()[-1]["cost"], 0.04)

    def test_unknown_cost_needs_an_estimate(self):
        with self.assertRaises(ValueError):
            costs.append_call(self.ledger, record(None), None, NOW,
                              kind=costs.CALL_ANSWER, model=LEDGER_MODEL)

    def test_file_and_folder_are_owner_only(self):
        self.append(0.01)
        file_mode = stat.S_IMODE(os.stat(self.ledger).st_mode)
        folder_mode = stat.S_IMODE(os.stat(os.path.dirname(self.ledger)).st_mode)
        self.assertEqual(file_mode & 0o077, 0)
        self.assertEqual(file_mode & 0o600, 0o600)
        self.assertEqual(folder_mode & 0o077, 0)
        self.assertEqual(folder_mode & 0o700, 0o700)

    def test_failed_write_is_reported_not_raised(self):
        os.makedirs(self.ledger)
        result = costs.append_call(self.ledger, record(0.01), None, NOW,
                                   kind=costs.CALL_ANSWER, model=LEDGER_MODEL)
        self.assertFalse(result.ok)
        self.assertIn(self.ledger, result.message)
        self.assertIn("0.01", result.message)

    def test_written_with_saving_runs_off(self):
        loaded = config.load_config({
            "HOME": self.home,
            "CLAUDE_PLUGIN_OPTION_SAVE_RUNS": "false",
        })
        self.assertIs(loaded.save_runs, False)
        self.assertEqual(loaded.ledger_path, self.ledger)
        self.assertTrue(costs.append_call(loaded.ledger_path, record(0.01), None, NOW,
                                          kind=costs.CALL_ANSWER, model=LEDGER_MODEL).ok)
        self.assertEqual(len(self.lines()), 1)
        self.assertFalse(os.path.exists(loaded.runs_dir))

    def test_appends_from_two_processes_are_all_kept(self):
        script = (
            "import datetime, sys\n"
            "sys.path.insert(0, sys.argv[1])\n"
            "from backend import costs\n"
            "moment = datetime.datetime(2026, 11, 25, tzinfo=datetime.timezone.utc)\n"
            "for _ in range(int(sys.argv[3])):\n"
            "    result = costs.append_call(sys.argv[2], {'cost': 0.001, 'usage': None},\n"
            "                               None, lambda: moment,\n"
            "                               kind=costs.CALL_ANSWER, model='lab-e/five')\n"
            "    assert result.ok, result.message\n"
        )
        workers = [subprocess.Popen([sys.executable, "-I", "-c", script, REPO_ROOT,
                                     self.ledger, "200"]) for _ in range(2)]
        for worker in workers:
            self.assertEqual(worker.wait(timeout=60), 0)
        spend = costs.read_month_spend(self.ledger, NOW)
        self.assertTrue(spend.ok, spend.message)
        self.assertEqual(spend.entries, 400)
        # 400 x 0.001 = 0.4
        self.assertEqual(spend.total, Decimal("0.4"))

    def test_partially_failed_run_records_what_was_spent(self):
        fake = fake_or.FakeOpenRouter()
        fake.script_chat("lab-a/one", fake_or.chat_reply("answer", usage={"cost": 0.0125}))
        fake.script_chat("lab-b/two", fake_or.chat_reply("", finish_reason="length",
                                                         usage={"cost": 0.03}))
        fake.script_chat("lab-c/three", fake_or.timeout())
        est = estimate()
        written = []

        def on_result(index, result):
            kind_model = (costs.CALL_ANSWER, result.model)
            written.append(costs.append_call(self.ledger, result.as_dict(),
                                             est.cost_for(*kind_model), NOW,
                                             kind=kind_model[0], model=kind_model[1]))

        results = openrouter.chat_completions_batch(
            [openrouter.ChatCall(m, [{"role": "user", "content": "q"}])
             for m in ("lab-a/one", "lab-b/two", "lab-c/three")],
            api_key=FAKE_KEY, timeout=5, max_output_tokens=4000, transport=fake,
            on_result=on_result)
        self.assertEqual([r.ok for r in results], [True, False, False])
        self.assertTrue(all(w.ok for w in written))
        spend = costs.read_month_spend(self.ledger, NOW)
        # 0.0125 + 0.03 (billed empty reply) + 0.010 (lab-c's answer estimate) = 0.0525
        self.assertEqual(spend.total, Decimal("0.0525"))
        self.assertEqual(spend.estimated_entries, 1)
        total = costs.run_total([r.as_dict() for r in results])
        # Known: 0.0125 + 0.03 = 0.0425; the timed-out call stays unknown.
        self.assertEqual(total.known_cost, Decimal("0.0425"))
        self.assertEqual(total.unknown_calls, 1)


class TestRunTotal(unittest.TestCase):
    def test_equals_the_sum_of_the_fake_costs(self):
        fake = fake_or.FakeOpenRouter()
        for model, cost in (("lab-a/one", 0.1), ("lab-b/two", 0.2), ("lab-c/three", 0.0035)):
            fake.script_chat(model, fake_or.chat_reply("text", usage={"cost": cost}))
        results = openrouter.chat_completions_batch(
            [openrouter.ChatCall(m, [{"role": "user", "content": "q"}])
             for m in ("lab-a/one", "lab-b/two", "lab-c/three")],
            api_key=FAKE_KEY, timeout=5, max_output_tokens=100, transport=fake)
        total = costs.run_total([r.as_dict() for r in results])
        # 0.1 + 0.2 + 0.0035 = 0.3035, exactly, though the floats sum to 0.30350000000000005.
        self.assertEqual(total.known_cost, Decimal("0.3035"))
        self.assertEqual(total.calls, 3)
        self.assertEqual(total.unknown_calls, 0)
        self.assertIn("0.3035", total.message)
        self.assertNotIn("at least", total.message)

    def test_unknown_costs_are_counted_not_zeroed(self):
        total = costs.run_total([record(0.1), record(None), record(0.2, byok=True)])
        self.assertEqual(total.known_cost, Decimal("0.3"))
        self.assertEqual(total.unknown_calls, 1)
        self.assertEqual(total.byok_calls, 1)
        self.assertIn("at least", total.message)
        self.assertIn("BYOK", total.message)
        data = total.as_dict()
        json.dumps(data)
        self.assertEqual(data["known_cost"], "0.3")

    def test_all_unknown_stays_none(self):
        total = costs.run_total([record(None), record(None)])
        self.assertIsNone(total.known_cost)
        self.assertIsNone(total.as_dict()["known_cost"])
        self.assertEqual(total.unknown_calls, 2)
        self.assertIn("unknown", total.message)

    def test_no_calls(self):
        total = costs.run_total([])
        self.assertEqual(total.known_cost, Decimal("0"))
        self.assertEqual(total.calls, 0)


class TestModuleShape(unittest.TestCase):
    ALLOWED_IMPORTS = {"dataclasses", "datetime", "decimal", "fractions", "json", "math",
                       "os", "typing"}

    def tree(self):
        with open(COSTS_PATH, encoding="utf-8") as handle:
            return ast.parse(handle.read())

    def test_imports_standard_library_only_and_no_backend_module(self):
        for node in ast.walk(self.tree()):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    self.assertIn(alias.name.split(".")[0], self.ALLOWED_IMPORTS)
            elif isinstance(node, ast.ImportFrom) and node.level:
                # The one plugin name: the client's test for a refusal that cost nothing.
                self.assertEqual((node.level, node.module, [a.name for a in node.names]),
                                 (1, "openrouter", ["refused_unpaid"]))
            elif isinstance(node, ast.ImportFrom):
                self.assertIn(node.module.split(".")[0], self.ALLOWED_IMPORTS)

    def test_reads_no_setting_environment_or_clock_of_its_own(self):
        with open(COSTS_PATH, encoding="utf-8") as handle:
            source = handle.read()
        self.assertNotIn("save_runs", source)
        self.assertNotIn("storage", source)
        for node in ast.walk(self.tree()):
            if isinstance(node, ast.Attribute):
                self.assertNotIn(node.attr, {"environ", "getenv", "expanduser", "now",
                                             "utcnow", "today", "time", "monotonic"})

    def test_one_named_credit_assumption(self):
        self.assertEqual(costs.USD_PER_CREDIT, Decimal("1"))

    def test_user_facing_strings_have_no_em_dash(self):
        for node in ast.walk(self.tree()):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                self.assertNotIn("—", node.value)



# -- Kind and model in each ledger line ----------------------------------------

LINE_KEYS = ["at", "cost", "estimated", "byok", "kind", "model"]


def key_pairs(line):
    return json.loads(line, object_pairs_hook=list)


class TestLedgerKindAndModel(LedgerCase):
    def raw_lines(self):
        with open(self.ledger, encoding="utf-8") as handle:
            return handle.read().splitlines()

    def test_each_kind_writes_its_kind_and_model_after_the_four_keys(self):
        sent_to = [("answer", "lab-a/one"), ("review", "lab-b/two"), ("chairman", "lab-d/four"),
                   ("checker_pass", "lab-e/five"), ("second_look", "lab-c/three")]
        for kind, model in sent_to:
            result = costs.append_call(self.ledger, record(0.01), None, NOW, kind=kind, model=model)
            self.assertTrue(result.ok, result.message)
        lines = [key_pairs(line) for line in self.raw_lines()]
        self.assertEqual(len(lines), 5)
        for pairs, (kind, model) in zip(lines, sent_to):
            self.assertEqual([key for key, _ in pairs], LINE_KEYS)
            self.assertEqual((dict(pairs)["kind"], dict(pairs)["model"]), (kind, model))

    def test_model_is_the_id_the_call_was_sent_to_not_the_reply_field(self):
        reply_model = "provider/text-from-the-reply"
        self.append(0.01, model="lab-b/two")
        costs.append_call(self.ledger, record(0.01, model=reply_model), None, NOW,
                          kind=costs.CALL_REVIEW, model="lab-c/three")
        self.assertEqual([line["model"] for line in self.lines()], ["lab-b/two", "lab-c/three"])
        with open(self.ledger, encoding="utf-8") as handle:
            self.assertNotIn(reply_model, handle.read())

    def test_kind_and_model_are_required(self):
        with self.assertRaises(TypeError):
            costs.append_call(self.ledger, record(0.01), None, NOW)
        with self.assertRaises(TypeError):
            costs.append_call(self.ledger, record(0.01), None, NOW, kind=costs.CALL_ANSWER)
        self.assertFalse(os.path.exists(self.ledger))

    def test_unknown_kind_or_unusable_model_writes_nothing(self):
        bad = [("council", "lab-a/one"), (None, "lab-a/one"), ("answer", ""),
               ("answer", None), ("answer", 5)]
        for kind, model in bad:
            with self.subTest(kind=kind, model=model):
                with self.assertRaises((TypeError, ValueError)):
                    costs.append_call(self.ledger, record(0.01), None, NOW, kind=kind, model=model)
        self.assertFalse(os.path.exists(self.ledger))

    def test_month_spend_reads_old_and_new_lines_alike(self):
        self.write_ledger(
            '{"at": "2026-11-20T10:00:00Z", "cost": 0.01, "estimated": false, "byok": false}\n'
            '{"at": "2026-11-21T10:00:00Z", "cost": 0.25, "estimated": true, "byok": false}\n'
            '{"at": "2026-11-22T10:00:00Z", "cost": 0.5, "estimated": false, "byok": false, '
            '"kind": "chairman", "model": "lab-d/four"}\n')
        self.append(0.125, kind=costs.CALL_REVIEW, model="lab-b/two")
        spend = costs.read_month_spend(self.ledger, NOW)
        self.assertTrue(spend.ok, spend.message)
        # 0.01 + 0.25 + 0.5 + 0.125 = 0.885 over 4 lines, one of them estimated.
        self.assertEqual(spend.total, Decimal("0.885"))
        self.assertEqual(spend.entries, 4)
        self.assertEqual(spend.estimated_entries, 1)


# -- The estimate does not move ------------------------------------------------

# The four default models at the listed prices (dollars per token):
# $8 / $40, $2 / $10, $2 / $10 and $2 / $6 per million tokens.
DEFAULT_PRICED = [
    {"id": "openai/gpt-6.2-astra", "pricing": {"prompt": "0.000008", "completion": "0.00004"}},
    {"id": "google/gemini-4-argon", "pricing": {"prompt": "0.000002", "completion": "0.00001"}},
    {"id": "anthropic/claude-sonnet-5.5", "pricing": {"prompt": "0.000002", "completion": "0.00001"}},
    {"id": "x-ai/grok-4.7", "pricing": {"prompt": "0.000002", "completion": "0.000006"}},
]


def default_estimate(**extra):
    return costs.estimate_run(
        package_bytes=2000,
        council_models=[m["id"] for m in DEFAULT_PRICED],
        chairman_model="google/gemini-4-argon", checker_model="google/gemini-4-argon",
        checker_max_passes=2, models=DEFAULT_PRICED, max_output_tokens=8000,
        answer_tokens=1500, reasoning_multiplier=3, bytes_per_token=4, **extra)


class TestEstimateUnchanged(unittest.TestCase):
    def test_figures_without_prompt_overhead(self):
        est = default_estimate()
        self.assertTrue(est.ok, est.message)
        self.assertEqual(est.paid_calls, 12)
        # 2000 bytes / 4 = 500 prompt tokens; output 1500 x 3 = 4500 tokens (cap 8000);
        # each answer forwarded at 1500 tokens, four answers 6000.
        # Answers (500 in): astra 0.004 + 0.18, three others 0.001 + 0.045 / 0.045 / 0.027
        #   = 0.184 + 0.046 + 0.046 + 0.028 = 0.304.
        # Reviews (500 + 3 x 1500 = 5000 in): 0.04 + 0.18, 0.01 + 0.045 twice, 0.01 + 0.027
        #   = 0.22 + 0.055 + 0.055 + 0.037 = 0.367.
        # Chairman (500 + 6000 + 6000 = 12500 in): 0.025 + 0.045 = 0.07.
        # Two checker passes (500 in): 2 x (0.001 + 0.045) = 0.092.
        # Second look (500 + 6000 = 6500 in): 0.013 + 0.045 = 0.058.
        # Total 0.304 + 0.367 + 0.07 + 0.092 + 0.058 = 0.891.
        self.assertEqual(est.total, Decimal("0.891"))
        # At the cap (8000 out): inputs 0.007 + 0.07 + 0.025 + 0.002 + 0.013 = 0.117;
        # outputs 2 x (0.32 + 0.08 + 0.08 + 0.048) + 0.08 + 2 x 0.08 + 0.08 = 1.376;
        # 0.117 + 1.376 = 1.493.
        self.assertEqual(est.total_at_cap, Decimal("1.493"))

    def test_figures_with_the_shipped_prompt_overhead(self):
        from backend import orchestrator
        est = default_estimate(prompt_overhead_bytes=dict(orchestrator.PROMPT_OVERHEAD_BYTES))
        self.assertTrue(est.ok, est.message)
        # Recorded at the shipped prompts before the call records gained their new
        # fields: the overhead added input only, so both figures moved by the same
        # 0.007884: 0.891 + 0.007884 and 1.493 + 0.007884. The checker's
        # instructions are now 11 bytes shorter (1,431 to 1,420 bytes of overhead),
        # so each pass reads ceil(3420 / 4) = 855 tokens instead of 858: 2 passes
        # x 3 tokens x 2e-6 = 0.000012 less, 0.898872 and 1.500872. Without the
        # blocking flag the instructions are 47 bytes shorter (1,373 bytes of
        # overhead), so each pass reads ceil(3373 / 4) = 844 tokens instead of 855:
        # 2 passes x 11 tokens x 2e-6 = 0.000044 less, 0.898828 and 1.500828.
        self.assertEqual(est.total, Decimal("0.898828"))
        self.assertEqual(est.total_at_cap, Decimal("1.500828"))


if __name__ == "__main__":
    unittest.main()
