"""Tests for backend/config.py: reading, decoding and checking the settings,
the manifest's agreement with them, and the model-id check.

Standard library only. Runs on Python 3.9 and later. No network: the model
list comes from the fake in tests/fake_openrouter.py, and every id used here
is synthetic except the shipped defaults, which are checked as defaults.
"""

import ast
import json
import os
import sys
import unittest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)
if TESTS_DIR not in sys.path:
    sys.path.insert(0, TESTS_DIR)

import netguard  # noqa: E402
import fake_openrouter as fake_or  # noqa: E402
from backend import config  # noqa: E402
from backend import openrouter  # noqa: E402

MANIFEST_PATH = os.path.join(REPO_ROOT, ".claude-plugin", "plugin.json")
CONFIG_PATH = os.path.join(REPO_ROOT, "backend", "config.py")
BACKEND_DIR = os.path.join(REPO_ROOT, "backend")
SERVER_KEY = "council"

FAKE_KEY = "sk-or-v1-test-FAKE-0a1b2c3d4e5f60718293a4b5c6d7e8f9"
HOME = "/home/example"
PREFIX = "CLAUDE_PLUGIN_OPTION_"

# Every setting this plugin declares, with its default, written out by hand
# from the architecture's settings table.
# The four model settings, the reasoning effort and the per-run limit are
# those of the default preset, balanced.
EXPECTED_DEFAULTS = {
    "preset": "balanced",
    "council_models": (
        "~openai/gpt-sol-latest", "~google/gemini-flash-latest",
        "~anthropic/claude-sonnet-latest", "meta/muse-wonder",
    ),
    "chairman_model": "~anthropic/claude-opus-latest",
    "checker_model": "~google/gemini-pro-latest",  # the preset's checker
    "reasoning_effort": "medium",  # balanced sends medium
    "checker_max_passes": 4,
    "confidence_high_agreement": 1.0,
    "confidence_medium_agreement": 0.75,
    "confidence_ranking_consensus": 0.6666,
    "confidence_ranking_min_voters": 2,
    "staleness_days": 30,
    "per_run_limit_usd": 2.0,
    "monthly_limit_usd": 20.0,
    "save_runs": True,
    "runs_dir": "/home/example/.llm-council/runs",
    "min_answers": 3,
    "request_timeout_seconds": 300.0,
    "max_output_tokens": 16000,
    "ledger_path": "/home/example/.llm-council/ledger.jsonl",
    "estimate_answer_tokens": 1500,
    "estimate_reasoning_multiplier": 3.0,
    "estimate_bytes_per_token": 4.0,
    "details_max_chars": 40000,
    "run_deadline_seconds": 1200.0,
    "ticket_lifetime_seconds": 600,
    "run_lifetime_seconds": 3600,
    "web_search": True,  # balanced searches
    "web_search_engine": "exa",
    "web_search_max_uses": 3,
    "web_search_max_results": 5,
    "web_search_max_characters": 2000,
    "web_search_price_usd": 0.007,
    "web_search_step_overhead_tokens": 1300,
    "web_search_max_sources": 15,
}
ALL_KEYS = set(EXPECTED_DEFAULTS) | {"openrouter_api_key"}

# One override per setting: the text as it arrives, and the value expected.
OVERRIDES = {
    "preset": ("balanced", "balanced"),
    "reasoning_effort": ("high", "high"),
    "council_models": ("lab-a/one,lab-b/two,lab-e/five", ("lab-a/one", "lab-b/two", "lab-e/five")),
    "chairman_model": ("lab-c/three", "lab-c/three"),
    "checker_model": ("lab-d/four", "lab-d/four"),
    "checker_max_passes": ("6", 6),
    "confidence_high_agreement": ("0.9", 0.9),
    "confidence_medium_agreement": ("0.6", 0.6),
    "confidence_ranking_consensus": ("1", 1.0),
    "confidence_ranking_min_voters": ("3", 3),
    "staleness_days": ("7", 7),
    "per_run_limit_usd": ("0.75", 0.75),
    "monthly_limit_usd": ("5.5", 5.5),
    "save_runs": ("false", False),
    "runs_dir": ("/srv/council-runs", "/srv/council-runs"),
    "min_answers": ("4", 4),
    "request_timeout_seconds": ("30", 30.0),
    "max_output_tokens": ("1000", 1000),
    "ledger_path": ("/srv/council/spend.jsonl", "/srv/council/spend.jsonl"),
    "estimate_answer_tokens": ("900", 900),
    "estimate_reasoning_multiplier": ("2.5", 2.5),
    "estimate_bytes_per_token": ("3.5", 3.5),
    "details_max_chars": ("5000", 5000),
    "run_deadline_seconds": ("0.5", 0.5),
    "ticket_lifetime_seconds": ("120", 120),
    "run_lifetime_seconds": ("7200", 7200),
    "web_search": ("off", False),
    "web_search_engine": ("perplexity", "perplexity"),
    "web_search_max_uses": ("2", 2),
    "web_search_max_results": ("8", 8),
    "web_search_max_characters": ("500", 500),
    "web_search_price_usd": ("0.005", 0.005),
    "web_search_step_overhead_tokens": ("900", 900),
    "web_search_max_sources": ("30", 30),
}

# Manifest form of each kind, written by hand from the plugins reference.
MANIFEST_TYPE = {
    config.KIND_SECRET: ("string", False),
    config.KIND_STRING: ("string", False),
    config.KIND_MODEL_LIST: ("string", True),
    config.KIND_NUMBER: ("number", False),
    config.KIND_INTEGER: ("number", False),
    config.KIND_BOOLEAN: ("boolean", False),
    config.KIND_PATH: ("string", False),
}

# Standard-library modules config.py may import, written by hand.
STDLIB_IMPORTS = {"dataclasses", "math", "os", "re", "typing"}

# A protocol field name in the tool server that starts like a vendor prefix
# but is not a model id.
NOT_A_MODEL_ID = {"anthropic/requiresUserInteraction"}


def env(**values):
    """An environment mapping with HOME set and each option under its variable name."""
    mapping = {"HOME": HOME}
    for key, value in values.items():
        mapping[PREFIX + key.upper()] = value
    return mapping


def load(**values):
    return config.load_config(env(**values))


def load_manifest():
    with open(MANIFEST_PATH, encoding="utf-8") as handle:
        return json.load(handle)


class TestRawRead(unittest.TestCase):
    def test_variable_name(self):
        self.assertEqual(config.env_name("save_runs"), "CLAUDE_PLUGIN_OPTION_SAVE_RUNS")

    def test_unset_forms(self):
        cases = [
            ({}, None),
            ({"CLAUDE_PLUGIN_OPTION_CHAIRMAN_MODEL": ""}, None),
            ({"CLAUDE_PLUGIN_OPTION_CHAIRMAN_MODEL": "   "}, None),
            ({"CLAUDE_PLUGIN_OPTION_CHAIRMAN_MODEL": "${user_config.chairman_model}"}, None),
            ({"CLAUDE_PLUGIN_OPTION_CHAIRMAN_MODEL": "x${user_config.other}"}, None),
            ({"CLAUDE_PLUGIN_OPTION_CHAIRMAN_MODEL": "lab/x"}, "lab/x"),
        ]
        for mapping, expected in cases:
            with self.subTest(mapping=mapping):
                self.assertEqual(config.read_raw(mapping, "chairman_model"), expected)


class TestDecoders(unittest.TestCase):
    def test_accepted_text(self):
        table = [
            (config.decode_number, "2", 2.0),
            (config.decode_number, "0.75", 0.75),
            (config.decode_number, "2.00", 2.0),
            (config.decode_number, ".5", 0.5),
            (config.decode_number, " 3 ", 3.0),
            (config.decode_number, "-1", -1.0),
            (config.decode_integer, "2", 2),
            (config.decode_integer, "3.0", 3),
            (config.decode_integer, "0" * 5000 + "7", 7),
            (config.decode_integer, "-4", -4),
            (config.decode_integer, "+3", 3),
            (config.decode_integer, "3.", 3),
            (config.decode_integer, "3.000", 3),
            (config.decode_integer, " 3.0 ", 3),
            (config.decode_secret, "  " + FAKE_KEY + "\n", FAKE_KEY),
            (config.decode_secret, "\t" + FAKE_KEY + "\r\n", FAKE_KEY),
            (config.decode_boolean, "true", True),
            (config.decode_boolean, "false", False),
            (config.decode_string, " lab/x ", "lab/x"),
            (config.decode_model_list, "lab/a,lab/b", ("lab/a", "lab/b")),
            (config.decode_model_list, " lab/a , lab/b ", ("lab/a", "lab/b")),
            (config.decode_model_list, "lab/a", ("lab/a",)),
            (config.decode_model_list, "openai/gpt-x:batch,openai/gpt-x",
             ("openai/gpt-x:batch", "openai/gpt-x")),
        ]
        for decoder, text, expected in table:
            with self.subTest(decoder=decoder.__name__, text=text[:20]):
                value = decoder(text)
                self.assertEqual(value, expected)
                self.assertIs(type(value), type(expected))

    def test_refused_text(self):
        table = [
            (config.decode_number, "nan"),
            (config.decode_number, "inf"),
            (config.decode_number, "-Infinity"),
            (config.decode_number, "1e999"),
            (config.decode_number, "1e3"),
            (config.decode_number, "1_000"),
            (config.decode_number, "١٢"),  # Arabic-Indic digits
            (config.decode_number, "３"),  # full-width 3
            (config.decode_number, "two"),
            (config.decode_number, "1" * 5000),
            (config.decode_number, "0x10"),
            (config.decode_integer, "2.5"),
            (config.decode_integer, "1" * 5000),
            (config.decode_integer, "9" * 400),
            (config.decode_integer, "nan"),
            (config.decode_integer, "٣"),
            (config.decode_integer, "2.0000000000000001"),
            (config.decode_integer, "3.0000000000000000000001"),
            (config.decode_integer, "2.9999999999999999"),
            (config.decode_integer, ".0"),
            (config.decode_boolean, "True"),
            (config.decode_boolean, "yes"),
            (config.decode_boolean, "1"),
            (config.decode_model_list, "lab/a,,lab/b"),
            (config.decode_model_list, "lab/a,"),
            (config.decode_model_list, ","),
            (config.decode_model_list, "lab/a,lab/a"),
            (config.decode_model_list, "lab/a, lab/a "),
            (config.decode_model_list, ",".join("lab/m%d" % i for i in range(27))),
            (config.decode_model_list, "lab/a b,lab/c"),
            (config.decode_model_list, "lab/a\tb"),
            (config.decode_model_list, "lab/a,lab/b\nlab/c"),
        ]
        for decoder, text in table:
            with self.subTest(decoder=decoder.__name__, text=text[:20]):
                with self.assertRaises(config.InvalidValue) as caught:
                    decoder(text)
                self.assertTrue(str(caught.exception).strip())

    def test_twenty_six_models_are_allowed(self):
        text = ",".join("lab/m%d" % i for i in range(26))
        self.assertEqual(len(config.decode_model_list(text)), 26)

    def test_path(self):
        table = [
            ("~/.llm-council/runs", "/home/example/.llm-council/runs"),
            ("~", "/home/example"),
            ("/srv/runs/", "/srv/runs"),
            ("/srv/a/../runs", "/srv/runs"),
            ("  /srv/runs \n", "/srv/runs"),
            (" ~/runs\t", "/home/example/runs"),
        ]
        for text, expected in table:
            with self.subTest(text=text):
                self.assertEqual(config.decode_path(text, {"HOME": HOME}), expected)
        for text in ("runs", "./runs", "~no-such-user-for-this-test/runs", "~root/runs",
                     "~root", " ~root/runs"):
            with self.subTest(text=text):
                with self.assertRaises(config.InvalidValue):
                    config.decode_path(text, {"HOME": HOME})

    def test_path_home_comes_only_from_the_mapping(self):
        for mapping in ({}, {"HOME": ""}, {"OTHER": HOME}):
            for text in ("~", "~/runs"):
                with self.subTest(mapping=mapping, text=text):
                    with self.assertRaises(config.InvalidValue) as caught:
                        config.decode_path(text, mapping)
                    self.assertIn("HOME", str(caught.exception))
        # An absolute path needs no HOME.
        self.assertEqual(config.decode_path("/srv/runs", {}), "/srv/runs")


class TestDefaultsAndOverrides(unittest.TestCase):
    def test_every_setting_is_declared(self):
        self.assertEqual({s.key for s in config.SETTINGS}, ALL_KEYS)

    def test_defaults(self):
        loaded = load()
        for key, expected in EXPECTED_DEFAULTS.items():
            with self.subTest(key=key):
                self.assertEqual(getattr(loaded, key), expected)
                self.assertIs(type(getattr(loaded, key)), type(expected))
        self.assertIsNone(loaded.openrouter_api_key)
        self.assertIs(loaded.has_api_key, False)

    def test_defaults_as_the_server_receives_them(self):
        # Unset options with a default arrive in the server as the default's text.
        # Options without a default arrive as their unsubstituted text.
        loaded = load(
            preset="balanced",
            council_models="${user_config.council_models}",
            chairman_model="${user_config.chairman_model}",
            checker_model="${user_config.checker_model}",
            reasoning_effort="${user_config.reasoning_effort}",
            checker_max_passes="4", staleness_days="30",
            per_run_limit_usd="${user_config.per_run_limit_usd}",
            confidence_high_agreement="1", confidence_medium_agreement="0.75",
            confidence_ranking_consensus="0.6666", confidence_ranking_min_voters="2",
            monthly_limit_usd="20", save_runs="true", runs_dir="~/.llm-council/runs",
            min_answers="3", request_timeout_seconds="300", max_output_tokens="16000",
            ledger_path="~/.llm-council/ledger.jsonl", estimate_answer_tokens="1500",
            estimate_reasoning_multiplier="3", estimate_bytes_per_token="4",
            details_max_chars="40000", run_deadline_seconds="1200",
            ticket_lifetime_seconds="600", run_lifetime_seconds="3600",
            web_search="${user_config.web_search}", web_search_engine="exa",
            web_search_max_uses="3", web_search_max_results="5",
            web_search_max_characters="2000", web_search_price_usd="0.007",
            web_search_step_overhead_tokens="1300", web_search_max_sources="15",
        )
        for key, expected in EXPECTED_DEFAULTS.items():
            with self.subTest(key=key):
                self.assertEqual(getattr(loaded, key), expected)

    def test_each_override(self):
        for key, (text, expected) in OVERRIDES.items():
            with self.subTest(key=key):
                loaded = load(**{key: text})
                self.assertEqual(getattr(loaded, key), expected)
                self.assertIs(type(getattr(loaded, key)), type(expected))

    def test_key_override(self):
        loaded = load(openrouter_api_key=FAKE_KEY)
        self.assertEqual(loaded.openrouter_api_key, FAKE_KEY)
        self.assertIs(loaded.has_api_key, True)

    def test_key_surrounding_whitespace_is_removed(self):
        loaded = load(openrouter_api_key="  " + FAKE_KEY + "\n")
        self.assertEqual(loaded.openrouter_api_key, FAKE_KEY)

    def test_runs_dir_surrounding_whitespace_is_removed(self):
        self.assertEqual(load(runs_dir="/srv/council-runs \n").runs_dir, "/srv/council-runs")
        self.assertEqual(load(runs_dir=" /srv/council-runs").runs_dir, "/srv/council-runs")

    def test_unsubstituted_key_is_unset(self):
        loaded = load(openrouter_api_key="${user_config.openrouter_api_key}")
        self.assertIsNone(loaded.openrouter_api_key)
        self.assertIs(loaded.has_api_key, False)

    def test_checker_stays_the_presets_under_an_overridden_chairman(self):
        loaded = load(chairman_model="lab-c/three")
        self.assertEqual(loaded.checker_model, "~google/gemini-pro-latest")

    def test_min_answers_may_equal_the_lineup(self):
        loaded = load(council_models="lab/a,lab/b", min_answers="2")
        self.assertEqual(loaded.min_answers, 2)

    def test_config_is_frozen(self):
        loaded = load()
        with self.assertRaises(Exception):
            loaded.save_runs = False

    def test_loading_reads_only_the_mapping(self):
        mapping = env()
        before = dict(mapping)
        config.load_config(mapping)
        self.assertEqual(mapping, before)


class TestInvalidValues(unittest.TestCase):
    def assert_refused(self, setting, **values):
        with self.assertRaises(config.ConfigError) as caught:
            load(**values)
        error = caught.exception
        self.assertIn(setting, [key for key, _ in error.problems])
        self.assertIn(setting, str(error))
        self.assertTrue(str(error).endswith("."))
        self.assertNotIn("Traceback", str(error))
        return error

    def test_refusals_name_the_setting(self):
        cases = [
            ("per_run_limit_usd", {"per_run_limit_usd": "-1"}),
            ("per_run_limit_usd", {"per_run_limit_usd": "0"}),
            ("monthly_limit_usd", {"monthly_limit_usd": "-0.5"}),
            ("monthly_limit_usd", {"monthly_limit_usd": "nan"}),
            ("checker_max_passes", {"checker_max_passes": "7"}),
            ("checker_max_passes", {"checker_max_passes": "0"}),
            ("checker_max_passes", {"checker_max_passes": "2.5"}),
            ("staleness_days", {"staleness_days": "-1"}),
            ("staleness_days", {"staleness_days": "1e999"}),
            ("request_timeout_seconds", {"request_timeout_seconds": "0"}),
            ("request_timeout_seconds", {"request_timeout_seconds": "-5"}),
            ("request_timeout_seconds", {"request_timeout_seconds": "inf"}),
            ("run_deadline_seconds", {"run_deadline_seconds": "0"}),
            ("run_deadline_seconds", {"run_deadline_seconds": "-5"}),
            ("run_deadline_seconds", {"run_deadline_seconds": "soon"}),
            ("max_output_tokens", {"max_output_tokens": "0"}),
            ("max_output_tokens", {"max_output_tokens": "-8000"}),
            ("max_output_tokens", {"max_output_tokens": "1" * 5000}),
            ("max_output_tokens", {"max_output_tokens": "٨٠٠٠"}),
            ("min_answers", {"min_answers": "1"}),
            ("min_answers", {"min_answers": "5"}),
            ("min_answers", {"council_models": "lab/a,lab/b"}),
            ("min_answers", {"council_models": "lab/a"}),
            ("council_models", {"council_models": ","}),
            ("council_models", {"council_models": "lab/a,,lab/b,lab/c"}),
            ("council_models", {"council_models": "lab/a,lab/b,lab/a"}),
            ("council_models", {"council_models": ",".join("lab/m%d" % i for i in range(27))}),
            ("save_runs", {"save_runs": "yes"}),
            ("save_runs", {"save_runs": "TRUE"}),
            ("runs_dir", {"runs_dir": "relative/runs"}),
            ("runs_dir", {"runs_dir": "~someone/runs"}),
            ("checker_max_passes", {"checker_max_passes": "2.0000000000000001"}),
            ("council_models", {"council_models": "lab/a b,lab/c,lab/d"}),
            ("ledger_path", {"ledger_path": "relative/ledger.jsonl"}),
            ("estimate_answer_tokens", {"estimate_answer_tokens": "0"}),
            ("estimate_answer_tokens", {"estimate_answer_tokens": "1.5"}),
            ("estimate_reasoning_multiplier", {"estimate_reasoning_multiplier": "0"}),
            ("estimate_reasoning_multiplier", {"estimate_reasoning_multiplier": "-1"}),
            ("estimate_bytes_per_token", {"estimate_bytes_per_token": "0"}),
            ("estimate_bytes_per_token", {"estimate_bytes_per_token": "inf"}),
            ("details_max_chars", {"details_max_chars": "1999"}),
            ("details_max_chars", {"details_max_chars": "40000.5"}),
        ]
        for setting, values in cases:
            with self.subTest(setting=setting, values={k: v[:20] for k, v in values.items()}):
                self.assert_refused(setting, **values)

    def test_every_problem_is_reported(self):
        error = self.assert_refused(
            "save_runs", save_runs="maybe", checker_max_passes="9",
            per_run_limit_usd="-2",
        )
        self.assertEqual(
            sorted(key for key, _ in error.problems),
            ["checker_max_passes", "per_run_limit_usd", "save_runs"],
        )

    def test_messages_say_what_to_do(self):
        error = self.assert_refused("checker_max_passes", checker_max_passes="7")
        text = str(error)
        self.assertIn("1", text)
        self.assertIn("6", text)
        self.assertIn("settings", text)

    def test_messages_do_not_echo_values(self):
        long_digits = "7" * 5000
        error = self.assert_refused("max_output_tokens", max_output_tokens=long_digits)
        self.assertNotIn(long_digits, str(error))
        self.assertLess(len(str(error)), 1000)

    def test_ledger_path_needs_home_from_the_mapping(self):
        mapping = env(runs_dir="/srv/runs")
        del mapping["HOME"]
        with self.assertRaises(config.ConfigError) as caught:
            config.load_config(mapping)
        self.assertEqual([key for key, _ in caught.exception.problems], ["ledger_path"])
        self.assertIn("HOME", str(caught.exception))
        self.assertEqual(
            config.load_config(dict(mapping, **{PREFIX + "LEDGER_PATH": "/srv/l.jsonl"})).ledger_path,
            "/srv/l.jsonl")

    def test_runs_dir_needs_home_from_the_mapping(self):
        # The ledger path is set absolute so that only runs_dir needs HOME here.
        mapping = env(ledger_path="/srv/ledger.jsonl")
        del mapping["HOME"]
        for values in ({}, {PREFIX + "RUNS_DIR": "~/runs"}):
            with self.subTest(values=values):
                with self.assertRaises(config.ConfigError) as caught:
                    config.load_config(dict(mapping, **values))
                self.assertEqual([key for key, _ in caught.exception.problems], ["runs_dir"])
                self.assertIn("HOME", str(caught.exception))
        self.assertEqual(
            config.load_config(dict(mapping, **{PREFIX + "RUNS_DIR": "/srv/runs"})).runs_dir,
            "/srv/runs")

    def test_config_error_is_a_value_error(self):
        self.assertTrue(issubclass(config.ConfigError, ValueError))


class TestKeySecrecy(unittest.TestCase):
    def test_key_not_in_repr_or_str(self):
        loaded = load(openrouter_api_key=FAKE_KEY)
        for text in (repr(loaded), str(loaded), "%s" % (loaded,), "{}".format(loaded)):
            self.assertNotIn(FAKE_KEY, text)
            self.assertNotIn(FAKE_KEY[-12:], text)
        self.assertIn("chairman_model", repr(loaded))

    def test_key_not_in_error_text(self):
        with self.assertRaises(config.ConfigError) as caught:
            load(openrouter_api_key=FAKE_KEY, save_runs="nope", min_answers="1",
                 council_models="lab/a,lab/a")
        error = caught.exception
        for text in (str(error), repr(error), repr(error.problems), repr(error.args)):
            self.assertNotIn(FAKE_KEY, text)
            self.assertNotIn(FAKE_KEY[-12:], text)

    def test_key_with_inner_whitespace_or_control_character_is_refused(self):
        head, tail = FAKE_KEY[:20], FAKE_KEY[20:]
        for inner in (" ", "\t", "\n", "\r", "\x00", "\x1b", "\x7f"):
            with self.subTest(inner=repr(inner)):
                with self.assertRaises(config.ConfigError) as caught:
                    load(openrouter_api_key=" " + head + inner + tail + "\n")
                error = caught.exception
                self.assertEqual([key for key, _ in error.problems], ["openrouter_api_key"])
                text = str(error) + repr(error) + repr(error.problems)
                self.assertIn("openrouter_api_key", str(error))
                self.assertIn("settings", str(error))
                self.assertNotIn(head, text)
                self.assertNotIn(tail, text)
                self.assertNotIn("sk-or", text)

    def test_key_not_in_model_check_text(self):
        loaded = load(openrouter_api_key=FAKE_KEY, council_models="lab/a,lab/b",
                      chairman_model="lab/a", min_answers="2")
        fake = fake_or.FakeOpenRouter().serve_model_list([{"id": "lab/a"}])
        check = config.check_model_ids(loaded, openrouter.list_models(timeout=5, transport=fake))
        self.assertNotIn(FAKE_KEY, repr(check) + check.message)


class TestManifestAgreement(unittest.TestCase):
    def test_option_keys_match_settings(self):
        options = load_manifest()["userConfig"]
        self.assertEqual(list(options), [s.key for s in config.SETTINGS])

    def test_env_block_matches_settings(self):
        env_block = load_manifest()["mcpServers"][SERVER_KEY]["env"]
        expected = {
            "CLAUDE_PLUGIN_OPTION_" + s.key.upper(): "${user_config.%s}" % s.key
            for s in config.SETTINGS
        }
        self.assertEqual(env_block, expected)

    def test_types_defaults_and_bounds_match(self):
        options = load_manifest()["userConfig"]
        for setting in config.SETTINGS:
            with self.subTest(key=setting.key):
                spec = options[setting.key]
                manifest_type, multiple = MANIFEST_TYPE[setting.kind]
                self.assertEqual(spec["type"], manifest_type)
                self.assertEqual(spec.get("multiple", False), multiple)
                if setting.default is None:
                    self.assertNotIn("default", spec)
                elif multiple:
                    self.assertEqual(spec["default"], list(setting.default))
                else:
                    self.assertEqual(spec["default"], setting.default)
                    self.assertIs(type(spec["default"]) is bool, type(setting.default) is bool)
                lower = setting.minimum if setting.minimum is not None else setting.above
                self.assertEqual(spec.get("min"), lower)
                self.assertEqual(spec.get("max"), setting.maximum)
                self.assertEqual(spec.get("sensitive", False), setting.sensitive)
                self.assertEqual(spec.get("required", False), setting.required)

    def test_shipped_defaults_by_hand(self):
        options = load_manifest()["userConfig"]
        self.assertEqual(options["preset"]["default"], "balanced")
        for key in ("council_models", "chairman_model", "checker_model", "reasoning_effort",
                    "per_run_limit_usd"):
            self.assertNotIn("default", options[key])
        self.assertEqual(options["checker_max_passes"]["default"], 4)
        self.assertEqual(options["checker_max_passes"]["max"], 6)
        self.assertEqual(options["confidence_high_agreement"]["default"], 1.0)
        self.assertEqual(options["confidence_medium_agreement"]["default"], 0.75)
        self.assertEqual(options["confidence_ranking_consensus"]["default"], 0.6666)
        self.assertEqual(options["confidence_ranking_min_voters"]["default"], 2)
        self.assertEqual(options["confidence_ranking_min_voters"]["min"], 2)
        self.assertEqual(options["staleness_days"]["default"], 30)
        self.assertEqual(options["monthly_limit_usd"]["default"], 20)
        self.assertIs(options["save_runs"]["default"], True)
        self.assertEqual(options["runs_dir"]["default"], "~/.llm-council/runs")
        self.assertEqual(options["min_answers"]["default"], 3)
        self.assertEqual(options["min_answers"]["min"], 2)
        self.assertEqual(options["request_timeout_seconds"]["default"], 300)
        self.assertEqual(options["max_output_tokens"]["default"], 16000)
        self.assertEqual(options["ledger_path"]["default"], "~/.llm-council/ledger.jsonl")
        self.assertEqual(options["estimate_answer_tokens"]["default"], 1500)
        self.assertEqual(options["estimate_reasoning_multiplier"]["default"], 3)
        self.assertEqual(options["estimate_bytes_per_token"]["default"], 4)
        self.assertEqual(options["details_max_chars"]["default"], 40000)
        self.assertEqual(options["details_max_chars"]["min"], 2000)
        self.assertEqual(options["run_deadline_seconds"]["default"], 1200)
        self.assertEqual(options["run_deadline_seconds"]["min"], 0)
        self.assertEqual(options["ticket_lifetime_seconds"]["default"], 600)
        self.assertEqual(options["run_lifetime_seconds"]["default"], 3600)

    def test_structure(self):
        manifest = load_manifest()
        options = manifest["userConfig"]
        allowed = {"type", "title", "description", "required", "default", "multiple",
                   "sensitive", "min", "max"}
        for key, spec in options.items():
            with self.subTest(key=key):
                self.assertRegex(key, r"\A[a-z][a-z0-9_]*\Z")
                self.assertLessEqual(set(spec), allowed)  # no "options" pick-lists
                for field in ("title", "description"):
                    self.assertTrue(spec[field].strip())
                    self.assertNotIn("—", spec[field])

    def test_preset_options_and_their_descriptions(self):
        manifest = load_manifest()
        options = manifest["userConfig"]
        self.assertEqual(list(options)[:2], ["openrouter_api_key", "preset"])
        self.assertEqual(list(options).index("reasoning_effort"),
                         list(options).index("checker_model") + 1)
        self.assertEqual(options["preset"]["type"], "string")
        self.assertEqual(options["preset"]["default"], "balanced")
        self.assertEqual(options["reasoning_effort"]["type"], "string")
        self.assertNotIn("default", options["reasoning_effort"])
        env_block = manifest["mcpServers"][SERVER_KEY]["env"]
        self.assertEqual(env_block["CLAUDE_PLUGIN_OPTION_PRESET"], "${user_config.preset}")
        self.assertEqual(env_block["CLAUDE_PLUGIN_OPTION_REASONING_EFFORT"],
                         "${user_config.reasoning_effort}")
        for key in ("council_models", "chairman_model", "checker_model", "reasoning_effort",
                    "per_run_limit_usd"):
            with self.subTest(key=key):
                self.assertNotIn("default", options[key])
                self.assertIn("empty value takes the preset's", options[key]["description"])
        for name in ("budget", "balanced", "max", "karpathy"):
            self.assertIn(name, options["preset"]["description"])
        self.assertNotIn("chairman", options["checker_model"]["description"].lower())

    def test_descriptions_carry_the_needed_warnings(self):
        options = load_manifest()["userConfig"]
        self.assertIn("comma", options["council_models"]["description"])
        for key in ("save_runs", "runs_dir"):
            with self.subTest(key=key):
                text = options[key]["description"]
                for phrase in ("question", "excerpts of files", "absolute paths", "stance"):
                    self.assertIn(phrase, text)


# The whole numbers 1 and 2 are not scanned for. They equal per-run limits of
# the presets, but they also appear across backend/ as counts, indents, steps and
# the smallest number of answers, and those cannot be told apart from a limit.
# A limit written as a decimal (1.0, 2.00, 10.0) is still caught, and so are the
# whole numbers 10 and 20.
WHOLE_NUMBERS_NOT_SCANNED = {1, 2}
# The one whole 10 in backend/ that is not a limit: the base of a decimal
# number, by file and by the text of its line. Any other 10 is a finding.
KNOWN_NUMBER_USES = {("storage.py", "_TOO_LARGE_INTEGER = 10 ** MAX_INTEGER_DIGITS"): 10}


def vendor_prefixes(model_ids):
    """Each id's vendor prefix in both forms: "vendor/" and "~vendor/"."""
    prefixes = set()
    for model_id in model_ids:
        vendor = model_id.split("/", 1)[0].lstrip("~")
        prefixes.update({vendor + "/", "~" + vendor + "/"})
    return prefixes


def scan_for_hardcoding(source, model_ids, dollar_defaults):
    """Return (line, literal) for each literal that looks like a hardcoded setting."""
    prefixes = vendor_prefixes(model_ids)
    found = []
    for node in ast.walk(ast.parse(source)):
        if not isinstance(node, ast.Constant):
            continue
        value = node.value
        if isinstance(value, str) and value not in NOT_A_MODEL_ID:
            if any(model_id in value for model_id in model_ids) or \
                    any(prefix in value for prefix in prefixes):
                found.append((node.lineno, value))
        # A dollar default is caught written as a decimal (20.0) or as a whole
        # number (20). True and False are not numbers here.
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            continue
        if isinstance(value, int) and value in WHOLE_NUMBERS_NOT_SCANNED:
            continue
        if value in dollar_defaults:
            found.append((node.lineno, value))
    return found


class TestNoHardcodedSettings(unittest.TestCase):
    def defaults(self):
        """Every model id and every limit of the preset table, and the dollar
        defaults of the settings."""
        model_ids, dollars = set(), set()
        for preset in config.PRESETS:
            model_ids.update(preset.council_models)
            model_ids.update((preset.chairman_model, preset.checker_model))
            dollars.add(preset.per_run_limit_usd)
        dollars.update(s.default for s in config.SETTINGS
                       if s.key.endswith("_usd") and s.default is not None)
        return model_ids, dollars

    def test_the_scan_draws_on_the_whole_table(self):
        model_ids, dollars = self.defaults()
        self.assertEqual(len(model_ids), 14)  # the 14 ids of the four presets
        # The per-run limits, the monthly limit and the price of one search.
        self.assertEqual(dollars, {1.0, 2.0, 10.0, 20.0, 0.007})
        self.assertEqual(vendor_prefixes(["~openai/gpt-x", "x-ai/grok-y"]),
                         {"openai/", "~openai/", "x-ai/", "~x-ai/"})

    def test_scanner_catches_preset_literals(self):
        model_ids, dollars = self.defaults()
        planted = (
            'A = "~openai/gpt-astra-latest"\n'
            'B = "x-ai/grok-4.3"\n'
            'C = "~google/some-new-model"\n'
            'D = "anthropic/some-new-model"\n'
            'E = 1.0\n'
            'F = 2.00\n'
            'G = 10.0\n'
            'H = 20\n'
            'I = 1\n'
            'J = 2\n'
            'K = 10\n'
        )
        lines = sorted(line for line, _ in scan_for_hardcoding(planted, model_ids, dollars))
        self.assertEqual(lines, [1, 2, 3, 4, 5, 6, 7, 8, 11])

    def test_scanner_catches_planted_literals(self):
        model_ids, dollars = self.defaults()
        planted = (
            'MODEL = "x-ai/grok-4.7"\n'
            'OTHER = "openai/some-new-model"\n'
            'LIMIT = 20.0\n'
            'RUN = 2.00\n'
            'COUNT = 2\n'
            'MARK = "anthropic/requiresUserInteraction"\n'
        )
        lines = sorted(line for line, _ in scan_for_hardcoding(planted, model_ids, dollars))
        self.assertEqual(lines, [1, 2, 3, 4])

    def test_scanner_catches_a_whole_number_dollar_limit(self):
        model_ids, dollars = self.defaults()
        planted = (
            'MONTHLY_CAP = 20\n'
            'INDENT = 2\n'
            'FLAG = True\n'
            'RUN = 2.0\n'
            'OTHER = 21\n'
        )
        found = scan_for_hardcoding(planted, model_ids, dollars)
        self.assertEqual(sorted(line for line, _ in found), [1, 4])

    def test_backend_outside_config_has_no_setting_literals(self):
        model_ids, dollars = self.defaults()
        names = sorted(n for n in os.listdir(BACKEND_DIR)
                       if n.endswith(".py") and n != "config.py")
        self.assertIn("council.py", names)
        for name in names:
            with self.subTest(path="backend/" + name):
                with open(os.path.join(BACKEND_DIR, name), encoding="utf-8") as handle:
                    source = handle.read()
                source_lines = source.split("\n")
                found = [(line, value) for line, value in
                         scan_for_hardcoding(source, model_ids, dollars)
                         if KNOWN_NUMBER_USES.get((name, source_lines[line - 1].strip())) != value]
                self.assertEqual(found, [])

    def test_each_known_number_use_is_still_there(self):
        # An entry whose line has gone would excuse nothing and must be removed.
        for (name, text), value in KNOWN_NUMBER_USES.items():
            with self.subTest(path="backend/" + name):
                with open(os.path.join(BACKEND_DIR, name), encoding="utf-8") as handle:
                    lines = [line.strip() for line in handle.read().split("\n")]
                self.assertEqual(lines.count(text), 1)
                self.assertIn(str(value), text)


# The web search settings' values that only config.py may hold, by hand: the
# engine names, the two words of the web_search setting, and the defaults and
# bounds that are not small counts (3, 5, 10 and 1 are counts everywhere; the
# price, 0.007, is caught by the dollar scan above).
SEARCH_TEXT_LITERALS = {"exa", "parallel", "perplexity", "on", "off"}
SEARCH_NUMBER_LITERALS = {1300, 2000, 15, 100000}


def scan_for_search_literals(source):
    """(line, literal) for each literal equal to one of the values above."""
    found = []
    for node in ast.walk(ast.parse(source)):
        if not isinstance(node, ast.Constant):
            continue
        value = node.value
        if isinstance(value, str) and value in SEARCH_TEXT_LITERALS:
            found.append((node.lineno, value))
        elif isinstance(value, int) and not isinstance(value, bool) and \
                value in SEARCH_NUMBER_LITERALS:
            found.append((node.lineno, value))
    return found


class TestNoHardcodedSearchSettings(unittest.TestCase):
    def test_the_values_are_the_settings(self):
        self.assertEqual(set(config.WEB_SEARCH_ENGINES), {"exa", "parallel", "perplexity"})
        self.assertEqual((config.WEB_SEARCH_ON, config.WEB_SEARCH_OFF), ("on", "off"))
        settings = config.SETTINGS_BY_KEY
        self.assertEqual(settings["web_search_step_overhead_tokens"].default, 1300)
        self.assertEqual(settings["web_search_max_characters"].default, 2000)
        self.assertEqual(settings["web_search_max_characters"].maximum, 100000)
        self.assertEqual(settings["web_search_max_sources"].default, 15)

    def test_the_scan_catches_planted_literals(self):
        planted = ('A = "exa"\nB = "perplexity"\nC = 1300\nD = 2000\nE = 15\nF = "on"\n'
                   'G = 3\nH = "exact"\nI = 1300.5\n')
        self.assertEqual(sorted(line for line, _ in scan_for_search_literals(planted)),
                         [1, 2, 3, 4, 5, 6])

    def test_backend_outside_config_has_no_search_literals(self):
        names = sorted(n for n in os.listdir(BACKEND_DIR)
                       if n.endswith(".py") and n != "config.py")
        for name in names:
            with self.subTest(path="backend/" + name):
                with open(os.path.join(BACKEND_DIR, name), encoding="utf-8") as handle:
                    self.assertEqual(scan_for_search_literals(handle.read()), [])


class TestModuleShape(unittest.TestCase):
    def tree(self):
        with open(CONFIG_PATH, encoding="utf-8") as handle:
            return ast.parse(handle.read())

    def test_imports_standard_library_or_backend_only(self):
        for node in ast.walk(self.tree()):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    self.assertIn(alias.name.split(".")[0], STDLIB_IMPORTS)
            elif isinstance(node, ast.ImportFrom):
                if node.level:
                    continue  # this package's own modules
                self.assertIn(node.module.split(".")[0], STDLIB_IMPORTS)

    def test_never_reads_the_process_environment(self):
        # load_config takes a mapping; the module itself never looks at os.environ.
        for node in ast.walk(self.tree()):
            if isinstance(node, ast.Attribute):
                self.assertNotIn(node.attr, {"environ", "getenv", "environb", "expanduser",
                                             "expandvars", "getpwnam", "getpwuid"})
            if isinstance(node, ast.Name):
                self.assertNotIn(node.id, {"getenv", "load_dotenv", "expanduser",
                                           "expandvars", "getpwnam", "getpwuid"})

    def test_module_level_code_only_defines(self):
        allowed = (ast.Import, ast.ImportFrom, ast.Assign, ast.AnnAssign,
                   ast.FunctionDef, ast.ClassDef, ast.Expr)
        for node in self.tree().body:
            self.assertIsInstance(node, allowed)
            if isinstance(node, ast.Expr):
                self.assertIsInstance(node.value, ast.Constant)  # the docstring


def model_entries(*ids):
    return [{"id": model_id, "pricing": {"prompt": "0.000001", "completion": "0.000002"}}
            for model_id in ids]


class TestModelIdCheck(unittest.TestCase):
    def loaded(self, **values):
        base = {"council_models": "lab-a/one,lab-b/two,lab-c/three",
                "chairman_model": "lab-b/two", "checker_model": "lab-b/two",
                "min_answers": "2"}
        base.update(values)
        return load(**base)

    def run_check(self, loaded, fake):
        listing = openrouter.list_models(timeout=loaded.request_timeout_seconds, transport=fake)
        return config.check_model_ids(loaded, listing)

    def test_configured_ids_are_deduplicated_in_order(self):
        loaded = self.loaded(checker_model="lab-d/four")
        self.assertEqual(config.configured_model_ids(loaded),
                         ("lab-a/one", "lab-b/two", "lab-c/three", "lab-d/four"))
        self.assertEqual(config.configured_model_ids(self.loaded()),
                         ("lab-a/one", "lab-b/two", "lab-c/three"))

    def test_all_listed(self):
        entries = model_entries("lab-a/one", "lab-b/two", "lab-c/three", "lab-z/other")
        fake = fake_or.FakeOpenRouter().serve_model_list(entries)
        check = self.run_check(self.loaded(), fake)
        self.assertIs(check.checked, True)
        self.assertIs(check.ok, True)
        self.assertEqual(check.missing, ())
        self.assertEqual(check.models, entries)
        self.assertEqual(fake.calls_by_kind(), {"chat": 0, "models": 1})

    def test_missing_id_is_named_and_no_chat_call_is_made(self):
        entries = model_entries("lab-a/one", "lab-b/two")
        fake = fake_or.FakeOpenRouter().serve_model_list(entries)
        check = self.run_check(self.loaded(), fake)
        self.assertIs(check.checked, True)
        self.assertIs(check.ok, False)
        self.assertEqual(check.missing, ("lab-c/three",))
        self.assertIn("lab-c/three", check.message)
        self.assertIn("council_models", check.message)
        self.assertNotIn("lab-a/one", check.message)
        self.assertEqual(check.models, entries)
        self.assertEqual(fake.count("chat"), 0)

    def test_missing_checker_and_chairman_are_named_with_their_settings(self):
        fake = fake_or.FakeOpenRouter().serve_model_list(
            model_entries("lab-a/one", "lab-c/three"))
        check = self.run_check(self.loaded(checker_model="lab-d/four"), fake)
        self.assertEqual(check.missing, ("lab-b/two", "lab-d/four"))
        self.assertIn("chairman_model", check.message)
        self.assertIn("checker_model", check.message)

    def test_match_is_exact(self):
        fake = fake_or.FakeOpenRouter().serve_model_list(
            model_entries("lab-a/one:batch", "LAB-B/TWO", "lab-c/three", "lab-b/two "))
        check = self.run_check(self.loaded(), fake)
        self.assertEqual(check.missing, ("lab-a/one", "lab-b/two"))

    def test_unfetchable_list_is_not_checked(self):
        replies = [
            fake_or.error_reply(503, "Service unavailable"),
            fake_or.timeout(),
            fake_or.url_error("connection refused"),
            fake_or.raw_reply(200, b"not json"),
        ]
        for reply in replies:
            with self.subTest(reply=repr(reply)[:40]):
                fake = fake_or.FakeOpenRouter().script_model_list(reply)
                check = self.run_check(self.loaded(), fake)
                self.assertIs(check.checked, False)
                self.assertIs(check.ok, False)
                self.assertIsNone(check.models)
                self.assertEqual(check.missing, ())
                self.assertIsNotNone(check.failure)
                self.assertIn("not checked", check.message)
                self.assertIn("model list", check.message)
                self.assertEqual(fake.count("chat"), 0)

    def test_defaults_against_a_synthetic_list(self):
        loaded = load()
        listed = model_entries(*EXPECTED_DEFAULTS["council_models"])
        fake = fake_or.FakeOpenRouter().serve_model_list(listed[1:])
        check = self.run_check(loaded, fake)
        # The list leaves out the first member; the chairman, Opus, and the
        # checker, the Gemini Pro alias, are not members, so a list built from
        # the members lacks them as well.
        self.assertEqual(check.missing, ("~openai/gpt-sol-latest", "~anthropic/claude-opus-latest",
                                         "~google/gemini-pro-latest"))


def tearDownModule():
    netguard.check_no_attempts()


if __name__ == "__main__":
    unittest.main()
