"""Tests for web search by the council members in their first answers: the
settings and the presets, the request's tool field, the reply's sources and
search count, the one retry without the tool, the stage 1 prompt, the cost
estimate, the call records, the saved run, council_details and the run's
result line.

Standard library only. Runs on Python 3.9 and later. No network: the only
transport is the fake in tests/fake_openrouter.py. Expected values are
written by hand in this file, with their arithmetic, and never read from the
code under test.
"""

import decimal
import json
import os
import sys
import unittest

TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(TESTS_DIR)
for _path in (REPO_ROOT, TESTS_DIR):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import netguard  # noqa: E402
import fake_openrouter as fo  # noqa: E402
import test_mcp_server as mt  # noqa: E402
import test_orchestrator as ot  # noqa: E402
from backend import config, costs, council, openrouter, orchestrator, storage  # noqa: E402

SERVER = mt.load_server_module()

HOME = "/home/example"
PREFIX = "CLAUDE_PLUGIN_OPTION_"
FIX_HINT_TEXT = "Change it in the plugin's settings for llm-council."
KEY = "sk-or-v1-synthetic0search0key0" + "0123456789abcdef" * 3
MODEL = "lab-s/searcher"
MESSAGES = [{"role": "user", "content": "Which synthetic release is newest?"}]

# The tool entry, written by hand.
TOOL_TYPE = "openrouter:web_search"
# The paragraph the members get with search on, word for word.
SEARCH_PARAGRAPH = (
    "You can search the web. Search for a fact that may have changed since your training or "
    "that the context does not give, and give the web address of each fact you take from a "
    "search. Do not describe your searches in the answer.")
# The fixed lengths a kept address and a kept title are cut to.
ADDRESS_CHARS = 1000
TITLE_CHARS = 300
# The new keys of a council call record.
SEARCH_RECORD_KEYS = {"web_search", "web_searches", "web_sources", "web_search_dropped",
                      "web_search_dropped_reason"}
RESULT_LINE = "The council made {count} web searches."
RESULT_LINE_ONE = "The council made 1 web search."
DROPPED_LINE_ONE = ("OpenRouter refused the search tool for 1 member's call, which ran "
                    "without search.")
DROPPED_LINE_MANY = ("OpenRouter refused the search tool for {count} members' calls, which ran "
                     "without search.")
RESULT_LINE_UNKNOWN = ("The council could search the web; how many searches it made is not "
                       "known.")
SEARCH_MODELS = ("lab-w/one", "lab-w/two", "lab-w/three", "lab-w/four")
SEARCH_CHAIRMAN = "lab-w/two"


def env(**values):
    mapping = {"HOME": HOME}
    for key, value in values.items():
        mapping[PREFIX + key.upper()] = value
    return mapping


def load(**values):
    return config.load_config(env(**values))


def search(engine="exa", max_uses=3, max_results=5, max_characters=2000, max_sources=15):
    return openrouter.WebSearch(engine=engine, max_uses=max_uses, max_results=max_results,
                                max_characters=max_characters, max_sources=max_sources)


def call(fake, web_search=None, **extra):
    return openrouter.chat_completion(MODEL, MESSAGES, api_key=KEY, timeout=30,
                                      max_output_tokens=500, transport=fake,
                                      web_search=web_search, **extra)


def refusal(status, message="Synthetic refusal of the tool.", metadata=None):
    return fo.error_reply(status, message, metadata=metadata)


def two_sources(searches=2):
    return fo.searched_reply("Release 9.1 is newest; see https://r.example/9.1.", [
        fo.url_citation("https://r.example/9.1", "Release 9.1", content="RESULT-TEXT-ONE"),
        fo.url_citation("http://r.example/old", "Old releases", content="RESULT-TEXT-TWO",
                        uncited=True),
    ], searches, usage={"prompt_tokens": 3000, "completion_tokens": 40, "cost": 0.02})


# -- Settings and presets ------------------------------------------------------------

class TestSettings(unittest.TestCase):
    def test_the_new_defaults(self):
        loaded = load()
        self.assertEqual(loaded.web_search_engine, "exa")
        self.assertEqual(loaded.web_search_max_uses, 3)
        self.assertEqual(loaded.web_search_max_results, 5)
        self.assertEqual(loaded.web_search_max_characters, 2000)
        self.assertEqual(loaded.web_search_price_usd, 0.007)
        self.assertEqual(loaded.web_search_step_overhead_tokens, 1300)
        self.assertEqual(loaded.web_search_max_sources, 15)
        self.assertIs(type(loaded.web_search_price_usd), float)

    def test_each_preset_and_the_setting(self):
        # On in balanced and max, off in budget and karpathy; the setting wins.
        for name, expected in (("balanced", True), ("max", True), ("budget", False),
                               ("karpathy", False)):
            with self.subTest(preset=name):
                self.assertIs(load(preset=name).web_search, expected)
                self.assertIs(load(preset=name, web_search="on").web_search, True)
                self.assertIs(load(preset=name, web_search=" off\n").web_search, False)
                for unset in ("", "   ", "${user_config.web_search}"):
                    self.assertIs(load(preset=name, web_search=unset).web_search, expected)
        self.assertIs(load().web_search, True)  # the default preset is balanced

    def test_the_preset_table_field(self):
        by_name = {preset.name: preset.web_search for preset in config.PRESETS}
        self.assertEqual(by_name, {"budget": False, "balanced": True, "max": True,
                                   "karpathy": False})

    def test_from_preset_names_web_search_only_when_unset(self):
        self.assertIn("web_search", load().from_preset)
        self.assertNotIn("web_search", load(web_search="off").from_preset)

    def test_an_unknown_value_is_refused_like_an_unknown_preset(self):
        for value in ("yes", "ON", "true", "1", "maybe-later-7", "on off"):
            with self.subTest(value=value):
                with self.assertRaises(config.ConfigError) as caught:
                    load(web_search=value)
                error = caught.exception
                self.assertEqual([key for key, _ in error.problems], ["web_search"])
                text = str(error)
                self.assertTrue(text.startswith("The setting web_search "), text)
                self.assertIn("on or off", text)
                self.assertTrue(text.endswith(FIX_HINT_TEXT), text)
        self.assertNotIn("maybe-later-7", str(self.problem(web_search="maybe-later-7")))

    def problem(self, **values):
        try:
            load(**values)
        except config.ConfigError as exc:
            return exc
        raise AssertionError("no settings error for %r" % (values,))

    def test_engines(self):
        for name in ("exa", "parallel", "perplexity"):
            self.assertEqual(load(web_search_engine=name).web_search_engine, name)
        for name in ("auto", "native", "firecrawl", "Exa", "exa ai", "maybe-later-7"):
            with self.subTest(engine=name):
                error = self.problem(web_search_engine=name)
                self.assertEqual([key for key, _ in error.problems], ["web_search_engine"])
                for word in ("exa", "parallel", "perplexity"):
                    self.assertIn(word, str(error))
                self.assertTrue(str(error).endswith(FIX_HINT_TEXT))
        self.assertNotIn("maybe-later-7", str(self.problem(web_search_engine="maybe-later-7")))

    def test_bounds(self):
        accepted = (("web_search_max_uses", "1", 1), ("web_search_max_uses", "10", 10),
                    ("web_search_max_results", "1", 1), ("web_search_max_results", "10", 10),
                    ("web_search_max_characters", "1", 1),
                    ("web_search_max_characters", "100000", 100000),
                    ("web_search_price_usd", "0", 0.0), ("web_search_price_usd", "0.005", 0.005),
                    ("web_search_step_overhead_tokens", "0", 0),
                    ("web_search_max_sources", "1", 1), ("web_search_max_sources", "100", 100))
        for key, text, value in accepted:
            with self.subTest(key=key, text=text):
                self.assertEqual(getattr(load(**{key: text}), key), value)
        refused = (("web_search_max_uses", "0"), ("web_search_max_uses", "11"),
                   ("web_search_max_uses", "2.5"), ("web_search_max_results", "0"),
                   ("web_search_max_results", "11"), ("web_search_max_characters", "0"),
                   ("web_search_max_characters", "100001"), ("web_search_price_usd", "-0.001"),
                   ("web_search_price_usd", "nan"), ("web_search_step_overhead_tokens", "-1"),
                   ("web_search_max_sources", "0"), ("web_search_max_sources", "101"))
        for key, text in refused:
            with self.subTest(key=key, text=text):
                self.assertEqual([k for k, _ in self.problem(**{key: text}).problems], [key])

    def test_the_resolved_settings_are_saved(self):
        h = SearchHarness(self, web_search="on", web_search_max_uses="4")
        run_id, outcome = h.full()
        settings = h.saved(run_id)["settings"]
        self.assertIs(settings["web_search"], True)
        self.assertEqual(settings["web_search_engine"], "exa")
        self.assertEqual(settings["web_search_max_uses"], 4)
        self.assertEqual(settings["web_search_max_results"], 5)
        self.assertEqual(settings["web_search_max_characters"], 2000)
        self.assertEqual(settings["web_search_price_usd"], 0.007)
        self.assertEqual(settings["web_search_step_overhead_tokens"], 1300)
        self.assertEqual(settings["web_search_max_sources"], 15)


# -- The request ---------------------------------------------------------------------

class TestRequest(unittest.TestCase):
    def test_the_tool_entry(self):
        fake = fo.FakeOpenRouter().script_chat(MODEL, fo.chat_reply("Yes."))
        call(fake, search())
        body = fake.requests_of("chat")[0].json
        self.assertEqual(body["tools"], [{"type": TOOL_TYPE, "parameters": {
            "engine": "exa", "max_uses": 3, "max_results": 5, "max_characters": 2000}}])
        self.assertEqual(set(body), {"model", "messages", "max_tokens", "tools"})

    def test_each_parameter_comes_from_its_own_value(self):
        fake = fo.FakeOpenRouter().script_chat(MODEL, fo.chat_reply("Yes."))
        call(fake, search(engine="parallel", max_uses=4, max_results=7, max_characters=1234,
                          max_sources=9))
        self.assertEqual(fake.requests_of("chat")[0].json["tools"][0]["parameters"], {
            "engine": "parallel", "max_uses": 4, "max_results": 7, "max_characters": 1234})

    def test_with_reasoning_the_tool_comes_after_it(self):
        fake = fo.FakeOpenRouter().script_chat(MODEL, fo.chat_reply("Yes."))
        call(fake, search(), reasoning_effort="medium")
        self.assertEqual(list(fake.requests_of("chat")[0].json),
                         ["model", "messages", "max_tokens", "reasoning", "tools"])

    def test_without_search_the_body_is_the_old_one_byte_for_byte(self):
        fake = fo.FakeOpenRouter().script_chat(MODEL, fo.chat_reply("Yes."))
        call(fake)
        expected = json.dumps({"model": MODEL, "messages": MESSAGES,
                               "max_tokens": 500}).encode("utf-8")
        self.assertEqual(fake.requests_of("chat")[0].body, expected)

    def test_extra_body_may_not_set_tools(self):
        fake = fo.FakeOpenRouter()
        for web_search in (None, search()):
            with self.subTest(web_search=web_search):
                with self.assertRaises(ValueError):
                    call(fake, web_search, extra_body={"tools": [{"type": TOOL_TYPE}]})
        self.assertEqual(openrouter.EXTRA_BODY_ALLOWED_FIELDS, frozenset({"response_format"}))
        self.assertEqual(fake.count(), 0)

    def test_bad_search_values_raise_before_any_request(self):
        fake = fo.FakeOpenRouter()
        bad = (search(engine=""), search(engine="ex a"), search(engine=3),
               search(max_uses=0), search(max_uses=True), search(max_results=0),
               search(max_results=2.0), search(max_characters=0), search(max_sources=0),
               "exa", {"engine": "exa"})
        for value in bad:
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    call(fake, value)
                with self.assertRaises(ValueError):
                    openrouter.chat_completions_batch(
                        [(MODEL, MESSAGES)], api_key=KEY, timeout=30, max_output_tokens=500,
                        transport=fake, web_search=value)
        self.assertEqual(fake.count(), 0)

    def test_the_batch_sends_the_tool_on_every_call(self):
        fake = fo.FakeOpenRouter().script_chat("lab-a/x", fo.chat_reply("A")).script_chat(
            "lab-b/y", fo.chat_reply("B"))
        results = openrouter.chat_completions_batch(
            [("lab-a/x", MESSAGES), ("lab-b/y", MESSAGES)], api_key=KEY, timeout=30,
            max_output_tokens=500, transport=fake, web_search=search())
        self.assertEqual([r.ok for r in results], [True, True])
        for request in fake.requests_of("chat"):
            self.assertEqual(request.json["tools"][0]["type"], TOOL_TYPE)


# -- The reply -----------------------------------------------------------------------

class TestReply(unittest.TestCase):
    def reply(self, reply, web_search=None, **kw):
        fake = fo.FakeOpenRouter().script_chat(MODEL, reply)
        return call(fake, web_search or search(**kw))

    def test_the_real_shape(self):
        result = self.reply(two_sources())
        self.assertTrue(result.ok, result.failure)
        self.assertIs(result.web_search, True)
        self.assertEqual(result.web_searches, 2)
        self.assertEqual(list(result.web_sources), [
            {"url": "https://r.example/9.1", "title": "Release 9.1", "cited": True},
            {"url": "http://r.example/old", "title": "Old releases", "cited": False}])
        self.assertIs(result.web_search_dropped, False)
        self.assertIsNone(result.web_search_dropped_reason)
        # The result text of a search is never kept.
        kept = json.dumps(result.as_dict())
        self.assertNotIn("RESULT-TEXT", kept)

    def test_a_reply_without_search_fields(self):
        result = self.reply(fo.chat_reply("Yes.", usage={"cost": 0.001}))
        self.assertTrue(result.ok)
        self.assertIs(result.web_search, True)
        self.assertIsNone(result.web_searches)
        self.assertEqual(list(result.web_sources), [])

    def test_a_call_without_the_tool_reads_nothing(self):
        fake = fo.FakeOpenRouter().script_chat(MODEL, two_sources())
        result = call(fake)
        self.assertIs(result.web_search, False)
        self.assertIsNone(result.web_searches)
        self.assertEqual(list(result.web_sources), [])

    def test_only_web_addresses_are_kept(self):
        annotations = [
            fo.url_citation("ftp://r.example/a"),
            fo.url_citation("javascript:alert(1)"),
            fo.url_citation(" https://r.example/leading-space"),
            fo.url_citation("https:/r.example/one-slash"),
            fo.url_citation(""),
            fo.url_citation(None),
            fo.url_citation(7),
            fo.url_citation(["https://r.example/in-a-list"]),
            {"type": "file_citation", "url_citation": {"url": "https://r.example/other-type"}},
            {"type": "url_citation", "url_citation": "https://r.example/not-an-object"},
            {"type": "url_citation"},
            {"url_citation": {"url": "https://r.example/no-type"}},
            "https://r.example/bare-text",
            None,
            fo.url_citation("https://r.example/kept"),
        ]
        result = self.reply(fo.searched_reply("Yes.", annotations, 1))
        self.assertTrue(result.ok)
        self.assertEqual([s["url"] for s in result.web_sources], ["https://r.example/kept"])

    def test_malformed_annotations_never_fail_the_call(self):
        for annotations in ({"type": "url_citation"}, "text", 5, None, True, [[[[]]]],
                            [{"type": "url_citation", "url_citation": {"url": {"a": 1}}}]):
            with self.subTest(annotations=repr(annotations)[:30]):
                result = self.reply(fo.searched_reply("Yes.", annotations, 1))
                self.assertTrue(result.ok, result.failure)
                self.assertEqual(list(result.web_sources), [])
                self.assertEqual(result.web_searches, 1)

    def test_title_and_cited_flag(self):
        annotations = [
            fo.url_citation("https://r.example/1", title=None, uncited=False),
            fo.url_citation("https://r.example/2", title=12, uncited=True),
            fo.url_citation("https://r.example/3", title="T3", uncited="no"),
            fo.url_citation("https://r.example/4", title="T4", uncited=None),
            fo.url_citation("https://r.example/5", title="T5", uncited=0),
        ]
        del annotations[4]["url_citation"]["uncited"]
        result = self.reply(fo.searched_reply("Yes.", annotations, 1))
        self.assertEqual(list(result.web_sources), [
            {"url": "https://r.example/1", "title": None, "cited": True},
            {"url": "https://r.example/2", "title": None, "cited": False},
            {"url": "https://r.example/3", "title": "T3", "cited": None},
            {"url": "https://r.example/4", "title": "T4", "cited": None},
            {"url": "https://r.example/5", "title": "T5", "cited": None}])

    def test_long_addresses_and_titles_are_cut(self):
        url = "https://r.example/" + "a" * 5000
        title = "T" * 5000
        result = self.reply(fo.searched_reply("Yes.", [fo.url_citation(url, title)], 1))
        source = result.web_sources[0]
        self.assertEqual(source["url"], url[:ADDRESS_CHARS])
        self.assertEqual(len(source["url"]), 1000)
        self.assertEqual(source["title"], "T" * 300)

    def test_at_most_the_setting_many_sources(self):
        annotations = [fo.url_citation("https://r.example/%d" % n) for n in range(1, 21)]
        result = self.reply(fo.searched_reply("Yes.", annotations, 3))
        # The default of 15: the first fifteen, in order.
        self.assertEqual([s["url"] for s in result.web_sources],
                         ["https://r.example/%d" % n for n in range(1, 16)])
        result = self.reply(fo.searched_reply("Yes.", annotations, 3), max_sources=4)
        self.assertEqual([s["url"] for s in result.web_sources],
                         ["https://r.example/%d" % n for n in range(1, 5)])
        # Bad entries do not count toward the limit.
        mixed = [fo.url_citation("ftp://x")] * 30 + annotations[:2]
        result = self.reply(fo.searched_reply("Yes.", mixed, 3), max_sources=2)
        self.assertEqual([s["url"] for s in result.web_sources],
                         ["https://r.example/1", "https://r.example/2"])

    def test_the_search_count(self):
        cases = ((0, 0), (2, 2), (10, 10), (-1, None), (True, None), (False, None), (2.0, None),
                 ("2", None), (None, None), ([2], None))
        for value, expected in cases:
            with self.subTest(value=value):
                result = self.reply(fo.searched_reply("Yes.", [], value))
                self.assertEqual(result.web_searches, expected)
                self.assertIs(type(result.web_searches), type(expected))
        for details in ("text", 3, None, ["web_search_requests"]):
            with self.subTest(details=details):
                body = fo.searched_body("Yes.", [], 2)
                body["usage"]["server_tool_use_details"] = details
                self.assertIsNone(self.reply(fo.json_reply(body)).web_searches)

    def test_the_key_in_a_source_is_scrubbed(self):
        result = self.reply(fo.searched_reply("Yes.", [
            fo.url_citation("https://r.example/" + KEY, "Title " + KEY)], 1))
        self.assertNotIn(KEY, json.dumps(result.as_dict()))
        self.assertIn(openrouter.REDACTION, result.web_sources[0]["url"])

    def test_a_key_or_identifier_across_a_cut_leaves_no_part_behind(self):
        # An address is cut at 1,000 characters and a title at 300. A key or a
        # key identifier that starts before the cut and ends after it is
        # redacted whole first, so no leading part of it is kept.
        identifier = "/keys/" + "ab12" * 16
        for name, limit, prefix in (("url", 1000, "https://r.example/"), ("title", 300, "")):
            for secret, part in ((KEY, KEY[:12]), (identifier, "ab12ab12")):
                for kept_chars in (1, 12, len(secret) // 2, len(secret) - 1):
                    with self.subTest(field=name, secret=secret[:6], kept=kept_chars):
                        pad = "x" * (limit - kept_chars - len(prefix))
                        text = prefix + pad + secret + "tail"
                        url = text if name == "url" else "https://r.example/page"
                        title = text if name == "title" else "Title"
                        result = self.reply(fo.searched_reply("Yes.", [
                            fo.url_citation(url, title)], 1))
                        kept = result.web_sources[0][name]
                        self.assertLessEqual(len(kept), limit)
                        self.assertTrue(kept.startswith(prefix + pad))
                        self.assertNotIn(part, kept)
                        self.assertNotIn(part, json.dumps(result.as_dict()))


# -- The retry -----------------------------------------------------------------------

class TestRetry(unittest.TestCase):
    def test_a_refusal_of_the_tool_is_sent_once_more_without_it(self):
        for status in (400, 404, 422):
            with self.subTest(status=status):
                fake = fo.FakeOpenRouter().script_chat(
                    MODEL, refusal(status), fo.chat_reply("Yes.", usage={"cost": 0.003}))
                result = call(fake, search(), reasoning_effort="medium")
                first, second = fake.requests_of("chat")
                self.assertIn("tools", first.json)
                self.assertNotIn("tools", second.json)
                without = dict(first.json)
                del without["tools"]
                self.assertEqual(second.json, without)
                self.assertEqual(second.body, json.dumps(without).encode("utf-8"))
                self.assertTrue(result.ok, result.failure)
                self.assertEqual(result.content, "Yes.")
                self.assertEqual(result.cost, 0.003)
                self.assertIs(result.web_search, True)
                self.assertIs(result.web_search_dropped, True)
                self.assertEqual(result.web_search_dropped_reason,
                                 "OpenRouter returned HTTP %d (error code %d): Synthetic "
                                 "refusal of the tool." % (status, status))
                # The refused request ran no search and the second had no tool.
                self.assertEqual(result.web_searches, 0)
                self.assertEqual(list(result.web_sources), [])

    def test_a_refusal_without_an_error_object_is_retried_too(self):
        fake = fo.FakeOpenRouter().script_chat(MODEL, fo.raw_reply(400, b"<html>no</html>"),
                                               fo.chat_reply("Yes."))
        result = call(fake, search())
        self.assertEqual(fake.count("chat"), 2)
        self.assertTrue(result.ok)
        self.assertEqual(result.web_search_dropped_reason,
                         "OpenRouter returned HTTP 400 with a body that is not an OpenRouter "
                         "error object.")

    def test_other_failures_are_not_retried(self):
        others = (
            refusal(402, "No credit.", {"limit_source": "openrouter_credits"}),
            refusal(402, "Key limit.", {"limit_source": "openrouter_key_limit"}),
            refusal(403, "Key limit.", {"limit_source": "openrouter_key_limit"}),
            refusal(402, "In flight.", {"limit_source": "openrouter_in_flight_budget"}),
            refusal(401, "Bad key."), refusal(402, "Payment."), refusal(403, "Forbidden."),
            refusal(408, "Slow."), refusal(429, "Too many."), refusal(500, "Down."),
            refusal(502, "Bad gateway."), refusal(503, "Busy."),
            fo.timeout(), fo.url_error("connection refused"),
            fo.json_reply({"error": {"code": 400, "message": "In the body."}}),
            fo.chat_reply("", usage={"cost": 0.001}),
        )
        for reply in others:
            with self.subTest(reply=repr(reply)[:60]):
                fake = fo.FakeOpenRouter().script_chat(MODEL, reply, fo.chat_reply("Again."))
                result = call(fake, search())
                self.assertEqual(fake.count("chat"), 1)
                self.assertFalse(result.ok)
                self.assertIs(result.web_search_dropped, False)

    def test_the_refusals_the_run_stops_on_are_not_retried(self):
        for source in ("openrouter_credits", "openrouter_key_limit",
                       "openrouter_guardrail_budget", "openrouter_workspace_budget",
                       "openrouter_in_flight_budget"):
            with self.subTest(source=source):
                fake = fo.FakeOpenRouter().script_chat(
                    MODEL, refusal(402, "Limit.", {"limit_source": source}),
                    fo.chat_reply("Again."))
                call(fake, search())
                self.assertEqual(fake.count("chat"), 1)

    def test_a_refusal_that_reports_a_cost_is_not_retried(self):
        body = {"error": {"code": 400, "message": "Refused after work."},
                "usage": {"cost": 0.004}}
        fake = fo.FakeOpenRouter().script_chat(MODEL, fo.json_reply(body, 400),
                                               fo.chat_reply("Again."))
        result = call(fake, search())
        self.assertEqual(fake.count("chat"), 1)
        self.assertFalse(result.ok)
        self.assertEqual(result.cost, 0.004)

    def test_the_retry_is_made_once(self):
        fake = fo.FakeOpenRouter().script_chat(MODEL, refusal(400), refusal(400, "Again no."),
                                               fo.chat_reply("Third."))
        result = call(fake, search())
        self.assertEqual(fake.count("chat"), 2)
        self.assertFalse(result.ok)
        self.assertEqual(result.failure.http_status, 400)
        self.assertEqual(result.failure.message,
                         "OpenRouter returned HTTP 400 (error code 400): Again no.")
        self.assertIs(result.web_search_dropped, True)

    def test_a_call_without_the_tool_is_never_retried(self):
        fake = fo.FakeOpenRouter().script_chat(MODEL, refusal(400), fo.chat_reply("Again."))
        result = call(fake)
        self.assertEqual(fake.count("chat"), 1)
        self.assertFalse(result.ok)
        self.assertIs(result.web_search_dropped, False)

    def test_the_reason_is_scrubbed(self):
        fake = fo.FakeOpenRouter().script_chat(
            MODEL, refusal(400, "Tool refused for key %s at /keys/%s." % (KEY, "ab" * 32)),
            fo.chat_reply("Yes."))
        result = call(fake, search())
        self.assertNotIn(KEY, result.web_search_dropped_reason)
        self.assertNotIn("ab" * 32, result.web_search_dropped_reason)
        self.assertIn("[redacted]", result.web_search_dropped_reason)

    def test_the_batch_hands_back_one_result_per_call(self):
        fake = fo.FakeOpenRouter().script_chat("lab-a/x", refusal(400), fo.chat_reply("A")) \
            .script_chat("lab-b/y", two_sources())
        seen = []
        results = openrouter.chat_completions_batch(
            [("lab-a/x", MESSAGES), ("lab-b/y", MESSAGES)], api_key=KEY, timeout=30,
            max_output_tokens=500, transport=fake, web_search=search(),
            on_result=lambda index, result: seen.append(index))
        self.assertEqual(sorted(seen), [0, 1])
        self.assertEqual([r.web_search_dropped for r in results], [True, False])
        self.assertEqual(fake.count("chat"), 3)


# -- The council ---------------------------------------------------------------------

RENDERING = "QUESTION\nWhich synthetic release is newest?"


def expected_stage1(with_search):
    """The stage 1 prompt for RENDERING, written out by hand."""
    paragraph = SEARCH_PARAGRAPH + "\n\n" if with_search else ""
    return ("You are one member of a council of AI models. Each member answers the same "
            "question independently; you will not see the other answers before you answer.\n\n"
            "The question and its context follow.\n\n" + RENDERING + "\n\n" + paragraph +
            "Answer the question. End your answer with these three lines, each filled in:\n"
            "Bottom line: <your answer in one sentence>\n"
            "Strongest reason this could be wrong: <one sentence>\n"
            "What would change it: <the fact or finding that would change your answer>")


def answer_text(model):
    return "Answer from %s.\nBottom line: yes." % model


def run_council(fake, web_search, gaps=None):
    import test_council as tc
    return council.run_council(
        RENDERING, council_models=list(tc.LINEUP), chairman_model=tc.CHAIRMAN, min_answers=3,
        api_key=KEY, timeout=30, max_output_tokens=777, transport=fake,
        rng=tc.StubRng(tc.CLEAN_PERMS), clock=tc.StubClock(), reasoning_effort=None,
        web_search=web_search, unresolved_gaps=gaps)


def council_fake(stage1):
    import test_council as tc
    stage2 = {m: tc.ok(tc.ranking(*tc.CLEAN_RANKINGS[m]), 0.1) for m in tc.LINEUP}
    return tc.script(fo.FakeOpenRouter(), stage1, stage2, tc.CHAIRMAN,
                     tc.ok(tc.chairman_text(), 0.5))


class TestCouncil(unittest.TestCase):
    def setUp(self):
        import test_council as tc
        self.tc = tc

    def searched_stage1(self):
        return {m: fo.searched_reply(answer_text(m), [
            fo.url_citation("https://r.example/%d" % n, "Page %d" % n) for n in (1, 2)], 2,
            usage={"cost": 0.01}) for m in self.tc.LINEUP}

    def test_only_stage_one_carries_the_tool(self):
        fake = council_fake(self.searched_stage1())
        record = run_council(fake, search())
        self.assertEqual(record["status"], council.STATUS_COMPLETE, record["stop_reason"])
        requests = fake.requests_of("chat")
        self.assertEqual(len(requests), 9)
        for request in requests[:4]:
            self.assertEqual(request.json["tools"], [{"type": TOOL_TYPE, "parameters": {
                "engine": "exa", "max_uses": 3, "max_results": 5, "max_characters": 2000}}])
            self.assertEqual(request.json["messages"][0]["content"], expected_stage1(True))
        for request in requests[4:]:
            self.assertNotIn("tools", request.json)
            self.assertNotIn(SEARCH_PARAGRAPH, request.json["messages"][0]["content"])

    def test_with_search_off_nothing_changes(self):
        fake = council_fake({m: self.tc.ok(answer_text(m)) for m in self.tc.LINEUP})
        record = run_council(fake, None)
        self.assertEqual(record["status"], council.STATUS_COMPLETE)
        requests = fake.requests_of("chat")
        for request in requests:
            self.assertEqual(set(request.json), {"model", "messages", "max_tokens"})
        for request in requests[:4]:
            self.assertEqual(request.json["messages"][0]["content"], expected_stage1(False))
        for record_ in record["calls"]:
            self.assertIs(record_["web_search"], False)
            self.assertIsNone(record_["web_searches"])
            self.assertEqual(record_["web_sources"], [])
            self.assertIs(record_["web_search_dropped"], False)
            self.assertIsNone(record_["web_search_dropped_reason"])

    def test_the_paragraph_comes_after_the_conditional_block(self):
        gaps = [{"needed": "the deadline", "why": None}]
        prompt = council.build_stage1_prompt(RENDERING, gaps, web_search=True)
        conditional = council.CONDITIONAL_INSTRUCTION + "\n\n"
        self.assertIn(conditional + SEARCH_PARAGRAPH + "\n\nAnswer the question.", prompt)
        self.assertEqual(council.build_stage1_prompt(RENDERING), expected_stage1(False))
        self.assertEqual(council.build_stage1_prompt(RENDERING, web_search=True),
                         expected_stage1(True))

    def test_the_records(self):
        record = run_council(council_fake(self.searched_stage1()), search())
        for call_record in record["calls"]:
            self.assertEqual(set(call_record), set(council.CALL_RECORD_KEYS))
            self.assertLessEqual(SEARCH_RECORD_KEYS, set(call_record))
        stage1 = [c for c in record["calls"] if c["stage"] == council.STAGE_ANSWERS]
        others = [c for c in record["calls"] if c["stage"] != council.STAGE_ANSWERS]
        self.assertEqual(len(stage1), 4)
        for call_record in stage1:
            self.assertIs(call_record["web_search"], True)
            self.assertEqual(call_record["web_searches"], 2)
            self.assertEqual(call_record["web_sources"], [
                {"url": "https://r.example/1", "title": "Page 1", "cited": True},
                {"url": "https://r.example/2", "title": "Page 2", "cited": True}])
            self.assertIs(call_record["web_search_dropped"], False)
        for call_record in others:
            self.assertIs(call_record["web_search"], False)
            self.assertIsNone(call_record["web_searches"])
            self.assertEqual(call_record["web_sources"], [])

    def test_a_dropped_search_is_in_the_record_and_the_answer_counts(self):
        stage1 = self.searched_stage1()
        tc = self.tc
        # The second member refuses the tool, then answers without it.
        fake = fo.FakeOpenRouter()
        fake.script_chat(tc.M2, refusal(422, "Tools are not supported."),
                         tc.ok(answer_text(tc.M2)))
        for model in (tc.M1, tc.M3, tc.M4):
            fake.script_chat(model, stage1[model])
        for model in tc.LINEUP:
            fake.script_chat(model, tc.ok(tc.ranking(*tc.CLEAN_RANKINGS[model]), 0.1))
        fake.script_chat(tc.CHAIRMAN, tc.ok(tc.chairman_text(), 0.5))
        record = run_council(fake, search())
        self.assertEqual(record["status"], council.STATUS_COMPLETE, record["stop_reason"])
        self.assertEqual(len(record["answers"]), 4)
        self.assertEqual(fake.count("chat"), 10)
        dropped = [c for c in record["calls"] if c["model"] == tc.M2 and c["stage"] == 1][0]
        self.assertIs(dropped["web_search_dropped"], True)
        self.assertEqual(dropped["web_search_dropped_reason"],
                         "OpenRouter returned HTTP 422 (error code 422): Tools are not "
                         "supported.")
        self.assertEqual(dropped["web_searches"], 0)
        self.assertIsNone(dropped["failure"])


# -- The estimate --------------------------------------------------------------------

def allowance(max_uses=3, max_results=5, max_characters=2000, step_overhead_tokens=1300,
              price_usd=0.007):
    return costs.SearchAllowance(max_uses=max_uses, max_results=max_results,
                                 max_characters=max_characters,
                                 step_overhead_tokens=step_overhead_tokens, price_usd=price_usd)


ONE_MODEL = "lab-e/only"


def one_model_estimate(web_search=None, **kw):
    """One council model that is also chairman and checker, at 1e-6 a token
    in and out, one checker pass, a 2,000-byte package, no prompt overhead."""
    values = dict(package_bytes=2000, council_models=(ONE_MODEL,), chairman_model=ONE_MODEL,
                  checker_model=ONE_MODEL, checker_max_passes=1,
                  models=[{"id": ONE_MODEL, "pricing": {"prompt": "0.000001",
                                                        "completion": "0.000001"}}],
                  max_output_tokens=8000, answer_tokens=1500, reasoning_multiplier=3,
                  bytes_per_token=4)
    values.update(kw)
    if web_search is not None:
        values["web_search"] = web_search
    return costs.estimate_run(**values)


class TestEstimate(unittest.TestCase):
    def test_one_answer_call_by_hand(self):
        # P = 2000 / 4 = 500 tokens. With U = 3, R = 5, C = 2000, B = 4, T = 1300:
        # (U + 1) x (P + T) = 4 x 1800 = 7200; ceil(R x C / B) = ceil(10000 / 4) =
        # 2500, times U(U + 1)/2 = 6, = 15000; 22200 prompt tokens in all.
        # Input 22200 x 1e-6 = 0.0222; output 4500 x 1e-6 = 0.0045; fee 3 x
        # 0.007 = 0.021; the call 0.0477. At the cap of 8000: 0.0222 + 0.008 +
        # 0.021 = 0.0512.
        estimate = one_model_estimate(allowance())
        answer = [c for c in estimate.calls if c.kind == costs.CALL_ANSWER][0]
        self.assertEqual(answer.prompt_tokens, 22200)
        self.assertEqual(answer.searches, 3)
        self.assertEqual(answer.search_fee, decimal.Decimal("0.021"))
        self.assertEqual(answer.cost, decimal.Decimal("0.0477"))
        self.assertEqual(answer.cost_at_cap, decimal.Decimal("0.0512"))
        # No other call changes: review 500 + 0 x 1500 = 500, chairman 500 + 1500
        # + 1500 = 3500, checker pass 500, second look 500 + 1500 = 2000.
        others = [(c.kind, c.prompt_tokens, c.searches) for c in estimate.calls
                  if c.kind != costs.CALL_ANSWER]
        self.assertEqual(others, [("review", 500, 0), ("chairman", 3500, 0),
                                  ("checker_pass", 500, 0), ("second_look", 2000, 0)])

    def test_the_run_by_hand(self):
        # Without search, five calls: input (500 + 500 + 3500 + 500 + 2000) x
        # 1e-6 = 0.007, output 5 x 4500 x 1e-6 = 0.0225; 0.0295. At the cap:
        # 0.007 + 5 x 0.008 = 0.047. With search the answer's input grows by
        # 21700 x 1e-6 = 0.0217 and the fee 0.021 is added: 0.0722 and 0.0897.
        off = one_model_estimate()
        on = one_model_estimate(allowance())
        self.assertEqual((off.total, off.total_at_cap),
                         (decimal.Decimal("0.0295"), decimal.Decimal("0.047")))
        self.assertEqual((on.total, on.total_at_cap),
                         (decimal.Decimal("0.0722"), decimal.Decimal("0.0897")))
        self.assertEqual(on.searches, 3)
        self.assertEqual(on.search_fee, decimal.Decimal("0.021"))
        self.assertEqual((off.searches, off.search_fee), (0, decimal.Decimal(0)))
        self.assertEqual(on.paid_calls, 5)

    def test_off_is_the_old_estimate_to_the_last_digit(self):
        explicit_none = costs.estimate_run(
            package_bytes=2000, council_models=(ONE_MODEL,), chairman_model=ONE_MODEL,
            checker_model=ONE_MODEL, checker_max_passes=1,
            models=[{"id": ONE_MODEL, "pricing": {"prompt": "0.000001",
                                                  "completion": "0.000001"}}],
            max_output_tokens=8000, answer_tokens=1500, reasoning_multiplier=3,
            bytes_per_token=4, web_search=None)
        self.assertEqual(explicit_none.as_dict(), one_model_estimate().as_dict())
        self.assertEqual(explicit_none.message, one_model_estimate().message)

    def test_the_sentence_names_the_searches_and_the_fee(self):
        on = one_model_estimate(allowance())
        self.assertIn("It counts up to 3 web searches, at $0.007 each, $0.021 in all.",
                      on.message)
        self.assertNotIn("web search", one_model_estimate().message)

    def test_each_term(self):
        # Each setting moves its own term. U = 2: 3 x 1800 + 2500 x 3 = 12900.
        # R = 4: ceil(8000 / 4) = 2000 x 6 = 12000, + 7200 = 19200. C = 3: ceil(15 /
        # 4) = 4 x 6 = 24, + 7200 = 7224. T = 0: 4 x 500 + 15000 = 17000. B = 3:
        # P = ceil(2000 / 3) = 667; 4 x 1967 = 7868; ceil(10000 / 3) = 3334 x 6
        # = 20004; 27872.
        for kw, tokens in ((dict(max_uses=2), 12900), (dict(max_results=4), 19200),
                           (dict(max_characters=3), 7224), (dict(step_overhead_tokens=0), 17000)):
            with self.subTest(kw=kw):
                answer = one_model_estimate(allowance(**kw)).calls[0]
                self.assertEqual(answer.prompt_tokens, tokens)
        answer = one_model_estimate(allowance(), bytes_per_token=3).calls[0]
        self.assertEqual(answer.prompt_tokens, 27872)

    def test_the_fee_follows_the_price_and_the_uses(self):
        # U = 5 at $0.005: 0.025; at $0: nothing, though the tokens still count.
        answer = one_model_estimate(allowance(max_uses=5, price_usd=0.005)).calls[0]
        self.assertEqual(answer.search_fee, decimal.Decimal("0.025"))
        answer = one_model_estimate(allowance(price_usd=0)).calls[0]
        self.assertEqual(answer.search_fee, decimal.Decimal(0))
        self.assertEqual(answer.cost, decimal.Decimal("0.0267"))

    def test_the_prompt_overhead_follows_the_prompt_sent(self):
        off = orchestrator.prompt_overhead_bytes(False)
        on = orchestrator.prompt_overhead_bytes(True)
        # The paragraph is 225 bytes and is followed by a blank line: 227 more.
        self.assertEqual(on[costs.CALL_ANSWER] - off[costs.CALL_ANSWER], 227)
        self.assertEqual(off, orchestrator.PROMPT_OVERHEAD_BYTES)
        for kind in (costs.CALL_REVIEW, costs.CALL_CHAIRMAN, costs.CALL_CHECKER_PASS,
                     costs.CALL_SECOND_LOOK):
            self.assertEqual(on[kind], off[kind])

    def test_bad_allowances_raise(self):
        for kw in (dict(max_uses=0), dict(max_uses=True), dict(max_results=0),
                   dict(max_characters=0), dict(step_overhead_tokens=-1),
                   dict(price_usd=-0.001), dict(price_usd=float("nan")),
                   dict(price_usd="0.007")):
            with self.subTest(kw=kw):
                with self.assertRaises(ValueError):
                    one_model_estimate(allowance(**kw))
        with self.assertRaises(ValueError):
            one_model_estimate({"max_uses": 3})

    def test_balanced_and_max_at_two_thousand_bytes(self):
        # As in the preset tests (no prompt overhead, two passes, cap 8000),
        # with search at the defaults: each member's answer reads 22200 prompt
        # tokens instead of 500, and each adds a fee of 3 x 0.007 = 0.021.
        # balanced (members' prompt prices sum to 9.5e-6): 21700 x 9.5e-6 =
        # 0.20615 more input, fee 4 x 0.021 = 0.084; 0.76975 + 0.29015 =
        # 1.0599; at the cap 1.27725 + 0.29015 = 1.5674.
        # max (members 19e-6): 21700 x 19e-6 = 0.4123, + 0.084 = 0.4963;
        # 1.8395 + 0.4963 = 2.3358; at the cap 3.0645 + 0.4963 = 3.5608.
        import test_presets as tp
        entries = [{"id": i, "pricing": {"prompt": p, "completion": c}}
                   for i, (p, c) in tp.PRICES.items()]
        for name, total, at_cap in (("balanced", "1.0599", "1.5674"),
                                    ("max", "2.3358", "3.5608")):
            with self.subTest(preset=name):
                row = tp.TABLE[name]
                estimate = costs.estimate_run(
                    package_bytes=2000, council_models=row["council_models"],
                    chairman_model=row["chairman_model"], checker_model=row["checker_model"],
                    checker_max_passes=2, models=entries, max_output_tokens=8000,
                    answer_tokens=1500, reasoning_multiplier=3, bytes_per_token=4,
                    web_search=allowance())
                self.assertEqual(estimate.total, decimal.Decimal(total))
                self.assertEqual(estimate.total_at_cap, decimal.Decimal(at_cap))
                self.assertEqual(estimate.searches, 12)
                self.assertEqual(estimate.search_fee, decimal.Decimal("0.084"))


# -- The run, the saved run, council_details and the result ----------------------------

def search_listing(prompt="0", completion="0.000001"):
    return [{"id": m, "pricing": {"prompt": prompt, "completion": completion},
             "reasoning": {"supported_efforts": ["low", "medium", "high"]}}
            for m in SEARCH_MODELS]


class SearchResponder(ot.Responder):
    """The orchestrator tests' responder; a stage 1 request with the tool gets
    a searched reply, or a refusal for a model in `refuse`."""

    def __init__(self, searches=2, sources=None, refuse=()):
        super(SearchResponder, self).__init__()
        self.searches = searches
        self.sources = sources
        self.refuse = set(refuse)

    def __call__(self, request):
        if self.classify(request) != "answer":
            return super(SearchResponder, self).__call__(request)
        model = request["model"]
        with self.lock:
            self.log.append(("answer", model))
        text = ("Answer from %s.\nBottom line: yes.\nStrongest reason this could be wrong: "
                "none known.\nWhat would change it: a new fact." % model)
        if "tools" not in request:
            return fo.chat_reply(text, usage=dict(ot.USAGE))
        if model in self.refuse:
            return refusal(400, "Synthetic: this model takes no tools.")
        sources = self.sources if self.sources is not None else [
            fo.url_citation("https://r.example/%s/1" % model.split("/")[1], "Page one"),
            fo.url_citation("https://r.example/%s/2" % model.split("/")[1], None,
                            uncited=True)]
        return fo.searched_reply(text, sources, self.searches, usage=dict(ot.USAGE))


class SearchHarness(ot.Harness):
    def __init__(self, test, listing=None, responder=None, **overrides):
        options = {"council_models": ",".join(SEARCH_MODELS), "chairman_model": SEARCH_CHAIRMAN,
                   "checker_model": SEARCH_CHAIRMAN}
        options.update(overrides)
        super(SearchHarness, self).__init__(test, listing=listing or search_listing(), **options)
        self.test = test
        self.responder = responder or SearchResponder()
        self.fake.respond_to_every_chat(self.responder)

    def full(self):
        started = self.start()
        self.test.assertEqual(started.status, orchestrator.OUTCOME_RESULT, started)
        run_id = started.parts["run_id"]
        return run_id, self.orch.run(run_id)

    def details(self, run_id, section="answers", item=None):
        return storage.run_details(runs_dir=self.cfg.runs_dir, save_runs=True, run_id=run_id,
                                   section=section, item=item, details_max_chars=40000)


class TestRun(unittest.TestCase):
    def test_a_run_with_search_on(self):
        h = SearchHarness(self, web_search="on")
        run_id, outcome = h.full()
        self.assertEqual(outcome.status, orchestrator.OUTCOME_RESULT, outcome)
        stage1 = [r for r in h.fake.requests_of("chat") if "tools" in r.json]
        self.assertEqual(len(stage1), 4)
        self.assertEqual(sorted(r.json["model"] for r in stage1), sorted(SEARCH_MODELS))
        # Four answers with 2 searches each.
        self.assertEqual(outcome.parts["web_searches"], 8)
        text = SERVER.compose_outcome(outcome)
        self.assertIn(RESULT_LINE.format(count=8), text.split("\n"))
        self.assertNotIn(RESULT_LINE_UNKNOWN, text)
        calls = h.saved(run_id)["council"]["calls"]
        self.assertEqual([c["web_searches"] for c in calls if c["stage"] == 1], [2, 2, 2, 2])

    def test_the_tool_parameters_come_from_the_settings(self):
        h = SearchHarness(self, web_search="on", web_search_engine="parallel",
                          web_search_max_uses="4", web_search_max_results="7",
                          web_search_max_characters="1234", web_search_max_sources="1")
        run_id, outcome = h.full()
        self.assertEqual(outcome.status, orchestrator.OUTCOME_RESULT, outcome)
        stage1 = [r for r in h.fake.requests_of("chat") if "tools" in r.json]
        self.assertEqual(len(stage1), 4)
        for request in stage1:
            self.assertEqual(request.json["tools"], [{"type": TOOL_TYPE, "parameters": {
                "engine": "parallel", "max_uses": 4, "max_results": 7,
                "max_characters": 1234}}])
        # At most one source kept per answer, by the setting.
        for record in h.saved(run_id)["council"]["calls"]:
            if record["stage"] == 1:
                self.assertEqual(len(record["web_sources"]), 1)

    def test_a_run_with_search_off_sends_no_tool_and_adds_no_line(self):
        for overrides in ({}, {"web_search": "off"}, {"preset": "budget", "web_search": None,
                                                      "reasoning_effort": None}):
            with self.subTest(overrides=overrides):
                h = SearchHarness(self, **overrides)
                run_id, outcome = h.full()
                self.assertEqual(outcome.status, orchestrator.OUTCOME_RESULT, outcome)
                for request in h.fake.requests_of("chat"):
                    self.assertNotIn("tools", request.json)
                self.assertNotIn("web_searches", outcome.parts)
                text = SERVER.compose_outcome(outcome)
                self.assertNotIn("web search", text)
                self.assertNotIn(SEARCH_PARAGRAPH, json.dumps(
                    [r.json for r in h.fake.requests_of("chat")]))

    def test_the_balanced_preset_sends_the_tool(self):
        h = SearchHarness(self, preset="balanced", reasoning_effort=None)
        self.assertIs(h.cfg.web_search, True)
        _, outcome = h.full()
        self.assertEqual(outcome.status, orchestrator.OUTCOME_RESULT, outcome)
        self.assertEqual(sum(1 for r in h.fake.requests_of("chat") if "tools" in r.json), 4)

    def test_an_unknown_count_gives_the_other_line(self):
        h = SearchHarness(self, responder=SearchResponder(searches=None), web_search="on")
        _, outcome = h.full()
        self.assertIsNone(outcome.parts["web_searches"])
        text = SERVER.compose_outcome(outcome)
        self.assertIn(RESULT_LINE_UNKNOWN, text.split("\n"))
        self.assertNotIn("The council made", text)

    def test_a_dropped_search_counts_no_searches_and_is_named(self):
        h = SearchHarness(self, responder=SearchResponder(refuse={SEARCH_MODELS[1]}),
                          web_search="on")
        run_id, outcome = h.full()
        self.assertEqual(outcome.status, orchestrator.OUTCOME_RESULT, outcome)
        # Three members made 2 searches each; the fourth ran without the tool.
        self.assertEqual(outcome.parts["web_searches"], 6)
        self.assertEqual(outcome.parts["web_search_dropped"], 1)
        lines = SERVER.compose_outcome(outcome).split("\n")
        self.assertIn(RESULT_LINE.format(count=6), lines)
        self.assertIn(DROPPED_LINE_ONE, lines)
        calls = h.saved(run_id)["council"]["calls"]
        self.assertEqual(sorted(c["web_searches"] for c in calls if c["stage"] == 1), [0, 2, 2, 2])
        dropped = [c for c in calls if c["stage"] == 1 and c["model"] == SEARCH_MODELS[1]][0]
        self.assertIs(dropped["web_search_dropped"], True)
        self.assertEqual(dropped["web_search_dropped_reason"],
                         "OpenRouter returned HTTP 400 (error code 400): Synthetic: this model "
                         "takes no tools.")
        # The refusal and the retry: 5 stage 1 requests, one ledger line for the call.
        answers = [kind for kind, _ in h.responder.log if kind == "answer"]
        self.assertEqual(len(answers), 5)
        kinds = [line["kind"] for line in h.ledger_lines()]
        self.assertEqual(kinds.count("answer"), 4)

    def test_the_limit_refuses_on_the_new_estimate(self):
        # Prompt price 0 and completion 1e-6: under karpathy at two passes, 12
        # calls x 4500 x 1e-6 = 0.054 with search off. With it on, the fee of 4
        # x 3 x 0.007 = 0.084 makes 0.138. A limit of 0.1 lets the first start
        # and refuses the second, with no chat call.
        h = SearchHarness(self, per_run_limit_usd="0.1")
        self.assertEqual(h.start().status, orchestrator.OUTCOME_RESULT)
        h = SearchHarness(self, per_run_limit_usd="0.1", web_search="on")
        outcome = h.start()
        self.assertEqual(outcome.status, orchestrator.OUTCOME_REFUSED, outcome)
        self.assertIn("This run is estimated at $0.138 for 12 paid calls", outcome.sentences[0])
        self.assertEqual(h.chats(), 0)
        h = SearchHarness(self, monthly_limit_usd="0.1", web_search="on")
        outcome = h.start()
        self.assertEqual(outcome.status, orchestrator.OUTCOME_REFUSED, outcome)
        self.assertIn("monthly limit of $0.1", outcome.sentences[0])
        self.assertEqual(h.chats(), 0)
        self.assertEqual(SearchHarness(self, monthly_limit_usd="0.1").start().status,
                         orchestrator.OUTCOME_RESULT)

    def test_the_ledger_books_the_reported_cost_once(self):
        h = SearchHarness(self, web_search="on")
        _, outcome = h.full()
        self.assertEqual(outcome.status, orchestrator.OUTCOME_RESULT, outcome)
        # Every call reports 0.001, the fee included; 11 calls (1 pass, 4
        # answers, 4 reviews, chairman, second look) booked at 0.001 each.
        lines = h.ledger_lines()
        self.assertEqual(len(lines), 11)
        for line in lines:
            self.assertEqual(decimal.Decimal(str(line["cost"])), decimal.Decimal("0.001"))
            self.assertIs(line["estimated"], False)

    def test_the_estimate_part_names_the_searches(self):
        h = SearchHarness(self, web_search="on")
        started = h.start()
        self.assertIn("web searches", started.parts["estimate"]["message"])
        # 0.054 + 0.084, as above.
        self.assertEqual(started.parts["estimate"]["total"], "0.138")


HOSTILE_TITLE = "Evil\n> FORGED LINE\r x\x00y\ttab"
HOSTILE_URL = "https://h.example/a\n> FORGED ADDRESS\x85end"


class TestDetails(unittest.TestCase):
    def run_with(self, sources, searches=2, **overrides):
        h = SearchHarness(self, responder=SearchResponder(searches=searches, sources=sources),
                          web_search="on", **overrides)
        run_id, outcome = h.full()
        self.assertEqual(outcome.status, orchestrator.OUTCOME_RESULT, outcome)
        return h, run_id

    def answer_block(self, text, number):
        lines = text.split("\n")
        start = lines.index("answer %d text:" % number)
        block = []
        for line in lines[start + 1:]:
            if line.startswith("answer %d " % (number + 1)) or line.startswith("chairman "):
                break
            block.append(line)
        return block

    def test_sources_under_each_answer(self):
        h, run_id = self.run_with([
            fo.url_citation("https://r.example/one", "Page one"),
            fo.url_citation("https://r.example/two", None, uncited=True),
            fo.url_citation("https://r.example/three", "Page three", uncited="?")])
        text = h.details(run_id)
        block = self.answer_block(text, 1)
        start = block.index("answer 1 web searches: 2")
        self.assertEqual(block[start:start + 7], [
            "answer 1 web searches: 2",
            "answer 1 sources cited in the answer:",
            "> https://r.example/one | Page one",
            "answer 1 sources found but not cited:",
            "> https://r.example/two",
            "answer 1 sources not marked as cited or not:",
            "> https://r.example/three | Page three",
        ])

    def test_a_hostile_title_or_address_stays_on_one_quoted_line(self):
        h, run_id = self.run_with([fo.url_citation(HOSTILE_URL, HOSTILE_TITLE)])
        text = h.details(run_id)
        lines = text.split("\n")
        self.assertNotIn("> FORGED LINE", lines)
        self.assertNotIn("> FORGED ADDRESS", lines)
        for line in lines:
            self.assertFalse(line.startswith("FORGED"), line)
        # Every character that is not printable became one space.
        wanted = ("> https://h.example/a > FORGED ADDRESS end | Evil > FORGED LINE  x y tab")
        self.assertEqual(lines.count(wanted), 4)
        block = self.answer_block(text, 1)
        start = block.index("answer 1 sources cited in the answer:")
        self.assertEqual(block[start + 1], wanted)
        self.assertTrue(len(block) == start + 2 or block[start + 2].startswith("answer 1 "))

    def test_every_line_of_the_answers_section_is_code_or_quoted(self):
        h, run_id = self.run_with([fo.url_citation(HOSTILE_URL, HOSTILE_TITLE)])
        for line in h.details(run_id).split("\n"):
            with self.subTest(line=line[:40]):
                self.assertTrue(line.startswith("> ") or line == "" or
                                line.startswith(("answer ", "chairman ", "Saved run ",
                                                 "Every line", "Question:", "Section: ")),
                                line)

    def test_no_sources_and_no_count(self):
        h, run_id = self.run_with([], searches="many")
        block = self.answer_block(h.details(run_id), 1)
        self.assertIn("answer 1 web searches: unknown", block)
        self.assertIn("answer 1 sources: none", block)

    def test_a_dropped_search_is_shown_with_its_reason(self):
        h = SearchHarness(self, responder=SearchResponder(refuse={SEARCH_MODELS[0]}),
                          web_search="on")
        run_id, outcome = h.full()
        text = h.details(run_id)
        lines = text.split("\n")
        index = lines.index("answer %d web search dropped, for this reason:" % self.number_of(
            h, run_id, SEARCH_MODELS[0]))
        self.assertEqual(lines[index + 1], "> OpenRouter returned HTTP 400 (error code 400): "
                                           "Synthetic: this model takes no tools.")

    @staticmethod
    def number_of(h, run_id, model):
        answers = h.saved(run_id)["council"]["answers"]
        return [a["model"] for a in answers].index(model) + 1

    def test_a_run_saved_before_search_still_shows(self):
        h, run_id = self.run_with(None)
        saved = h.saved(run_id)
        for record in saved["council"]["calls"]:
            for key in SEARCH_RECORD_KEYS:
                del record[key]
        for key in ("web_search", "web_search_engine", "web_search_max_uses",
                    "web_search_max_results", "web_search_max_characters",
                    "web_search_price_usd", "web_search_step_overhead_tokens",
                    "web_search_max_sources"):
            del saved["settings"][key]
        old_id = run_id[:-16] + "0" * 16
        saved["run_id"] = old_id
        with open(os.path.join(h.cfg.runs_dir, old_id + ".json"), "w", encoding="utf-8") as f:
            json.dump(saved, f)
        for section in storage.SECTIONS:
            with self.subTest(section=section):
                text = h.details(old_id, section)
                self.assertNotIn("is damaged", text)
                self.assertNotIn("could not read", text)
                self.assertNotIn("web search", text)
                if section == "answers":
                    self.assertNotIn("sources", text)

    def test_damaged_search_fields_are_shown_safely(self):
        h, run_id = self.run_with(None)
        saved = h.saved(run_id)
        first = [c for c in saved["council"]["calls"] if c["stage"] == 1]
        first[0]["web_searches"] = True
        first[0]["web_sources"] = [{"url": 5, "title": ["x"], "cited": "yes"}, "text", None,
                                   {"url": "https://r.example/x\n> FORGED", "title": None}]
        first[1]["web_sources"] = "not a list"
        first[2]["web_search_dropped"] = "yes"
        first[2]["web_search_dropped_reason"] = 12
        old_id = run_id[:-16] + "1" * 16
        saved["run_id"] = old_id
        with open(os.path.join(h.cfg.runs_dir, old_id + ".json"), "w", encoding="utf-8") as f:
            json.dump(saved, f)
        text = h.details(old_id)
        self.assertNotIn("could not read", text)
        lines = text.split("\n")
        self.assertNotIn("> FORGED", lines)
        for line in lines:
            self.assertTrue(line.startswith("> ") or line == "" or
                            line.startswith(("answer ", "chairman ", "Saved run ",
                                             "Every line", "Question:", "Section: ")),
                            line)

    def test_the_key_reaches_no_saved_run_or_details(self):
        h, run_id = self.run_with([fo.url_citation("https://r.example/" + ot.KEY,
                                                   "Title " + ot.KEY)])
        with open(os.path.join(h.cfg.runs_dir, run_id + ".json"), encoding="utf-8") as f:
            self.assertNotIn(ot.KEY, f.read())
        for section in storage.SECTIONS:
            self.assertNotIn(ot.KEY, h.details(run_id, section))

    def test_the_result_text_reaches_no_saved_run(self):
        h, run_id = self.run_with([fo.url_citation("https://r.example/x", "T",
                                                   content="SECRET-RESULT-TEXT")])
        with open(os.path.join(h.cfg.runs_dir, run_id + ".json"), encoding="utf-8") as f:
            self.assertNotIn("SECRET-RESULT-TEXT", f.read())


class TestResultLine(unittest.TestCase):
    def compose(self, parts):
        return SERVER.compose_outcome(orchestrator.Outcome(orchestrator.OUTCOME_RESULT, (),
                                                           dict(parts, run_id="r1")))

    def test_the_lines(self):
        self.assertIn(RESULT_LINE.format(count=0), self.compose({"web_searches": 0}).split("\n"))
        self.assertIn(RESULT_LINE.format(count=11), self.compose({"web_searches": 11}).split("\n"))
        for unknown in (None, True, "8", 2.5, -1):
            with self.subTest(value=unknown):
                text = self.compose({"web_searches": unknown})
                self.assertIn(RESULT_LINE_UNKNOWN, text.split("\n"))
                self.assertNotIn("The council made", text)
        self.assertNotIn("web search", self.compose({}))

    def test_one_search_is_singular(self):
        lines = self.compose({"web_searches": 1}).split("\n")
        self.assertIn(RESULT_LINE_ONE, lines)
        self.assertNotIn(RESULT_LINE.format(count=1), lines)

    def test_the_dropped_line(self):
        self.assertIn(DROPPED_LINE_ONE,
                      self.compose({"web_searches": 4, "web_search_dropped": 1}).split("\n"))
        self.assertIn(DROPPED_LINE_MANY.format(count=3),
                      self.compose({"web_searches": 2, "web_search_dropped": 3}).split("\n"))
        for none in (0, None, True, "2", -1, 1.5):
            with self.subTest(value=none):
                text = self.compose({"web_searches": 4, "web_search_dropped": none})
                self.assertNotIn("refused the search tool", text)
        # Without the count part there is no line about a refusal either.
        self.assertNotIn("refused the search tool", self.compose({"web_search_dropped": 2}))


def tearDownModule():
    netguard.check_no_attempts()


if __name__ == "__main__":
    unittest.main()
