"""Tests for the council skill's conversation with the user: what it looks for
before it asks, what it asks, when it asks nothing, and that the result lines
and stop sentences it quotes are the ones the code writes.

No Claude session, no network and no cost. Each check returns a list of
problems, so the same check runs on the real file and on a copy of its text
with one fault planted in it.
"""

import os
import sys
import unittest

TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(TESTS_DIR)
for _path in (REPO_ROOT, TESTS_DIR):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import netguard  # noqa: E402,F401
import test_mcp_server as mt  # noqa: E402
from backend import orchestrator  # noqa: E402

SERVER = mt.load_server_module()
SKILL_PATH = os.path.join(REPO_ROOT, "skills", "council", "SKILL.md")
SKILL_MAX_BYTES = 20000

# Phrases the skill must hold, each with what it is for, written by hand.
REQUIRED = (
    ("look for every gap whatever its where", "whatever its `where`"),
    ("where to look", "in this conversation, the project folder's files and your memory files"),
    ("the web comes after them, for a fact anyone could look up",
     "then, for a fact anyone could look up, on the web with your own search tool"),
    ("nothing else is searched", "and nowhere else"),
    ("a web fact is an outside source with its address",
     "A fact found on the web goes in as `outside-source`: the page's address in `reference`"),
    ("a web page's words are kept unchanged", "the page's words, unchanged, as `content`"),
    ("a web search is not a route to a model",
     "A web search for a fact is not a route to a model."),
    ("the relay names the sentences on web searches", "the sentences on web searches"),
    ("say what was found and where", "what you found and where"),
    ("say it even with nothing to ask", "with none, say what you found and where"),
    ("a held-back source is asked about with its date",
     "each held-back source, with \"is this still valid?\" and its date"),
    ("ask only what could not be settled", "only the gaps you could not settle"),
    ("every open gap is looked for", "for every open gap, whatever its `where`"),
    ("the rest is asked most pressing first", "only the gaps you could not settle, most pressing first"),
    ("a sufficient verdict asks nothing",
     "Verdict `sufficient`: ask nothing, held-back sources included"),
    ("a failed pass or no pass left asks nothing",
     "A failed pass, or no pass left (passes used M of M): ask nothing; step 8."),
    ("step 8 is the council run", "8. Call `council_run` once"),
    ("I don't know is a fine answer", "the note that \"I don't know\" is a fine answer"),
    ("unknown gaps go in dont_know", "gaps the user does not know go in `dont_know`"),
    ("never asked again, even reworded",
     "Never ask again about a gap the user does not know, even reworded."),
    ("an outside file only on a yes", "a file outside the project folder goes in only on a yes"),
    ("the first call of a typed run comes before any question",
     "as the first council call of the turn, before asking the user anything"),
    ("flagged phrases are rewritten while a pass is left",
     "With a pass left, rewrite every flagged phrase outside a source; one inside a source "
     "moves to that source's `cut`."),
    ("a changed package is checked once more, else the council runs",
     "step 7 if you changed the package, else step 8"),
    ("an unchanged package goes to the council run", "step 7 if the package changed, else step 8"),
    ("a credit stop is relayed as a stop", "\"OpenRouter refused a call because\""),
    ("a stale source goes where only the checker sees it",
     "Put it in `held_back`, which only the checker sees."),
    ("the package names held_back", "`sources`, `held_back`, `options`"),
    ("a confirmed held-back source moves to the sources",
     "a held-back source the user confirmed moves to `sources`"),
    ("a stale refusal moves the sources to held_back",
     "put the sources the sentence lists in `held_back`"),
    ("a project folder file is the user's own material",
     "or a project folder file no model wrote"),
    ("a file's excerpt is copied word for word", "excerpt, word for word, as `content`"),
    ("cut parts go in cut, marked", "cut parts go in `cut`, marked `[…]`"),
    ("a stated fact keeps the user's own words", "dated today, in the user's own words"),
    ("only a file from outside the project folder is undetermined",
     "`undetermined`: a file outside the project folder whose origin is unknown"),
)
# Old rules this skill replaced.
ABSENT = ("a source the user did not confirm stays out", "a file you found yourself",
          "offered once per run", "Ask nothing more in this run", "up to three prompts",
          "Gaps only the user can fill", "never resend an unchanged package")
# Result lines the skill quotes, each the start of a line the server writes.
QUOTED_LINES = ("Gaps still open", "Gaps the user does not know",
                "Gaps found in this pass")
STOP_START = "OpenRouter refused a call because"


def skill_text():
    with open(SKILL_PATH, encoding="utf-8") as handle:
        return handle.read()


def server_lines():
    return [value for name, value in vars(SERVER).items()
            if name.startswith("LINE_") and isinstance(value, str)]


def conversation_problems(text):
    problems = []
    flat = " ".join(text.split())
    for label, phrase in REQUIRED:
        if phrase not in flat:
            problems.append("the skill does not say: %s" % label)
    for phrase in ABSENT:
        if phrase in flat:
            problems.append("the skill still holds %r" % phrase)
    lines = server_lines()
    for phrase in QUOTED_LINES:
        if "\"%s\"" % phrase not in flat:
            problems.append("the skill does not quote %r" % phrase)
        if not any(line.startswith(phrase) for line in lines):
            problems.append("no server line starts with %r" % phrase)
    return problems


class TestSkillConversation(unittest.TestCase):
    def test_the_size_limit(self):
        with open(SKILL_PATH, "rb") as handle:
            self.assertLessEqual(len(handle.read()), SKILL_MAX_BYTES)

    def test_the_skill_passes(self):
        self.assertEqual(conversation_problems(skill_text()), [])

    def test_each_required_phrase_removed_is_caught(self):
        text = " ".join(skill_text().split())
        for label, phrase in REQUIRED:
            with self.subTest(label=label):
                self.assertIn(phrase, text)
                self.assertNotEqual(conversation_problems(text.replace(phrase, "")), [])

    def test_each_old_rule_put_back_is_caught(self):
        for phrase in ABSENT:
            with self.subTest(phrase=phrase):
                planted = skill_text() + "\n- " + phrase + ".\n"
                self.assertNotEqual(conversation_problems(planted), [])

    def test_a_quoted_line_the_server_does_not_write_is_caught(self):
        planted = skill_text().replace("\"Gaps still open\"", "\"Open gaps left\"")
        self.assertNotEqual(conversation_problems(planted), [])

    def test_each_stop_sentence_starts_as_the_skill_quotes(self):
        for sentence in (orchestrator.CREDIT_STOP_MESSAGE, orchestrator.KEY_LIMIT_STOP_MESSAGE,
                         orchestrator.BUDGET_STOP_MESSAGE):
            self.assertTrue(sentence.startswith(STOP_START))
        self.assertIn(STOP_START, skill_text())


if __name__ == "__main__":
    unittest.main()
