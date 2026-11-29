"""Tests for ranked gaps: the checker gives no blocking flag, ranks every gap
by how pressing it is, and calls the context sufficient only when it lists no
gap; every gap not settled is open and goes to the user, the most pressing
first; a gap still open when the council runs makes the answer conditional
and caps the confidence label at medium.

No network: the only transport is the fake in tests/fake_openrouter.py.
Expected text is written out by hand in this file.
"""

import json
import os
import sys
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
from backend import checker, confidence, orchestrator, package  # noqa: E402

SERVER = mt.load_server_module()
SKILL_PATH = os.path.join(REPO_ROOT, "skills", "council", "SKILL.md")

RANK_LINE = ("List every gap, the most pressing first: the gap that would change the "
             "answer most comes first, and a small gap that would only add detail comes "
             "last. There is no limit on the number of gaps.")
WHY_LINE = ("\"why\" says how it changes the answer, in the form \"if A the answer is X, "
            "if B it is Y\", or, for a small gap, what it would add.")
SHAPE_END = ("\"where\": \"session\" or \"file\" or \"user\"}], \"leading_language\": "
             "[string]}. The verdict is \"insufficient\" when you list any gap, and "
             "\"sufficient\" only when you list none.")
OPEN_LINE = "Gaps still open: {count}, the gaps numbered {numbers} above, the most pressing first."
OPEN_NONE_LINE = "Gaps still open: none."
GAP_HEADING = "Gap {number} ({where}), what is needed:"
LIMIT_MESSAGE = (
    "The context checker has already run {used} of the {limit} passes allowed for this "
    "run, so no further pass was run and nothing was spent. Go on to the council run; "
    "any gap still open will be answered conditionally.")


def gap(needed, where="user", why="If A the answer is X, if B it is Y."):
    return {"needed": needed, "why": why, "where": where}


def reply(verdict, gaps=(), leading=()):
    return {"verdict": verdict, "gaps": list(gaps), "leading_language": list(leading)}


def checker_text(data):
    return json.dumps(data)


class TestThePrompt(unittest.TestCase):
    def test_no_blocking_flag_is_asked_for(self):
        prompt = checker.CHECKER_SYSTEM_PROMPT
        self.assertNotIn("blocking", prompt)
        self.assertNotIn("note", prompt)

    def test_gaps_are_ranked_by_how_pressing_they_are(self):
        lines = checker.CHECKER_SYSTEM_PROMPT.split("\n")
        self.assertIn(RANK_LINE, lines)
        self.assertIn(WHY_LINE, lines)
        self.assertTrue(lines[-1].endswith(SHAPE_END))

    def test_the_gap_keys(self):
        self.assertEqual(checker.GAP_KEYS, ("needed", "why", "where"))

    def test_the_package_notices_name_no_blocking_gap(self):
        for text in (package.HELD_BACK_NOTICE, package.CUT_NOTICE):
            self.assertNotIn("blocking", text)


class TestTheReply(unittest.TestCase):
    def parse(self, data):
        return checker._parse_checker_reply(checker_text(data))

    def test_any_gap_makes_it_insufficient(self):
        parsed, problem = self.parse(reply("sufficient", [gap("a small detail")]))
        self.assertIsNone(problem)
        self.assertEqual(parsed["verdict"], "insufficient")
        self.assertEqual(parsed["stated_verdict"], "sufficient")
        self.assertEqual(parsed["gaps"], [{"rank": 1, "needed": "a small detail",
                                           "why": "If A the answer is X, if B it is Y.",
                                           "where": "user"}])

    def test_no_gap_is_sufficient(self):
        parsed, problem = self.parse(reply("insufficient"))
        self.assertIsNone(problem)
        self.assertEqual(parsed["verdict"], "sufficient")

    def test_an_old_blocking_flag_is_ignored_not_refused(self):
        item = gap("the budget")
        item["blocking"] = False
        parsed, problem = self.parse(reply("insufficient", [item]))
        self.assertIsNone(problem)
        self.assertEqual(parsed["verdict"], "insufficient")
        self.assertEqual(parsed["ignored_keys"], ["gaps[1].blocking"])
        self.assertNotIn("blocking", parsed["gaps"][0])


class TestOpenGaps(ot.Base):
    def test_every_gap_is_open_in_rank_order(self):
        h = self.harness()
        h.responder.checker_replies = [reply("insufficient", [
            gap("the biggest question"), gap("a middle one", "file"), gap("a small detail")])]
        outcome = h.start()
        self.assertEqual(outcome.parts["open"], [1, 2, 3])
        self.assertNotIn("notes", outcome.parts)
        text = SERVER.compose_outcome(outcome)
        lines = text.split("\n")
        self.assertIn(OPEN_LINE.format(count=3, numbers="1, 2, 3"), lines)
        self.assertIn(GAP_HEADING.format(number=1, where="user"), lines)
        self.assertIn(GAP_HEADING.format(number=2, where="file"), lines)
        self.assertNotIn("blocking", text.lower())
        self.assertNotIn("Notes", text)

    def test_a_marked_gap_is_closed_and_the_rest_stay_open(self):
        h = self.harness(checker_max_passes=None)
        both = reply("insufficient", [gap("the budget"), gap("the deadline")])
        h.responder.checker_replies = [both, both]
        run_id = h.start().parts["run_id"]
        checked = h.check(run_id, dont_know=[1])
        self.assertEqual(checked.parts["open"], [2])
        lines = SERVER.compose_outcome(checked).split("\n")
        self.assertIn(OPEN_LINE.format(count=1, numbers="2"), lines)

    def test_nothing_open_after_a_sufficient_pass(self):
        h = self.harness()
        outcome = h.start()
        self.assertEqual(outcome.parts["verdict"], "sufficient")
        self.assertEqual(outcome.parts["open"], [])

    def test_all_gaps_marked_leaves_none_open(self):
        h = self.harness(checker_max_passes=None)
        one = reply("insufficient", [gap("the budget")])
        h.responder.checker_replies = [one, one]
        run_id = h.start().parts["run_id"]
        checked = h.check(run_id, dont_know=[1])
        self.assertEqual(checked.parts["open"], [])
        self.assertIn(OPEN_NONE_LINE, SERVER.compose_outcome(checked).split("\n"))

    def test_every_open_gap_reaches_the_council_as_unresolved(self):
        h = self.harness()
        h.responder.checker_replies = [reply("insufficient", [gap("the budget"),
                                                              gap("a small detail")])]
        run_id = h.start().parts["run_id"]
        outcome = h.orch.run(run_id)
        self.assertEqual(outcome.status, orchestrator.OUTCOME_RESULT, outcome)
        self.assertEqual(outcome.sentences[0], orchestrator.CONDITIONAL_ANSWER_NOTE)
        saved = h.saved(run_id)
        self.assertEqual([g["needed"] for g in saved["checker"]["unresolved"]],
                         ["the budget", "a small detail"])
        self.assertEqual(saved["confidence"]["signals"]["checker"]["allows"], "medium")

    def test_the_limit_message(self):
        self.assertEqual(checker.LIMIT_REACHED_MESSAGE, LIMIT_MESSAGE)


class TestTheCouncilPrompt(unittest.TestCase):
    def test_small_gaps_are_not_called_facts_that_change_the_answer(self):
        from backend import council
        self.assertTrue(council.CONDITIONAL_BLOCK.startswith(
            "Some facts could not be obtained. They are listed below as quoted material "
            "from the context check"))
        self.assertTrue(council.CONDITIONAL_BLOCK.endswith(
            "Answer conditionally: for each missing fact that would change the answer, state "
            "the assumption you make, or give the answer for each case."))


class TestSavedGaps(ot.Base):
    def test_a_new_run_shows_no_blocking_line(self):
        h = self.harness()
        h.responder.checker_replies = [reply("insufficient", [gap("the budget")])]
        run_id = h.start().parts["run_id"]
        from backend import storage
        text = storage.run_details(runs_dir=h.cfg.runs_dir, save_runs=True, run_id=run_id,
                                   section="gaps", details_max_chars=100000)
        self.assertIn("gap 1 needed", text)
        self.assertNotIn("blocking", text)


class TestTheLabel(unittest.TestCase):
    def test_an_open_gap_caps_the_label_at_medium(self):
        for status, conditional, reason in (("unresolved", False, "unresolved"),
                                            ("satisfied", True, "conditional_run")):
            with self.subTest(reason=reason):
                signal = confidence._checker_signal({"conditional": conditional},
                                                    {"status": status})
                self.assertEqual(signal["allows"], "medium")
                self.assertEqual(signal["reason"], reason)


class TestTheSkill(unittest.TestCase):
    def setUp(self):
        with open(SKILL_PATH, encoding="utf-8") as handle:
            self.text = handle.read()

    def test_no_blocking_label_and_no_unasked_notes(self):
        self.assertNotIn("blocking", self.text)
        self.assertNotIn("never ask about one", self.text)
        self.assertNotIn("A gap that is not blocking is a note", self.text)

    def test_every_open_gap_is_looked_for_and_the_rest_asked_most_pressing_first(self):
        self.assertIn("for every open gap, whatever its `where`", self.text)
        self.assertIn("only the gaps you could not settle, most pressing first", self.text)
        self.assertIn('"Gaps still open": the gaps for step 5.', self.text)

    def test_a_flagged_phrase_inside_a_source_moves_to_its_cut(self):
        self.assertIn("With a pass left, rewrite every flagged phrase outside a source; one "
                      "inside a source moves to that source's `cut`.", self.text)
        self.assertIn("step 7 if you changed the package, else step 8", self.text)
        self.assertNotIn("step 7 if you rewrote a phrase", self.text)

    def test_inconclusive_is_only_the_chairmans_step(self):
        self.assertIn("- Inconclusive: no confidence can be given: the council's conflict was "
                      "one the chairman could not settle (it lowered a Low).", self.text)


if __name__ == "__main__":
    unittest.main()
