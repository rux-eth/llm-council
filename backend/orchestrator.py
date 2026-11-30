"""Composes a council run from the engine modules.

The tool server (not yet wired) hands each paid call to one of three entry
points: `start`, `check` and `run`. This module decides the order of the
checks before any paid call, holds the working state of every run in memory,
calls the context checker and the council, records every paid call in the
spend ledger, saves the run, and returns a plain value: a refusal with its
sentences, or a result with its parts. The server words the value.

It reads no environment and no setting of its own: the settings object, the
transport, the gate, the clock and the random sources are handed to it.

The gate has three calls, made only here, only while this module's one-call
lock is held, and each before the paid call it covers:
`create_run_record(run_id, session_id, pass_ceiling)`, `record_pass(run_id)`
and `record_execution(run_id)`. A pass is the value True; a refusal is a
non-empty string; anything else, or an exception, refuses the tool call
before its paid call. A gate function that ends without returning gives None,
which is never read as a pass.
"""

import dataclasses
import datetime
import decimal
import string
import threading
from typing import Any, Dict, Tuple

from . import checker, confidence, config, costs, council, openrouter, package, storage

# -- Outcomes ----------------------------------------------------------------

OUTCOME_RESULT = "result"
OUTCOME_REFUSED = "refused"
OUTCOME_ERROR = "error"


@dataclasses.dataclass(frozen=True)
class Outcome:
    """What an entry point returns. `status` is one of the three outcomes;
    `sentences` are full sentences in the order they arose; `parts` holds the
    result's pieces. Model text in `parts` is untrusted data for the server
    to quote."""

    status: str
    sentences: Tuple[str, ...]
    parts: Dict[str, Any]


# -- Sentences (each a named constant; the server words the rest) ------------

API_KEY_UNSET_MESSAGE = (
    "The OpenRouter API key is not set, so nothing was done and nothing was spent. "
    "Set openrouter_api_key in the plugin's settings for llm-council, then call again."
)
BUSY_MESSAGE = (
    "Another paid council call is still running in this session, so this call was "
    "refused and nothing was spent. Wait for that call to finish, then call again."
)
WRONG_ARGUMENT_TYPE_MESSAGE = (
    "The argument {name} must be a string, so the call was refused and nothing was "
    "spent. Send it as text, exactly as it was given to you."
)
RUN_NOT_HELD_MESSAGE = (
    "This server does not hold a run with that id: the id is unknown, or the server "
    "has restarted since the run was started. Start a new run with council_start."
)
RUN_USED_UP_MESSAGE = (
    "This run has already been used for its council run, so it cannot be checked or "
    "run again. Start a new run with council_start."
)
MARK_AFTER_FAILED_PASS_MESSAGE = (
    "The previous checker pass failed or its reply could not be used, so it reported "
    "no gaps that could be marked as unknown to the user. Call again without the list "
    "of unknown gaps."
)
MARKS_NOT_RECORDED_MESSAGE = (
    "The marks were not recorded; those gaps stay open and will be answered conditionally."
)
PASS_FAILED_MESSAGE = (
    "The context checker's pass failed or its reply could not be used, and the pass "
    "still counts toward the limit. Its reason is given with this result; call again "
    "for another pass if one is left, or go on to the council run."
)
CANCELLED_MESSAGE = (
    "The call was cancelled before its paid call, so nothing was spent and no pass or "
    "council run was recorded for it. Call again when you are ready."
)
DEADLINE_STOP_MESSAGE = (
    "The run went past its deadline of {seconds} seconds (run_deadline_seconds), so it "
    "was stopped after {done} of the {total} planned paid calls and has no answer; no "
    "further call was started. Every finished call is in the spend ledger and the saved "
    "run. Raise run_deadline_seconds in the plugin's settings for llm-council, or "
    "shorten the context, then start a new run."
)
CANCEL_STOP_MESSAGE = (
    "The run was cancelled, so it was stopped after {done} of the {total} planned paid "
    "calls and has no answer; no further call was started. Every finished call is in "
    "the spend ledger and the saved run, and this run cannot be run again; start a new "
    "run if you still want an answer."
)
RUN_NO_ANSWER_MESSAGE = (
    "The council run ended without an answer (status {status}); the reason is given "
    "with this result and in the saved run. The run is used up; start a new run to try "
    "again."
)
CREDIT_STOP_MESSAGE = (
    "OpenRouter refused a call because the account's credit cannot cover it, so the run was "
    "stopped and no further call was sent; add credits to the OpenRouter account or lower "
    "max_output_tokens in the plugin's settings for llm-council, then start a new run."
)
KEY_LIMIT_STOP_MESSAGE = (
    "OpenRouter refused a call because the API key's credit limit is used up, so the run was "
    "stopped and no further call was sent; raise the key's limit on OpenRouter or wait for it "
    "to reset, then start a new run."
)
BUDGET_STOP_MESSAGE = (
    "OpenRouter refused a call because a budget set on OpenRouter is used up, so the run was "
    "stopped and no further call was sent; raise that budget or wait for it to reset, then "
    "start a new run."
)
RUN_STOPPED_MESSAGE = (
    "This run was stopped because OpenRouter refused a call for lack of credit or a spent "
    "limit, so it cannot be checked or run again. Start a new run once the credit or the "
    "limit allows."
)
CONDITIONAL_ANSWER_NOTE = (
    "Some gaps in the context were still open when the council ran, so this answer is "
    "conditional on the assumptions it states."
)
SECOND_LOOK_FAILED_MESSAGE = (
    "The checker's second look at the answers failed or its reply could not be used, "
    "so the confidence label was set without it; its reason is in the saved run."
)
INTERNAL_FAULT_MESSAGE = (
    "This call stopped because of an unexpected error inside the plugin ({error_type}). "
    "{spend} Start a new run, and report the error type named here if it happens again."
)
MAY_HAVE_SPENT_SENTENCE = (
    "A paid call may have been made before the error, so check the spend ledger before "
    "trying again."
)
NOTHING_SPENT_SENTENCE = "No paid call was made for this call."
STEP_FAULT_MESSAGE = (
    "The {step} failed with an unexpected error ({error_type}); the run went on without it."
)
STEP_SECOND_LOOK = "second look at the answers"
STEP_CONFIDENCE = "confidence label"
STEP_PROGRESS = "progress report"
STEP_CALL_RECORD = "handling of a call record"
LEDGER_FAULT_MESSAGE = (
    "A paid call could not be recorded in the spend ledger because of an unexpected "
    "error ({error_type}), so this month's recorded spending is too low by that call's "
    "cost; the run went on."
)
UNKNOWN_CALL_KIND_MESSAGE = (
    "A council call record had a stage and role this plugin does not price, so it was "
    "not recorded in the spend ledger and this month's recorded spending is too low by "
    "its cost; the run went on."
)

# -- Structural values ---------------------------------------------------------

# The ledger's call kind for each council call record, by (stage, role).
CALL_KIND_BY_STAGE_ROLE = {
    (council.STAGE_ANSWERS, council.ROLE_MEMBER): costs.CALL_ANSWER,
    (council.STAGE_REVIEWS, council.ROLE_REVIEWER): costs.CALL_REVIEW,
    (council.STAGE_CHAIRMAN, council.ROLE_CHAIRMAN): costs.CALL_CHAIRMAN,
}
# The deadline and a cancel are checked on these stages' records only: once the
# chairman's call has started, the run is let finish.
STOP_CHECK_STAGES = (council.STAGE_ANSWERS, council.STAGE_REVIEWS)

STOP_DEADLINE = "deadline"
STOP_CANCEL = "cancel"
# A refusal for credit or a spent limit stops the run on any stage's record,
# the chairman's included: the next call could not be paid for either.
STOP_CREDIT = "credit"
# The sentence for each cause the client names.
CREDIT_STOP_SENTENCES = {
    openrouter.CAUSE_CREDITS: CREDIT_STOP_MESSAGE,
    openrouter.CAUSE_KEY_LIMIT: KEY_LIMIT_STOP_MESSAGE,
    openrouter.CAUSE_BUDGET: BUDGET_STOP_MESSAGE,
}


def _literal_bytes(*templates):
    """UTF-8 size of the fixed text of format templates (placeholders left out)."""
    total = 0
    for template in templates:
        for literal, _, _, _ in string.Formatter().parse(template):
            total += len(literal.encode("utf-8"))
    return total


def _plain_bytes(*texts):
    return sum(len(text.encode("utf-8")) for text in texts)


# The bytes each call kind's prompt adds to the rendering, from the public
# prompt constants. Text that depends on the answers is left to the estimate's
# answer_tokens.
PROMPT_OVERHEAD_BYTES = {
    costs.CALL_ANSWER: _literal_bytes(council.STAGE1_PROMPT),
    costs.CALL_REVIEW: _literal_bytes(council.STAGE2_PROMPT),
    costs.CALL_CHAIRMAN: _literal_bytes(council.STAGE3_PROMPT),
    costs.CALL_CHECKER_PASS: _plain_bytes(checker.CHECKER_SYSTEM_PROMPT,
                                          checker.CHECKER_PACKAGE_INTRO),
    costs.CALL_SECOND_LOOK: _plain_bytes(checker.SECOND_LOOK_SYSTEM_PROMPT,
                                         checker.CHECKER_PACKAGE_INTRO,
                                         checker.SECOND_LOOK_ANSWERS_HEADING),
}
# What the answer prompt adds with web search on: the paragraph and the blank
# line after it (council.build_stage1_prompt).
SEARCH_PROMPT_OVERHEAD_BYTES = _plain_bytes(council.WEB_SEARCH_INSTRUCTION, "\n\n")


def prompt_overhead_bytes(web_search):
    """The prompt overheads of the prompts sent: PROMPT_OVERHEAD_BYTES, with
    the search paragraph added to the answer's when `web_search` is true."""
    overheads = dict(PROMPT_OVERHEAD_BYTES)
    if web_search:
        overheads[costs.CALL_ANSWER] += SEARCH_PROMPT_OVERHEAD_BYTES
    return overheads


def web_search_of(cfg):
    """The search tool's settings for the stage 1 calls, or None when search is off."""
    if not cfg.web_search:
        return None
    return openrouter.WebSearch(
        engine=cfg.web_search_engine, max_uses=cfg.web_search_max_uses,
        max_results=cfg.web_search_max_results, max_characters=cfg.web_search_max_characters,
        max_sources=cfg.web_search_max_sources)


def search_allowance_of(cfg):
    """What the estimate counts for search, or None when search is off."""
    if not cfg.web_search:
        return None
    return costs.SearchAllowance(
        max_uses=cfg.web_search_max_uses, max_results=cfg.web_search_max_results,
        max_characters=cfg.web_search_max_characters,
        step_overhead_tokens=cfg.web_search_step_overhead_tokens,
        price_usd=cfg.web_search_price_usd)


def _search_count(council_record):
    """The stage 1 calls' searches summed, or None when any count is unknown."""
    total = 0
    for record in council_record.get("calls") or ():
        if record.get("stage") != council.STAGE_ANSWERS:
            continue
        count = record.get("web_searches")
        if isinstance(count, bool) or not isinstance(count, int) or count < 0:
            return None
        total += count
    return total


def _dropped_search_count(council_record):
    """How many stage 1 calls ran without search after the tool was refused."""
    return sum(1 for record in council_record.get("calls") or ()
               if record.get("stage") == council.STAGE_ANSWERS
               and record.get("web_search_dropped") is True)


class GateReturnError(Exception):
    """A gate call returned something that is neither True nor a non-empty string."""


class _RunStop(Exception):
    """Raised from the council's callables to stop the run at the deadline or a cancel."""


class _SendWatch(object):
    """The constructor's transport, noting whether a chat request was handed to it."""

    def __init__(self, transport):
        self._transport = transport
        self.sent = False

    def send(self, method, url, headers, body, timeout):
        self.sent = True
        return self._transport.send(method, url, headers, body, timeout)


@dataclasses.dataclass(frozen=True)
class _Run:
    """The working state of one run, replaced in one step while the lock is held."""

    session_id: str
    package: Any
    checker_state: Dict[str, Any]
    estimate: Any
    models: Any
    pass_limit: int
    paid_records: Tuple[Dict[str, Any], ...]
    last_pass_failed: bool
    executed: bool = False
    used_up: bool = False
    # The cause of a credit or limit refusal that stopped the run, or None.
    stopped: Any = None


class _Call(object):
    """What one tool call gathers: its sentences, progress and whether it spent."""

    def __init__(self, transport, is_cancelled, on_progress):
        self.watch = _SendWatch(transport)
        self.is_cancelled = is_cancelled
        self.on_progress = on_progress
        self.sentences = []
        self.done = 0
        self.total = 0
        self.saved_path = None
        self.run_id = None
        self.spent_unknown = False

    def add(self, *sentences):
        for sentence in sentences:
            if sentence and sentence not in self.sentences:
                self.sentences.append(sentence)

    @property
    def may_have_spent(self):
        return self.spent_unknown or self.watch.sent

    def cancelled(self):
        """Whether the call was cancelled; an error from the check counts as a cancel."""
        if self.is_cancelled is None:
            return False
        try:
            return bool(self.is_cancelled())
        except Exception:
            return True

    def outcome(self, status, first=(), parts=None):
        sentences = list(first)
        for sentence in self.sentences:
            if sentence not in sentences:
                sentences.append(sentence)
        return Outcome(status, tuple(sentences), dict(parts or {}))


def _refused(*sentences):
    return Outcome(OUTCOME_REFUSED, tuple(sentences), {})


def _fault_sentence(error_type, may_have_spent):
    return INTERNAL_FAULT_MESSAGE.format(
        error_type=error_type,
        spend=MAY_HAVE_SPENT_SENTENCE if may_have_spent else NOTHING_SPENT_SENTENCE)


def _plain_number(value):
    """A setting's number as plain decimal text: 600.0 as 600, 0.5 as 0.5."""
    text = format(decimal.Decimal(repr(value)), "f")
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return text


def _saved_settings(cfg):
    """Every setting that is not sensitive, as plain data; the key is never among them."""
    return {setting.key: getattr(cfg, setting.key)
            for setting in config.SETTINGS if not setting.sensitive}


def _pass_failed(record):
    return record["status"] != checker.STATUS_OK


class Orchestrator(object):
    """Holds every run of this process and runs one paid call at a time."""

    def __init__(self, cfg, *, transport, gate, clock, random_source, rng=None):
        self.config = cfg
        self.transport = transport
        self.gate = gate
        self.clock = clock
        self.random_source = random_source
        self.rng = random_source if rng is None else rng
        self._lock = threading.Lock()
        # Every run is held until the process ends, with no cap on their number.
        self._runs = {}

    # -- Entry points ---------------------------------------------------------

    def start(self, package_raw, session_id, *, is_cancelled=None, on_progress=None):
        return self._enter(self._start, (package_raw, session_id), is_cancelled, on_progress)

    def check(self, run_id, package_raw, dont_know=(), *, is_cancelled=None, on_progress=None):
        return self._enter(self._check, (run_id, package_raw, dont_know), is_cancelled,
                           on_progress)

    def run(self, run_id, *, is_cancelled=None, on_progress=None):
        return self._enter(self._run, (run_id,), is_cancelled, on_progress)

    def _enter(self, step, args, is_cancelled, on_progress):
        call = _Call(self.transport, is_cancelled, on_progress)
        try:
            cfg = self.config
            if not cfg.has_api_key:
                return _refused(API_KEY_UNSET_MESSAGE)
            if not self._lock.acquire(blocking=False):
                return _refused(BUSY_MESSAGE)
        except Exception as exc:
            return Outcome(OUTCOME_ERROR, (_fault_sentence(type(exc).__name__, False),), {})
        try:
            return step(cfg, call, *args)
        except Exception as exc:
            parts = {} if call.run_id is None else {"run_id": call.run_id}
            if call.saved_path is not None:
                parts["saved_path"] = call.saved_path
            return call.outcome(OUTCOME_ERROR,
                                (_fault_sentence(type(exc).__name__, call.may_have_spent),),
                                parts)
        finally:
            self._lock.release()

    # -- Start ----------------------------------------------------------------

    def _start(self, cfg, call, package_raw, session_id):
        if not isinstance(session_id, str):
            return _refused(WRONG_ARGUMENT_TYPE_MESSAGE.format(name="session_id"))
        try:
            pkg = package.validate_package(package_raw, staleness_days=cfg.staleness_days,
                                           now=self.clock(), runs_dir=cfg.runs_dir)
        except package.PackageError as exc:
            return _refused(str(exc))
        listing = openrouter.list_models(timeout=cfg.request_timeout_seconds,
                                         transport=self.transport)
        ids = config.check_model_ids(cfg, listing)
        if not ids.ok:
            return _refused(ids.message)
        effort = config.check_reasoning_effort(cfg, ids.models)
        if not effort.ok:
            return _refused(effort.message)
        pass_limit = cfg.checker_max_passes
        estimate = self._estimate(cfg, pkg, ids.models, pass_limit)
        limits = self._limits(cfg, estimate)
        if not limits.ok:
            return _refused(limits.message)
        run_id = None
        if cfg.save_runs:
            # Drawn before the folder check so the check's probe file can use it.
            run_id, _ = storage.new_run_id(self.clock(), self.random_source)
            folder = storage.check_runs_dir(cfg.runs_dir, run_id=run_id,
                                            random_source=self.random_source)
            if not folder.ok:
                return _refused(*folder.messages)
        if run_id is None:
            run_id, _ = storage.new_run_id(self.clock(), self.random_source)

        refusal = self._gate_call(call, "create_run_record", run_id, session_id, pass_limit)
        if refusal is not None:
            return refusal
        if call.cancelled():
            return _refused(CANCELLED_MESSAGE)
        refusal = self._gate_call(call, "record_pass", run_id)
        if refusal is not None:
            return refusal
        try:
            state = self._run_pass(cfg, call, pkg, None, (), pass_limit)
        except checker.CheckerError as exc:
            return _refused(str(exc))
        record = state["passes"][-1]
        call.total = 1
        self._ledger(cfg, call, record, estimate, costs.CALL_CHECKER_PASS, cfg.checker_model)
        run = _Run(session_id=session_id, package=pkg, checker_state=state, estimate=estimate,
                   models=ids.models, pass_limit=pass_limit, paid_records=(record,),
                   last_pass_failed=_pass_failed(record),
                   stopped=openrouter.limit_refusal(record.get("failure")))
        self._runs[run_id] = run
        call.run_id = run_id
        self._save(cfg, call, run_id, storage.PHASE_CHECKER, run)
        self._progress(call)
        return self._pass_outcome(call, run_id, run, record)

    # -- Check ----------------------------------------------------------------

    def _check(self, cfg, call, run_id, package_raw, dont_know):
        if not isinstance(run_id, str):
            return _refused(WRONG_ARGUMENT_TYPE_MESSAGE.format(name="run_id"))
        run = self._runs.get(run_id)
        if run is None:
            return _refused(RUN_NOT_HELD_MESSAGE)
        if run.stopped is not None:
            return _refused(RUN_STOPPED_MESSAGE)
        if run.used_up or run.executed:
            return _refused(RUN_USED_UP_MESSAGE)
        state = run.checker_state
        used = state["passes_used"]
        if used >= run.pass_limit:
            message = checker.LIMIT_REACHED_MESSAGE.format(used=used, limit=run.pass_limit)
            if dont_know:
                return _refused(message + " " + MARKS_NOT_RECORDED_MESSAGE)
            return _refused(message)
        problem = self._mark_problem(run, dont_know)
        if problem is not None:
            return _refused(problem)
        try:
            pkg = package.validate_package(package_raw, staleness_days=cfg.staleness_days,
                                           now=self.clock(), runs_dir=cfg.runs_dir)
        except package.PackageError as exc:
            return _refused(str(exc))
        estimate = self._estimate(cfg, pkg, run.models, run.pass_limit)
        limits = self._limits(cfg, estimate)
        if not limits.ok:
            return _refused(limits.message)
        if call.cancelled():
            return _refused(CANCELLED_MESSAGE)
        refusal = self._gate_call(call, "record_pass", run_id)
        if refusal is not None:
            return refusal
        try:
            new_state = self._run_pass(cfg, call, pkg, state, list(dont_know), run.pass_limit)
        except checker.CheckerError as exc:
            # The pass recorded with the gate stands; the stored state is unchanged.
            return _refused(str(exc))
        record = new_state["passes"][-1]
        call.total = 1
        self._ledger(cfg, call, record, estimate, costs.CALL_CHECKER_PASS, cfg.checker_model)
        run = dataclasses.replace(run, package=pkg, checker_state=new_state, estimate=estimate,
                                  paid_records=run.paid_records + (record,),
                                  last_pass_failed=_pass_failed(record),
                                  stopped=openrouter.limit_refusal(record.get("failure")))
        self._runs[run_id] = run
        call.run_id = run_id
        self._save(cfg, call, run_id, storage.PHASE_CHECKER, run)
        self._progress(call)
        return self._pass_outcome(call, run_id, run, record)

    @staticmethod
    def _mark_problem(run, dont_know):
        """The checker's own mark checks, decided before the pass is recorded with
        the gate, with a mark after a failed pass refused first."""
        if not isinstance(dont_know, (list, tuple)):
            return checker.DONT_KNOW_NOT_A_LIST_MESSAGE
        if not dont_know:
            return None
        if run.last_pass_failed:
            return MARK_AFTER_FAILED_PASS_MESSAGE
        passes = run.checker_state["passes"]
        gaps = passes[-1]["gaps"] if passes else []
        if not gaps:
            return checker.NO_PREVIOUS_GAPS_MESSAGE
        seen = set()
        # Rank by rank in list order, as the checker resolves them.
        for rank in dont_know:
            if type(rank) is not int or rank < checker.FIRST_RANK or rank > len(gaps):
                return checker.DONT_KNOW_BAD_RANK_MESSAGE.format(count=len(gaps))
            if rank in seen:
                return checker.DONT_KNOW_REPEATED_MESSAGE.format(rank=rank)
            seen.add(rank)
        return None

    # -- Run ------------------------------------------------------------------

    def _run(self, cfg, call, run_id):
        try:
            deadline_at = self.clock() + datetime.timedelta(seconds=cfg.run_deadline_seconds)
        except OverflowError:
            # A deadline past the last date a datetime can hold can never pass, so
            # the run has no deadline.
            deadline_at = None
        if not isinstance(run_id, str):
            return _refused(WRONG_ARGUMENT_TYPE_MESSAGE.format(name="run_id"))
        run = self._runs.get(run_id)
        if run is None:
            return _refused(RUN_NOT_HELD_MESSAGE)
        if run.stopped is not None:
            return _refused(RUN_STOPPED_MESSAGE)
        if run.used_up or run.executed:
            return _refused(RUN_USED_UP_MESSAGE)
        limits = self._limits(cfg, run.estimate)
        if not limits.ok:
            # Nothing is recorded, so a later council_run may try again.
            return _refused(limits.message)
        if call.cancelled():
            return _refused(CANCELLED_MESSAGE)
        refusal = self._gate_call(call, "record_execution", run_id)
        if refusal is not None:
            # The closed side: no council run for this id in this process.
            self._runs[run_id] = dataclasses.replace(run, used_up=True)
            return refusal
        run = dataclasses.replace(run, executed=True, used_up=True)
        self._runs[run_id] = run
        call.run_id = run_id
        self._save(cfg, call, run_id, storage.PHASE_COUNCIL_RUNNING, run)

        live = _Live(run, deadline_at)
        call.total = sum(1 for planned in run.estimate.calls
                         if planned.kind != costs.CALL_CHECKER_PASS)
        pkg = run.package
        try:
            record = council.run_council(
                pkg.rendering,
                council_models=cfg.council_models,
                chairman_model=cfg.chairman_model,
                min_answers=cfg.min_answers,
                api_key=cfg.openrouter_api_key,
                timeout=cfg.request_timeout_seconds,
                max_output_tokens=cfg.max_output_tokens,
                transport=call.watch,
                rng=self.rng,
                clock=self.clock,
                reasoning_effort=cfg.reasoning_effort,
                web_search=web_search_of(cfg),
                unresolved_gaps=run.checker_state["unresolved"],
                on_stage1_answers=lambda answers: self._on_stage1_answers(
                    cfg, call, live, run_id, answers),
                on_call_record=lambda record: self._on_call_record(
                    cfg, call, live, run_id, record),
            )
        except Exception as exc:
            # Any exception out of the council is a run with unknown spend.
            call.spent_unknown = True
            self._finish(cfg, call, run_id, live, None, None)
            parts = {"run_id": run_id}
            if call.saved_path is not None:
                parts["saved_path"] = call.saved_path
            return call.outcome(OUTCOME_ERROR, (_fault_sentence(type(exc).__name__, True),),
                                parts)

        if live.stop == STOP_CREDIT:
            # The saved stop reason is the sentence the user gets.
            record["stop_reason"] = CREDIT_STOP_SENTENCES[live.stop_cause]
        rating = None
        try:
            rating = confidence.compute_confidence(
                record, live.checker_state, [source.label for source in pkg.sources],
                high_agreement=cfg.confidence_high_agreement,
                medium_agreement=cfg.confidence_medium_agreement,
                ranking_consensus=cfg.confidence_ranking_consensus,
                ranking_min_voters=cfg.confidence_ranking_min_voters)
        except Exception as exc:
            call.add(STEP_FAULT_MESSAGE.format(step=STEP_CONFIDENCE,
                                               error_type=type(exc).__name__))
        total = self._finish(cfg, call, run_id, live, record, rating)
        return self._run_outcome(cfg, call, run_id, live, record, rating, total)

    def _finish(self, cfg, call, run_id, live, record, rating):
        """The run total, the save at `finished`, and the package text dropped."""
        council_records = live.council_records if record is None else record["calls"]
        records = live.run.paid_records + tuple(live.extra_records) + tuple(council_records)
        total = costs.run_total(records)
        run = dataclasses.replace(live.run, checker_state=live.checker_state,
                                  paid_records=records)
        self._save(cfg, call, run_id, storage.PHASE_FINISHED, run, council_record=record,
                   calls_received=live.council_records, rating=rating, total=total)
        self._runs[run_id] = dataclasses.replace(run, package=None)
        return total

    def _on_call_record(self, cfg, call, live, run_id, record):
        try:
            kind = CALL_KIND_BY_STAGE_ROLE.get((record.get("stage"), record.get("role")))
            if kind is None:
                call.add(UNKNOWN_CALL_KIND_MESSAGE)
            else:
                self._ledger(cfg, call, record, live.run.estimate, kind, record["model"])
            live.council_records.append(record)
            self._save(cfg, call, run_id, storage.PHASE_COUNCIL_RUNNING,
                       dataclasses.replace(live.run, checker_state=live.checker_state),
                       calls_received=live.council_records)
            self._progress(call)
        except Exception as exc:
            call.add(STEP_FAULT_MESSAGE.format(step=STEP_CALL_RECORD,
                                               error_type=type(exc).__name__))
        self._note_credit_stop(live, record)
        if live.stop == STOP_CREDIT or record.get("stage") in STOP_CHECK_STAGES:
            self._check_stop(call, live)

    def _on_stage1_answers(self, cfg, call, live, run_id, answers):
        self._check_stop(call, live)
        result = None
        try:
            result = checker.second_look(
                live.run.package.rendering,
                [(answer["label"], answer["text"]) for answer in answers],
                model=cfg.checker_model, api_key=cfg.openrouter_api_key,
                timeout=cfg.request_timeout_seconds, max_output_tokens=cfg.max_output_tokens,
                transport=call.watch, clock=self.clock,
                reasoning_effort=cfg.reasoning_effort)
            live.checker_state = checker.attach_second_look(live.checker_state, result)
        except Exception as exc:
            call.add(STEP_FAULT_MESSAGE.format(step=STEP_SECOND_LOOK,
                                               error_type=type(exc).__name__))
        if result is not None and result.get("status") != checker.STATUS_NOT_RUN:
            try:
                if result["status"] != checker.STATUS_OK:
                    call.add(SECOND_LOOK_FAILED_MESSAGE)
                self._ledger(cfg, call, result, live.run.estimate, costs.CALL_SECOND_LOOK,
                             cfg.checker_model)
                live.extra_records.append(result)
                self._save(cfg, call, run_id, storage.PHASE_COUNCIL_RUNNING,
                           dataclasses.replace(live.run, checker_state=live.checker_state),
                           calls_received=live.council_records)
                self._progress(call)
            except Exception as exc:
                call.add(STEP_FAULT_MESSAGE.format(step=STEP_SECOND_LOOK,
                                                   error_type=type(exc).__name__))
        if result is not None:
            self._note_credit_stop(live, result)
        # A deadline passed, or a credit refusal, during the second look starts
        # no stage 2 call.
        self._check_stop(call, live)

    @staticmethod
    def _note_credit_stop(live, record):
        cause = openrouter.limit_refusal(record.get("failure"))
        if cause is not None and live.stop is None:
            live.stop = STOP_CREDIT
            live.stop_cause = cause

    def _check_stop(self, call, live):
        if live.stop is None:
            if call.cancelled():
                live.stop = STOP_CANCEL
            # The run stops once the clock reads the deadline itself or any time after it.
            elif live.deadline_at is not None and self.clock() >= live.deadline_at:
                live.stop = STOP_DEADLINE
        if live.stop is not None:
            raise _RunStop(live.stop)

    # -- Shared steps -------------------------------------------------------------

    def _gate_call(self, call, name, *args):
        """None when the gate passed; otherwise the refusal or fault to return."""
        try:
            answer = getattr(self.gate, name)(*args)
        except Exception as exc:
            return Outcome(OUTCOME_ERROR,
                           (_fault_sentence(type(exc).__name__, call.may_have_spent),), {})
        if answer is True:
            return None
        if isinstance(answer, str) and answer:
            return Outcome(OUTCOME_REFUSED, (answer,), {})
        return Outcome(OUTCOME_ERROR,
                       (_fault_sentence(GateReturnError.__name__, call.may_have_spent),), {})

    def _estimate(self, cfg, pkg, models, pass_limit):
        return costs.estimate_run(
            # The checker's rendering is the larger of the two, so the
            # estimate never falls short for held-back sources.
            package_bytes=len(pkg.checker_rendering.encode("utf-8")),
            council_models=cfg.council_models,
            chairman_model=cfg.chairman_model,
            checker_model=cfg.checker_model,
            checker_max_passes=pass_limit,
            models=models,
            max_output_tokens=cfg.max_output_tokens,
            answer_tokens=cfg.estimate_answer_tokens,
            reasoning_multiplier=cfg.estimate_reasoning_multiplier,
            bytes_per_token=cfg.estimate_bytes_per_token,
            prompt_overhead_bytes=prompt_overhead_bytes(cfg.web_search),
            web_search=search_allowance_of(cfg),
        )

    def _limits(self, cfg, estimate):
        return costs.check_limits(estimate, per_run_limit_usd=cfg.per_run_limit_usd,
                                  monthly_limit_usd=cfg.monthly_limit_usd,
                                  ledger_path=cfg.ledger_path, clock=self.clock)

    def _run_pass(self, cfg, call, pkg, state, dont_know, pass_limit):
        return checker.run_pass(
            pkg.checker_rendering, state=state, dont_know=dont_know, model=cfg.checker_model,
            pass_limit=pass_limit, api_key=cfg.openrouter_api_key,
            timeout=cfg.request_timeout_seconds, max_output_tokens=cfg.max_output_tokens,
            transport=call.watch, clock=self.clock, reasoning_effort=cfg.reasoning_effort)

    def _ledger(self, cfg, call, record, estimate, kind, model):
        try:
            write = costs.append_call(cfg.ledger_path, record, estimate.cost_for(kind, model),
                                      self.clock, kind=kind, model=model)
        except Exception as exc:
            call.add(LEDGER_FAULT_MESSAGE.format(error_type=type(exc).__name__))
            return
        if not write.ok:
            call.add(write.message)

    def _save(self, cfg, call, run_id, phase, run, council_record=None, calls_received=(),
              rating=None, total=None):
        result = storage.save_run(
            runs_dir=cfg.runs_dir, save_runs=cfg.save_runs, run_id=run_id, phase=phase,
            now=self.clock(), random_source=self.random_source,
            settings=_saved_settings(cfg), package=run.package.to_saved(),
            checker=run.checker_state, estimate=run.estimate.as_dict(),
            council=council_record, calls_received=list(calls_received),
            confidence=rating, costs=None if total is None else total.as_dict(),
            secret=cfg.openrouter_api_key)
        call.add(*result.messages)
        if result.saved and result.path is not None:
            call.saved_path = result.path

    def _progress(self, call):
        call.done += 1
        if call.on_progress is None:
            return
        try:
            call.on_progress(call.done, call.total)
        except Exception as exc:
            call.add(STEP_FAULT_MESSAGE.format(step=STEP_PROGRESS,
                                               error_type=type(exc).__name__))

    # -- Results ----------------------------------------------------------------

    def _pass_outcome(self, call, run_id, run, record):
        state = run.checker_state
        summary = checker.pass_summary(state)
        total = costs.run_total(run.paid_records)
        estimate = run.estimate.as_dict()
        parts = {
            "run_id": run_id,
            "pass_number": record["pass"],
            "pass_status": record["status"],
            "checker_status": state["status"],
            "verdict": record["verdict"],
            "gaps": [dict(gap, number=number) for number, gap in enumerate(record["gaps"], 1)],
            "leading_language": list(record["leading_language"]),
            "dont_know": summary["dont_know"],
            "passes_used": state["passes_used"],
            "passes_allowed": run.pass_limit,
            "adjustments": [dataclasses.asdict(item) for item in run.package.adjustments],
            "estimate": {"total": estimate["total"], "total_at_cap": estimate["total_at_cap"],
                         "message": estimate["message"]},
            "cost": total.message,
        }
        if "open" in summary:
            parts["open"] = summary["open"]
        if call.saved_path is not None:
            parts["saved_path"] = call.saved_path
        if run.stopped is not None:
            stopped = {key: parts[key] for key in ("run_id", "cost", "saved_path") if key in parts}
            stopped["pass_reason"] = record["reason"]
            return call.outcome(OUTCOME_ERROR, (CREDIT_STOP_SENTENCES[run.stopped],), stopped)
        first = []
        if _pass_failed(record):
            first.append(PASS_FAILED_MESSAGE)
            parts["pass_reason"] = record["reason"]
        return call.outcome(OUTCOME_RESULT, first, parts)

    def _run_outcome(self, cfg, call, run_id, live, record, rating, total):
        parts = {
            "run_id": run_id,
            "status": record["status"],
            "dropped": [{"model": item["model"], "reason": item["reason"]}
                        for item in record["dropped"]],
            "cost": total.message,
        }
        if cfg.web_search:
            parts["web_searches"] = _search_count(record)
            parts["web_search_dropped"] = _dropped_search_count(record)
        if call.saved_path is not None:
            parts["saved_path"] = call.saved_path
        if record["status"] == council.STATUS_COMPLETE:
            parts["answer"] = record["answer"]
            if rating is not None:
                parts["confidence_label"] = rating["label"]
                parts["confidence_sentence"] = rating["sentence"]
            first = [CONDITIONAL_ANSWER_NOTE] if record["unresolved_gaps"] else []
            return call.outcome(OUTCOME_RESULT, first, parts)
        parts["stop_reason"] = record["stop_reason"]
        if live.stop == STOP_CREDIT:
            first = CREDIT_STOP_SENTENCES[live.stop_cause]
        elif live.stop == STOP_DEADLINE:
            first = DEADLINE_STOP_MESSAGE.format(
                seconds=_plain_number(cfg.run_deadline_seconds), done=call.done,
                total=call.total)
        elif live.stop == STOP_CANCEL:
            first = CANCEL_STOP_MESSAGE.format(done=call.done, total=call.total)
        else:
            first = RUN_NO_ANSWER_MESSAGE.format(status=record["status"])
        return call.outcome(OUTCOME_ERROR, (first,), parts)


class _Live(object):
    """What a council run gathers as its records arrive."""

    def __init__(self, run, deadline_at):
        self.run = run
        self.deadline_at = deadline_at
        self.checker_state = run.checker_state
        self.council_records = []
        self.extra_records = []
        self.stop = None
        self.stop_cause = None
