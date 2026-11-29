"""The confidence label for one council run.

    compute_confidence(run, checker_state, source_labels, *, high_agreement,
                       medium_agreement, ranking_consensus, ranking_min_voters)
        -> dict, JSON-ready; its "label" is high, medium, low or inconclusive

A pure function. It makes no call and reads no setting, file, clock or
environment: the thresholds arrive as arguments (the caller reads them
through backend/config.py, whose settings table is read here only for the
range each threshold must fall in), and the inputs are the plain data the
other modules produce:

- `run`: the run record from council.run_council (status, council_models,
  answers, reviews, chairman, conditional);
- `checker_state`: the checker's state (status, second_look);
- `source_labels`: the effective label of every source in the context package.

The rule. There is one scale, high above medium above low above
inconclusive. Each signal allows a highest label and the label is the lowest
of them:

- run: a run that did not complete with an answer allows only inconclusive;
- checker: unresolved (or a run given conditionally) allows medium: a gap
  still open makes the answer conditional, and every gap now reaches the
  user, small ones included; failed allows medium;
- chairman fields: unusable fields allow low, and then the agreement, the
  objection and the grounding are not read;
- agreement: the largest group's share of the answers received, at or above
  the high threshold allows high, at or above the medium threshold medium,
  below it low;
- objection: a standing objection allows low;
- members: a configured council model that did not answer allows medium;
- grounding: high needs the chairman's yes and at least one source labeled
  user-quoted or outside-source; otherwise medium;
- rankings: for each answer, the valid rankings by reviewers other than its
  author; the rankings agree when some answer has at least the minimum number
  of such rankings and the share of them that put it first is at or above the
  consensus threshold; a split or too few rankings allow medium;
- second look: anything but a completed look with no assumption split allows
  medium.

Then the chairman's lowering request, last and once: one step down the scale,
never below inconclusive. The request is a yes or no; any other field the
chairman entry carries is listed in the record and has no effect.

Every share is compared exactly: a threshold is read as the shortest decimal
that names its value (0.55 is exactly 55/100), so a share on the boundary is
never pushed to either side by binary rounding.

Malformed input never raises and never gives high: the signal it feeds
allows the label stated for its "unusable" case, and the record says why. A
threshold outside the range its setting allows is unusable in the same way.
Text from a model (the chairman's lower_reason) is kept in the record as data
and never read by the rule.
"""

import fractions
import math

from . import config

HIGH = "high"
MEDIUM = "medium"
LOW = "low"
INCONCLUSIVE = "inconclusive"
# One scale, highest first.
LABELS = (HIGH, MEDIUM, LOW, INCONCLUSIVE)
_RANK = {name: index for index, name in enumerate(LABELS)}

# The chairman's request moves the label this many places down the scale.
# Fixed by design, not a setting: the request is a yes or no.
CHAIRMAN_STEP = 1

# The setting behind each threshold argument. Its allowed range is read from
# the settings table at each call, so the bounds are written in one place.
THRESHOLD_SETTINGS = {
    "high_agreement": "confidence_high_agreement",
    "medium_agreement": "confidence_medium_agreement",
    "ranking_consensus": "confidence_ranking_consensus",
    "ranking_min_voters": "confidence_ranking_min_voters",
}

# Names of the inputs, as the modules that produce them write them.
RUN_COMPLETE = "complete"
RUN_STATUSES = (RUN_COMPLETE, "stopped_below_min_answers", "chairman_failed", "aborted")
CHECKER_SATISFIED = "satisfied"
CHECKER_UNRESOLVED = "unresolved"
CHECKER_FAILED = "failed"
CHECKER_STATUSES = (CHECKER_SATISFIED, CHECKER_UNRESOLVED, CHECKER_FAILED)
SECOND_LOOK_OK = "ok"
SECOND_LOOK_NOT_RUN = "not_run"
SECOND_LOOK_FAILED_STATUSES = ("call_failed", "malformed")
SECOND_LOOK_STATUSES = (SECOND_LOOK_OK,) + SECOND_LOOK_FAILED_STATUSES + (SECOND_LOOK_NOT_RUN,)
GROUNDING_LABELS = ("user-quoted", "outside-source")
SOURCE_LABELS = GROUNDING_LABELS + ("llm-generated", "undetermined")
FIELD_POSITIONS = "positions"
FIELD_LARGEST_GROUP = "largest_group"
FIELD_OBJECTION = "objection_stands"
FIELD_GROUNDED = "grounded_in_supplied_material"
FIELD_LOWER = "lower_label"
FIELD_LOWER_REASON = "lower_reason"
FIELD_NAMES = (FIELD_POSITIONS, FIELD_LARGEST_GROUP, FIELD_OBJECTION, FIELD_GROUNDED,
               FIELD_LOWER, FIELD_LOWER_REASON)

RECORD_KEYS = ("label", "label_before_chairman", "limited_by", "sentence",
               "thresholds", "signals", "chairman_step")
SIGNAL_NAMES = ("run", "checker", "chairman_fields", "agreement", "objection",
                "members", "grounding", "rankings", "second_look")

# One fixed sentence per signal, for the first signal that set the label.
SIGNAL_SENTENCES = {
    "run": "The run did not finish with an answer, so no confidence can be given.",
    "checker": "The context checker did not confirm that the context is complete.",
    "chairman_fields": "The chairman's counts could not be used, so agreement was not measured.",
    "agreement": "Not enough of the council's answers share the same bottom line.",
    "objection": "A substantive objection to the answer still stands.",
    "members": "Not every configured council model answered.",
    "grounding": "The key claims do not rest on supplied material that counts as grounding.",
    "rankings": "The council's rankings of each other's answers do not agree on a best answer.",
    "second_look": "The second look found the answers assuming different things, or it did not finish.",
}
ALL_SIGNALS_HIGH_SENTENCE = "Every signal allows the highest label."
CHAIRMAN_LOWERED_SENTENCE = (
    "The chairman lowered the label by one step; its reason is kept in the record as quoted text.")


# -- Small readers ---------------------------------------------------------


def _get(mapping, key):
    return mapping.get(key) if isinstance(mapping, dict) else None


def _is_int(value):
    return isinstance(value, int) and not isinstance(value, bool)


def _is_sequence(value):
    return isinstance(value, (list, tuple))


def _exact(value):
    """A number as an exact fraction, or None when it is not a finite number.
    A float is read as the shortest decimal that names it, which is the text
    a setting was written in."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    if isinstance(value, float):
        if not math.isfinite(value):
            return None
        return fractions.Fraction(repr(value))
    return fractions.Fraction(value)


def at_or_above(count, total, threshold):
    """Whether count / total is at or above `threshold`, compared exactly.
    False for a total that is not positive or a threshold that is not a finite
    number."""
    limit = _exact(threshold)
    if limit is None or not _is_int(count) or not _is_int(total) or total <= 0:
        return False
    return fractions.Fraction(count, total) >= limit


def _signal(allows, reason, **details):
    entry = {"allows": allows, "reason": reason}
    entry.update(details)
    return entry


def _lowest(labels):
    present = [name for name in labels if name is not None]
    return max(present, key=_RANK.__getitem__)


# -- Inputs ----------------------------------------------------------------


def _answer_models(run):
    """The authors of the answers in order, or None when they cannot be read."""
    answers = _get(run, "answers")
    if not _is_sequence(answers):
        return None
    authors, seen = [], set()
    for answer in answers:
        model = _get(answer, "model")
        if not isinstance(model, str) or model in seen:
            return None
        seen.add(model)
        authors.append(model)
    return authors


def _in_range(name, value):
    """Whether the exact `value` is inside the range the settings table gives
    the threshold `name` (minimum and maximum inclusive, above exclusive)."""
    key = THRESHOLD_SETTINGS[name]
    setting = next(item for item in config.SETTINGS if item.key == key)
    low, high, above = (None if bound is None else _exact(bound)
                        for bound in (setting.minimum, setting.maximum, setting.above))
    if low is not None and value < low:
        return False
    if high is not None and value > high:
        return False
    return above is None or value > above


def _thresholds(high, medium, consensus, min_voters):
    """The thresholds record, the agreement thresholds (or None) with the
    reason its signal gives when they cannot be used, and the same for the
    rankings."""
    given = (("high_agreement", high, _exact(high)),
             ("medium_agreement", medium, _exact(medium)),
             ("ranking_consensus", consensus, _exact(consensus)),
             ("ranking_min_voters", min_voters,
              fractions.Fraction(min_voters) if _is_int(min_voters) else None))
    problems, state = [], {}
    for name, _, exact in given:
        if exact is None:
            problems.append(name + "_unusable")
            state[name] = "threshold_unusable"
        elif not _in_range(name, exact):
            problems.append(name + "_out_of_range")
            state[name] = "threshold_out_of_range"

    def blocked(names):
        reasons = [state[name] for name in names if name in state]
        if "threshold_unusable" in reasons:
            return "threshold_unusable"
        return reasons[0] if reasons else None

    agreement_block = blocked(("high_agreement", "medium_agreement"))
    if agreement_block is None and _exact(high) < _exact(medium):
        problems.append("high_agreement_below_medium_agreement")
        agreement_block = "threshold_unusable"
    agreement = (high, medium) if agreement_block is None else None
    rankings_block = blocked(("ranking_consensus", "ranking_min_voters"))
    rankings = (consensus, min_voters) if rankings_block is None else None
    record = {name: (value if exact is not None else None) for name, value, exact in given}
    record["problems"] = problems
    return record, (agreement, agreement_block), (rankings, rankings_block)


# -- Signals ---------------------------------------------------------------


def _run_signal(run):
    status = _get(run, "status")
    if not isinstance(status, str) or status not in RUN_STATUSES:
        return _signal(INCONCLUSIVE, "run_unusable", status=None)
    if status != RUN_COMPLETE:
        return _signal(INCONCLUSIVE, "not_complete", status=status)
    return _signal(HIGH, "complete", status=status)


def _checker_signal(run, state):
    status = _get(state, "status")
    known = status if isinstance(status, str) and status in CHECKER_STATUSES else None
    conditional = _get(run, "conditional") is True
    if known == CHECKER_UNRESOLVED:
        allows, reason = MEDIUM, "unresolved"
    elif conditional:
        allows, reason = MEDIUM, "conditional_run"
    elif known == CHECKER_SATISFIED:
        allows, reason = HIGH, "satisfied"
    elif known == CHECKER_FAILED:
        allows, reason = MEDIUM, "failed"
    else:
        allows, reason = MEDIUM, "checker_unusable"
    return _signal(allows, reason, status=known, conditional_run=conditional)


def _fields_problem(chairman, fields, count):
    if not isinstance(chairman, dict):
        return "no_chairman_entry"
    if chairman.get("fields_valid") is not True or not isinstance(fields, dict):
        return "fields_marked_invalid"
    if count is None:
        return "answers_unusable"
    positions, largest = fields.get(FIELD_POSITIONS), fields.get(FIELD_LARGEST_GROUP)
    if not _is_int(positions) or not _is_int(largest):
        return "fields_wrong_type"
    if any(not isinstance(fields.get(key), bool) for key in (FIELD_OBJECTION, FIELD_GROUNDED, FIELD_LOWER)):
        return "fields_wrong_type"
    reason = fields.get(FIELD_LOWER_REASON)
    if fields[FIELD_LOWER] and not (isinstance(reason, str) and reason.strip()):
        return "lowering_without_reason"
    # p groups of N answers: the largest holds from N / p rounded up to N - p + 1.
    if not 1 <= positions <= count:
        return "fields_out_of_bounds"
    if not -(-count // positions) <= largest <= count - positions + 1:
        return "fields_out_of_bounds"
    return None


def _chairman(run, count):
    chairman = _get(run, "chairman")
    fields = _get(chairman, "fields")
    problem = _fields_problem(chairman, fields, count)
    requested = _get(fields, FIELD_LOWER)
    reason = _get(fields, FIELD_LOWER_REASON)
    ignored = sorted(key for key in fields if isinstance(key, str) and key not in FIELD_NAMES) \
        if isinstance(fields, dict) else []
    request = {
        "requested": requested if isinstance(requested, bool) else None,
        "reason": reason if isinstance(reason, str) else None,
        "ignored_fields": ignored,
    }
    if problem is not None:
        return _signal(LOW, "unusable", problem=problem), None, request
    return _signal(HIGH, "usable", problem=None), fields, request


def _agreement_signal(fields, count, agreement):
    thresholds, blocked = agreement
    if fields is None:
        return _signal(None, "not_read", largest_group=None, answers=count, positions=None,
                       share_numerator=None, share_denominator=None)
    largest = fields[FIELD_LARGEST_GROUP]
    # The share kept as two whole numbers, so the record stays exact.
    share = fractions.Fraction(largest, count)
    details = {"largest_group": largest, "answers": count, "positions": fields[FIELD_POSITIONS],
               "share_numerator": share.numerator, "share_denominator": share.denominator}
    if thresholds is None:
        return _signal(LOW, blocked, **details)
    high, medium = thresholds
    if at_or_above(largest, count, high):
        allows, reason = HIGH, "at_high_threshold"
    elif at_or_above(largest, count, medium):
        allows, reason = MEDIUM, "at_medium_threshold"
    else:
        allows, reason = LOW, "below_medium_threshold"
    return _signal(allows, reason, **details)


def _objection_signal(fields):
    if fields is None:
        return _signal(None, "not_read", stands=None)
    if fields[FIELD_OBJECTION]:
        return _signal(LOW, "objection_stands", stands=True)
    return _signal(HIGH, "no_objection", stands=False)


def _members_signal(run, authors):
    lineup = _get(run, "council_models")
    usable = _is_sequence(lineup) and len(lineup) > 0 \
        and all(isinstance(model, str) for model in lineup) and len(set(lineup)) == len(lineup)
    count = None if authors is None else len(authors)
    if not usable or authors is None:
        return _signal(MEDIUM, "lineup_unusable",
                       lineup_size=len(lineup) if usable else None, answers=count)
    if len(authors) == len(lineup) and set(authors) == set(lineup):
        return _signal(HIGH, "all_answered", lineup_size=len(lineup), answers=count)
    return _signal(MEDIUM, "member_missing", lineup_size=len(lineup), answers=count)


def _grounding_signal(fields, source_labels):
    counts = {name: 0 for name in SOURCE_LABELS}
    unknown = 0
    readable = _is_sequence(source_labels)
    if readable:
        for name in source_labels:
            if isinstance(name, str) and name in counts:
                counts[name] += 1
            else:
                unknown += 1
    counting = sum(counts[name] for name in GROUNDING_LABELS)
    says = None if fields is None else fields[FIELD_GROUNDED]
    details = {"chairman_says": says, "counting_sources": counting, "labels": counts,
               "unknown_labels": unknown, "override": says is True and counting == 0}
    if fields is None:
        return _signal(None, "not_read", **details)
    if not says:
        return _signal(MEDIUM, "chairman_says_not_grounded", **details)
    if counting == 0:
        return _signal(MEDIUM, "no_counting_source" if readable else "labels_unusable", **details)
    return _signal(HIGH, "grounded", **details)


def _usable_rankings(reviews, authors):
    """(reviewer, ranking) for each valid ranking that can be read, and the
    number of reviews left out (invalid, failed or malformed)."""
    if not _is_sequence(reviews):
        return [], 0
    known, used, seen, excluded = set(authors), [], set(), 0
    for item in reviews:
        reviewer = _get(item, "reviewer")
        ranking = _get(item, "ranking_models")
        readable = _get(item, "valid") is True and isinstance(reviewer, str) \
            and reviewer in known and reviewer not in seen and _is_sequence(ranking) \
            and len(ranking) > 0 and all(isinstance(m, str) and m in known and m != reviewer
                                         for m in ranking) \
            and len(set(ranking)) == len(ranking)
        if not readable:
            excluded += 1
            continue
        seen.add(reviewer)
        used.append((reviewer, list(ranking)))
    return used, excluded


def _rankings_signal(run, authors, rankings):
    rankings, blocked = rankings
    used, excluded = _usable_rankings(_get(run, "reviews"), authors or [])
    per_answer = []
    for model in authors or []:
        votes = [ranking for reviewer, ranking in used if reviewer != model and model in ranking]
        per_answer.append({"model": model, "voters": len(votes),
                           "first_places": sum(1 for ranking in votes if ranking[0] == model)})
    details = {"valid_used": len(used), "excluded": excluded, "per_answer": per_answer}
    if rankings is None:
        return _signal(MEDIUM, blocked, **details)
    consensus, min_voters = rankings
    eligible = [entry for entry in per_answer
                if entry["voters"] > 0 and entry["voters"] >= min_voters]
    if not eligible:
        return _signal(MEDIUM, "too_few", **details)
    if any(at_or_above(entry["first_places"], entry["voters"], consensus) for entry in eligible):
        return _signal(HIGH, "no_split", **details)
    return _signal(MEDIUM, "split", **details)


def _second_look_signal(state):
    look = _get(state, "second_look")
    if look is None:
        return _signal(MEDIUM, "not_run", status=None, splits=None)
    status = _get(look, "status")
    known = status if isinstance(status, str) and status in SECOND_LOOK_STATUSES else None
    if known == SECOND_LOOK_OK:
        splits = look.get("splits")
        if not _is_sequence(splits):
            return _signal(MEDIUM, "second_look_unusable", status=known, splits=None)
        if splits:
            return _signal(MEDIUM, "split_found", status=known, splits=len(splits))
        return _signal(HIGH, "no_split_found", status=known, splits=0)
    if known in SECOND_LOOK_FAILED_STATUSES:
        return _signal(MEDIUM, "look_failed", status=known, splits=None)
    if known == SECOND_LOOK_NOT_RUN:
        return _signal(MEDIUM, "not_run", status=known, splits=None)
    return _signal(MEDIUM, "second_look_unusable", status=None, splits=None)


# -- The rule --------------------------------------------------------------


def compute_confidence(run, checker_state, source_labels, *, high_agreement,
                       medium_agreement, ranking_consensus, ranking_min_voters):
    """The label and the record of how it was reached (see the module text)."""
    thresholds, agreement, rankings = _thresholds(
        high_agreement, medium_agreement, ranking_consensus, ranking_min_voters)
    authors = _answer_models(run)
    count = None if authors is None else len(authors)
    chairman_signal, fields, request = _chairman(run, count)

    signals = {
        "run": _run_signal(run),
        "checker": _checker_signal(run, checker_state),
        "chairman_fields": chairman_signal,
        "agreement": _agreement_signal(fields, count, agreement),
        "objection": _objection_signal(fields),
        "members": _members_signal(run, authors),
        "grounding": _grounding_signal(fields, source_labels),
        "rankings": _rankings_signal(run, authors, rankings),
        "second_look": _second_look_signal(checker_state),
    }
    before = _lowest(signal["allows"] for signal in signals.values())
    limited_by = [] if before == HIGH else \
        [name for name in SIGNAL_NAMES if signals[name]["allows"] == before]

    after = before
    if fields is None:
        outcome = "ignored_fields_unusable"
    elif not fields[FIELD_LOWER]:
        outcome = "not_requested"
    elif before == INCONCLUSIVE:
        outcome = "no_effect_at_floor"
    else:
        after = LABELS[min(_RANK[before] + CHAIRMAN_STEP, len(LABELS) - 1)]
        outcome = "lowered"

    if outcome == "lowered":
        sentence = CHAIRMAN_LOWERED_SENTENCE
    elif limited_by:
        sentence = SIGNAL_SENTENCES[limited_by[0]]
    else:
        sentence = ALL_SIGNALS_HIGH_SENTENCE

    step = {"requested": request["requested"], "reason": request["reason"],
            "outcome": outcome, "ignored_fields": request["ignored_fields"]}
    return {
        "label": after,
        "label_before_chairman": before,
        "limited_by": limited_by,
        "sentence": sentence,
        "thresholds": thresholds,
        "signals": signals,
        "chairman_step": step,
    }
