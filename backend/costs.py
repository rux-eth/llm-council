"""Cost controls: the run estimate, the two spending limits, the spend ledger
and the run total.

Plain functions over plain data. The limits, the estimate settings, the
output cap, the ledger path, the parsed model list, the configured model ids,
the package size, the prompt overhead and the clock are all arguments. This
module reads no settings, no environment variables and no clock of its own,
and it imports one function from the OpenRouter client (`refused_unpaid`, the
one place that knows which refusals cost nothing) and no other backend name.
It decides nothing about saving runs:
the ledger is written whether or not runs are saved.

    estimate_run(...)            -> Estimate     the expected cost of one run
    check_limits(estimate, ...)  -> LimitCheck   per-run limit, then monthly limit
    read_month_spend(path, clk)  -> MonthSpend   the ledger's UTC-month total
    append_call(path, rec, ...)  -> LedgerWrite  one ledger line per paid call
    run_total(records)           -> RunTotal     the sum of the reported costs

The estimate. Prompt tokens are the prompt's UTF-8 bytes divided by
`bytes_per_token`, rounded up to a whole token. Each call is expected to be
billed for `answer_tokens` times `reasoning_multiplier` output tokens (rounded
up), never more than the output cap; that expected figure is what the per-run
limit is compared with, and the figure with every call at the cap is reported
beside it. A run at the configured pass limit makes one answer and one review
per council model, one chairman call, `checker_max_passes` checker passes and
one second look by the checker. Later calls also read earlier output: a
review reads the other answers, the chairman reads every answer and review,
the second look reads every answer, each counted at the assumed answer
length (never above the cap). With web search (a SearchAllowance), each
answer call counts every search it is allowed, U: its prompt is billed again
at each of the U + 1 steps with the tool's overhead T, and each search
brings back up to R results of C characters, read by every later step, so
its prompt tokens are (U + 1) x (P + T) + ceil(R x C / bytes_per_token) x
U(U + 1)/2, where P is its prompt without search; it also adds U times the
engine's price per search, to the expected figure and to the figure at the
cap. A price tier in `pricing.overrides` applies to
a call whose prompt has at least its `min_prompt_tokens`. A price that is
missing, not a number, negative, NaN or infinite refuses the run with a
sentence naming the model, and so does a time-of-day price (an override with
`utc_start` and `utc_end`), which the estimate cannot price. The estimate is not a bound: longer answers,
longer prompts and retried context passes cost more; cached input and unused
passes cost less.

Money. Every sum and comparison is done in decimal arithmetic built from the
decimal text the price list carries and from the shortest decimal form of the
reported cost (exact for any cost written with up to 15 significant digits).
The decimal context has the largest precision the module allows and traps
inexact results, so no rounding can decide whether a run is refused: a
figure that cannot be kept exactly refuses the run instead. A figure equal
to a limit passes; only a figure above it refuses.

The ledger is JSON Lines, one line per paid call, holding a UTC timestamp,
the cost, whether that cost is an estimate, whether the call used the
user's own provider key (BYOK), and then the call's kind and the configured
model id it was sent to. It never holds the key, the question, model text,
a model name taken from a reply, or a path. A call whose cost was not reported is recorded at
its estimate and marked estimated, so the month's total is not undercounted.
A month is a UTC calendar month. A missing ledger counts as zero; one that
cannot be read or parsed, or cannot be opened for appending, refuses the run
before any paid call. Each line is written with one os.write on a descriptor
opened with O_APPEND, so appends from two processes do not interleave on a
local file system; there is no lock, so two runs starting at the same moment
can both pass the monthly check. A call still in flight when the server is
stopped is never recorded.
"""

import dataclasses
import datetime
import decimal
import fractions
import json
import math
import os
from typing import Any, Callable, Dict, Mapping, Optional, Sequence, Tuple

from .openrouter import refused_unpaid

# The one named assumption about units: OpenRouter reports usage.cost in
# credits, and one credit is taken to be one US dollar. No saved source states
# it; the key limit "in USD" and the dollar list prices imply it. A live run
# that compares usage.cost with tokens times list price checks it.
USD_PER_CREDIT = decimal.Decimal(1)

# Kinds of paid call in a run's plan.
CALL_ANSWER = "answer"
CALL_REVIEW = "review"
CALL_CHAIRMAN = "chairman"
CALL_CHECKER_PASS = "checker_pass"
CALL_SECOND_LOOK = "second_look"
CALL_KINDS = (CALL_ANSWER, CALL_REVIEW, CALL_CHAIRMAN, CALL_CHECKER_PASS, CALL_SECOND_LOOK)

# Why a run was refused.
REASON_PER_RUN_LIMIT = "per_run_limit"
REASON_MONTHLY_LIMIT = "monthly_limit"
REASON_PRICE_UNAVAILABLE = "price_unavailable"
REASON_LEDGER_UNREADABLE = "ledger_unreadable"
REASON_LEDGER_UNWRITABLE = "ledger_unwritable"

# The ledger file: owner read and write only, and any folder created for it
# owner-only, the same modes as saved runs.
LEDGER_FILE_MODE = 0o600
LEDGER_FOLDER_MODE = 0o700
LEDGER_OPEN_FLAGS = os.O_WRONLY | os.O_APPEND | os.O_CREAT
LEDGER_ENCODING = "utf-8"
LEDGER_TIME_FORMAT = "%Y-%m-%dT%H:%M:%SZ"
MONTH_FORMAT = "%Y-%m"
KEY_AT = "at"
KEY_COST = "cost"
KEY_ESTIMATED = "estimated"
KEY_BYOK = "byok"
# Written after the four keys above; the reader does not need them.
KEY_KIND = "kind"
KEY_MODEL = "model"
# The field of a call record that holds its failure (the client's dict form).
KEY_FAILURE = "failure"
# Said of a call OpenRouter refused before it reached a model.
REFUSED_CALL_RECORDED = ("Recorded a call that OpenRouter refused before it reached a model, "
                         "at $0, in the spend ledger.")
REFUSED_CALLS_NOTE = (" %d of them %s refused by OpenRouter before reaching a model and cost "
                      "nothing.")

# Price-list field names, from OpenRouter's public model list.
PRICING_FIELD = "pricing"
PROMPT_PRICE = "prompt"
COMPLETION_PRICE = "completion"
TIERS_FIELD = "overrides"
TIER_THRESHOLD = "min_prompt_tokens"
# A time-of-day price: an override that applies between two UTC times.
TIME_OF_DAY_START = "utc_start"
TIME_OF_DAY_END = "utc_end"
USAGE_FIELD = "usage"
BYOK_FIELD = "is_byok"

FIX_HINT = "in the plugin's settings for llm-council"


def _money_context():
    """Exact decimal arithmetic: the largest precision the decimal module
    allows, so sums and products of figures are never rounded, and a trap on
    any inexact result (only possible at the module's exponent limits), so a
    figure is raised about instead of rounded."""
    return decimal.Context(prec=decimal.MAX_PREC,
                           traps=[decimal.InvalidOperation, decimal.DivisionByZero,
                                  decimal.Overflow, decimal.Inexact])


# -- Results ---------------------------------------------------------------


def _plain(value):
    """Decimal text without exponent or trailing zeros: 0.10625, 2, 0.3."""
    text = format(value, "f")
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return text


def _usd(value):
    return "$" + _plain(value)


def _jsonable(value):
    if isinstance(value, decimal.Decimal):
        return _plain(value)
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return value.as_dict()
    if isinstance(value, dict):
        return {key: _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    return value


class _AsDict(object):
    def as_dict(self):
        """JSON-ready form: money as decimal text, unknown as None."""
        return {field.name: _jsonable(getattr(self, field.name))
                for field in dataclasses.fields(self)}


@dataclasses.dataclass(frozen=True)
class Refusal(_AsDict):
    """Why a run may not start. `message` is full sentences for the reader;
    `figures` holds the numbers it quotes."""

    reason: str
    message: str
    figures: Dict[str, Any]


@dataclasses.dataclass(frozen=True)
class CallEstimate(_AsDict):
    """One planned paid call, in dollars. `searches` is the most web
    searches it may make and `search_fee` their price, inside both costs."""

    kind: str
    model: str
    prompt_tokens: int
    output_tokens: int
    output_tokens_at_cap: int
    cost: decimal.Decimal
    cost_at_cap: decimal.Decimal
    searches: int = 0
    search_fee: decimal.Decimal = decimal.Decimal(0)


@dataclasses.dataclass(frozen=True)
class SearchAllowance(object):
    """What one answer call may search, for the estimate: the most
    searches (U), results per search (R), characters per result (C), the
    prompt tokens the tool adds at each step (T) and the price per search in
    US dollars."""

    max_uses: int
    max_results: int
    max_characters: int
    step_overhead_tokens: int
    price_usd: Any


@dataclasses.dataclass(frozen=True)
class Estimate(_AsDict):
    """The run's expected cost (`total`) and its cost with every call at the
    output cap (`total_at_cap`). On a refusal both are None and `refusal`
    says why."""

    ok: bool
    total: Optional[decimal.Decimal]
    total_at_cap: Optional[decimal.Decimal]
    paid_calls: int
    calls: Tuple[CallEstimate, ...]
    refusal: Optional[Refusal]
    message: str
    # The web searches counted, and their price, inside both totals.
    searches: int = 0
    search_fee: decimal.Decimal = decimal.Decimal(0)

    def cost_for(self, kind, model):
        """The expected cost of one planned call of `kind` by `model`, the
        figure recorded in the ledger when that call's cost is not reported."""
        for call in self.calls:
            if call.kind == kind and call.model == model:
                return call.cost
        raise ValueError("No %s call by %s is planned in this estimate." % (kind, model))


@dataclasses.dataclass(frozen=True)
class MonthSpend(_AsDict):
    """The ledger's total for one UTC calendar month ("YYYY-MM")."""

    ok: bool
    month: str
    total: Optional[decimal.Decimal]
    entries: int
    estimated_entries: int
    byok_entries: int
    refusal: Optional[Refusal]
    message: str


@dataclasses.dataclass(frozen=True)
class LimitCheck(_AsDict):
    ok: bool
    refusal: Optional[Refusal]
    estimate: Estimate
    month_spend: Optional[MonthSpend]
    message: str


@dataclasses.dataclass(frozen=True)
class LedgerWrite(_AsDict):
    """One append. A failed write is reported here, never raised, because
    the call it records has already been paid for."""

    ok: bool
    cost: decimal.Decimal
    estimated: bool
    byok: bool
    message: str


@dataclasses.dataclass(frozen=True)
class RunTotal(_AsDict):
    """The sum of the reported costs. `known_cost` is None when no call
    reported a cost; calls without a reported cost are counted in
    `unknown_calls`, never added as 0."""

    calls: int
    known_cost: Optional[decimal.Decimal]
    unknown_calls: int
    byok_calls: int
    message: str


# -- Reading numbers -------------------------------------------------------


def _exact_number(value):
    """A finite int, float or Decimal as an exact Fraction, or None."""
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return fractions.Fraction(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            return None
        return fractions.Fraction(decimal.Decimal(repr(value)))
    if isinstance(value, decimal.Decimal):
        if not value.is_finite():
            return None
        return fractions.Fraction(value)
    return None


def _money(value):
    """A listed price or a reported cost as a finite, non-negative Decimal,
    or None when it is unusable. Text is read as written; a float by its
    shortest decimal form."""
    if isinstance(value, bool):
        return None
    try:
        if isinstance(value, str):
            number = _money_context().create_decimal(value.strip())
        elif isinstance(value, int):
            number = decimal.Decimal(value)
        elif isinstance(value, float):
            if not math.isfinite(value):
                return None
            number = decimal.Decimal(repr(value))
        elif isinstance(value, decimal.Decimal):
            number = value
        else:
            return None
    except decimal.DecimalException:
        return None
    if not number.is_finite() or number < 0:
        return None
    limits = _money_context()
    if number and not limits.Emin <= number.adjusted() <= limits.Emax:
        return None
    return number


def _whole(value, name, minimum):
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError("%s must be a whole number of at least %d." % (name, minimum))
    return value


def _positive(value, name):
    exact = _exact_number(value)
    if exact is None or exact <= 0:
        raise ValueError("%s must be a finite number greater than 0." % name)
    return exact


def _limit(value, name):
    exact = _exact_number(value)
    if exact is None or exact <= 0:
        raise ValueError("%s must be a finite number greater than 0." % name)
    if isinstance(value, float):
        return decimal.Decimal(repr(value))
    return decimal.Decimal(value)


def _utc_now(clock):
    value = clock()
    if not isinstance(value, datetime.datetime) or value.utcoffset() is None:
        raise ValueError("The clock must return a datetime with a time zone.")
    return value.astimezone(datetime.timezone.utc)


# -- Prices ----------------------------------------------------------------


LISTED_PRICE_ADVICE = "Choose a model with a listed price"
UNREADABLE_TIER = ("has a price tier in OpenRouter's public model list that cannot be read",
                   LISTED_PRICE_ADVICE)
TIME_OF_DAY_PRICE = ("has a time-of-day price in OpenRouter's public model list (a price that "
                     "changes with the hour), which this version cannot estimate",
                     "Choose another model")


def _is_time_of_day(tier):
    return (TIER_THRESHOLD not in tier and TIME_OF_DAY_START in tier
            and TIME_OF_DAY_END in tier)


def _tiers(pricing):
    """([(min_prompt_tokens, prompt, completion)], None), or (None, problem)
    where problem is UNREADABLE_TIER or TIME_OF_DAY_PRICE."""
    raw = pricing.get(TIERS_FIELD)
    if raw is None:
        return [], None
    if not isinstance(raw, list):
        return None, UNREADABLE_TIER
    if any(isinstance(tier, Mapping) and _is_time_of_day(tier) for tier in raw):
        return None, TIME_OF_DAY_PRICE
    tiers = []
    for tier in raw:
        if not isinstance(tier, Mapping):
            return None, UNREADABLE_TIER
        threshold = tier.get(TIER_THRESHOLD)
        if isinstance(threshold, bool) or not isinstance(threshold, int) or threshold < 0:
            return None, UNREADABLE_TIER
        prompt, completion = _money(tier.get(PROMPT_PRICE)), _money(tier.get(COMPLETION_PRICE))
        if prompt is None or completion is None:
            return None, UNREADABLE_TIER
        tiers.append((threshold, prompt, completion))
    return tiers, None


def _prices(models, model_id):
    """((prompt, completion), tiers) for `model_id`, or (None, (problem, advice))."""
    listed = LISTED_PRICE_ADVICE
    entry = None
    for candidate in models:
        if isinstance(candidate, Mapping) and candidate.get("id") == model_id:
            entry = candidate
            break
    if entry is None:
        return None, ("is not in the model list the estimate was given", listed)
    pricing = entry.get(PRICING_FIELD)
    if not isinstance(pricing, Mapping):
        return None, ("has no prices in OpenRouter's public model list", listed)
    prompt, completion = _money(pricing.get(PROMPT_PRICE)), _money(pricing.get(COMPLETION_PRICE))
    if prompt is None:
        return None, ("has no usable prompt price in OpenRouter's public model list (it is "
                      "missing, not a number, or negative)", listed)
    if completion is None:
        return None, ("has no usable completion price in OpenRouter's public model list (it "
                      "is missing, not a number, or negative)", listed)
    tiers, problem = _tiers(pricing)
    if tiers is None:
        return None, problem
    return ((prompt, completion), tiers), None


def _price_for(prices, prompt_tokens):
    """The base price, or the tier with the highest threshold the prompt reaches."""
    base, tiers = prices
    chosen, best = base, None
    for threshold, prompt, completion in tiers:
        if prompt_tokens >= threshold and (best is None or threshold > best):
            chosen, best = (prompt, completion), threshold
    return chosen


def _price_refusal(model, settings, problem, advice=LISTED_PRICE_ADVICE):
    message = ("The model id %s (in %s) %s, so the run's cost cannot be estimated and the "
               "run was not started. %s %s."
               % (model, " and ".join(settings), problem, advice, FIX_HINT))
    return Refusal(REASON_PRICE_UNAVAILABLE, message, {"model": model})


# -- The estimate ----------------------------------------------------------


def _model_settings(council_models, chairman_model, checker_model):
    sources = {}
    for model, key in ([(m, "council_models") for m in council_models]
                       + [(chairman_model, "chairman_model"), (checker_model, "checker_model")]):
        names = sources.setdefault(model, [])
        if key not in names:
            names.append(key)
    return sources


def _overheads(prompt_overhead_bytes):
    overheads = {kind: 0 for kind in CALL_KINDS}
    if prompt_overhead_bytes is None:
        return overheads
    if not isinstance(prompt_overhead_bytes, Mapping):
        raise ValueError("prompt_overhead_bytes must map call kinds to byte counts.")
    for kind, size in prompt_overhead_bytes.items():
        if kind not in overheads:
            raise ValueError("prompt_overhead_bytes names an unknown call kind %r; use one of %s."
                             % (kind, ", ".join(CALL_KINDS)))
        overheads[kind] = _whole(size, "Each prompt overhead", 0)
    return overheads


def _search_terms(web_search, bytes_per_token):
    """(U, T, the tokens one search brings back, the price per search), or
    None for no search. Invalid values raise ValueError."""
    if web_search is None:
        return None
    if not isinstance(web_search, SearchAllowance):
        raise ValueError("web_search must be None or a SearchAllowance.")
    uses = _whole(web_search.max_uses, "web_search.max_uses", 1)
    results = _whole(web_search.max_results, "web_search.max_results", 1)
    characters = _whole(web_search.max_characters, "web_search.max_characters", 1)
    overhead = _whole(web_search.step_overhead_tokens, "web_search.step_overhead_tokens", 0)
    price = web_search.price_usd
    if isinstance(price, str) or _money(price) is None:
        raise ValueError("web_search.price_usd must be a finite number of at least 0.")
    returned = math.ceil(fractions.Fraction(results * characters) / bytes_per_token)
    return uses, overhead, returned, _money(price)


def _searched_prompt(prompt_tokens, terms):
    """(U + 1) x (P + T) + returned x U(U + 1)/2."""
    uses, overhead, returned, _ = terms
    return (uses + 1) * (prompt_tokens + overhead) + returned * uses * (uses + 1) // 2


def _plan(council_models, chairman_model, checker_model, checker_max_passes,
          package_bytes, overheads, bytes_per_token, forwarded):
    """[(kind, model, prompt tokens)] in call order."""

    def tokens(kind):
        return math.ceil(fractions.Fraction(package_bytes + overheads[kind]) / bytes_per_token)

    size = len(council_models)
    answers_read = size * forwarded
    plan = [(CALL_ANSWER, model, tokens(CALL_ANSWER)) for model in council_models]
    plan += [(CALL_REVIEW, model, tokens(CALL_REVIEW) + (size - 1) * forwarded)
             for model in council_models]
    plan.append((CALL_CHAIRMAN, chairman_model,
                 tokens(CALL_CHAIRMAN) + answers_read + size * forwarded))
    plan += [(CALL_CHECKER_PASS, checker_model, tokens(CALL_CHECKER_PASS))
             for _ in range(checker_max_passes)]
    plan.append((CALL_SECOND_LOOK, checker_model, tokens(CALL_SECOND_LOOK) + answers_read))
    return plan


def estimate_run(*, package_bytes, council_models, chairman_model, checker_model,
                 checker_max_passes, models, max_output_tokens, answer_tokens,
                 reasoning_multiplier, bytes_per_token, prompt_overhead_bytes=None,
                 web_search=None):
    """Estimate one run at the configured pass limit.

    `package_bytes` is the UTF-8 size of the package's rendering; `models` is
    the parsed public model list (the list the model-id check hands back);
    `prompt_overhead_bytes` optionally maps a call kind (CALL_KINDS) to the
    bytes its prompt adds to the rendering, none when not given;
    `web_search` is a SearchAllowance for the answer calls, or None for no
    search. Makes no call. Invalid arguments raise ValueError; an unusable
    price is a refusal value.
    """
    package_bytes = _whole(package_bytes, "package_bytes", 0)
    passes = _whole(checker_max_passes, "checker_max_passes", 1)
    cap = _whole(max_output_tokens, "max_output_tokens", 1)
    answer = _whole(answer_tokens, "answer_tokens", 1)
    multiplier = _positive(reasoning_multiplier, "reasoning_multiplier")
    per_token = _positive(bytes_per_token, "bytes_per_token")
    council_models = tuple(council_models)
    if not council_models or not all(isinstance(m, str) for m in council_models + (
            chairman_model, checker_model)):
        raise ValueError("The council, chairman and checker model ids must be strings, "
                         "with at least one council model.")
    if isinstance(models, (str, bytes)) or not isinstance(models, Sequence):
        raise ValueError("models must be the parsed model list.")
    overheads = _overheads(prompt_overhead_bytes)
    terms = _search_terms(web_search, per_token)

    forwarded = min(answer, cap)
    expected_output = min(math.ceil(answer * multiplier), cap)
    plan = _plan(council_models, chairman_model, checker_model, passes, package_bytes,
                 overheads, per_token, forwarded)
    if terms is not None:
        plan = [(kind, model, _searched_prompt(tokens, terms) if kind == CALL_ANSWER else tokens)
                for kind, model, tokens in plan]
    settings = _model_settings(council_models, chairman_model, checker_model)

    def refused(refusal):
        return Estimate(ok=False, total=None, total_at_cap=None, paid_calls=len(plan),
                        calls=(), refusal=refusal, message=refusal.message)

    prices = {}
    for _, model, _ in plan:
        if model not in prices:
            found, problem = _prices(models, model)
            if found is None:
                return refused(_price_refusal(model, settings[model], *problem))
            prices[model] = found

    calls = []
    total = total_at_cap = fees = decimal.Decimal(0)
    searches = 0
    for kind, model, prompt_tokens in plan:
        prompt_price, completion_price = _price_for(prices[model], prompt_tokens)
        uses = terms[0] if terms is not None and kind == CALL_ANSWER else 0
        try:
            with decimal.localcontext(_money_context()):
                fee = uses * terms[3] if uses else decimal.Decimal(0)
                input_cost = prompt_tokens * prompt_price + fee
                cost = input_cost + expected_output * completion_price
                cost_at_cap = input_cost + cap * completion_price
                total += cost
                total_at_cap += cost_at_cap
                fees += fee
        except decimal.DecimalException:
            return refused(_price_refusal(
                model, settings[model],
                "has a listed price too large or too finely divided to be added up exactly"))
        searches += uses
        calls.append(CallEstimate(kind, model, prompt_tokens, expected_output, cap,
                                  cost, cost_at_cap, uses, fee))

    message = ("This run is estimated at %s for %d paid calls, and at %s if every call used "
               "its full output cap of %d tokens. The estimate is a guess from the context's "
               "size and the estimate settings, so the actual cost can be higher or lower."
               % (_usd(total), len(calls), _usd(total_at_cap), cap))
    if terms is not None:
        message += (" It counts up to %d web searches, at %s each, %s in all."
                    % (searches, _usd(terms[3]), _usd(fees)))
    return Estimate(ok=True, total=total, total_at_cap=total_at_cap, paid_calls=len(calls),
                    calls=tuple(calls), refusal=None, message=message, searches=searches,
                    search_fee=fees)


# -- The ledger ------------------------------------------------------------


def _reason(exc):
    return exc.strerror or type(exc).__name__


def _unreadable(path, problem):
    message = ("The spend ledger at %s could not be read: %s. This month's spending is "
               "unknown, so the run was not started. Repair or remove that line by hand, or "
               "set ledger_path to another file %s (a new file starts the month's count at "
               "zero)." % (path, problem, FIX_HINT))
    return Refusal(REASON_LEDGER_UNREADABLE, message, {"ledger_path": path})


def _reject_constant(name):
    raise ValueError("%s is not a cost" % name)


class _RepeatedKey(ValueError):
    pass


def _unique_keys(pairs):
    """A JSON object as a dict, refusing a key written more than once (JSON
    would otherwise keep the last value without a word)."""
    data = {}
    for key, value in pairs:
        if key in data:
            raise _RepeatedKey(key)
        data[key] = value
    return data


def _entry(raw):
    """(at, cost, estimated, byok) from one line, or a problem phrase.
    Keys other than the four are accepted and ignored."""
    try:
        text = raw.decode(LEDGER_ENCODING)
    except UnicodeDecodeError:
        return None, "is not UTF-8 text"
    try:
        data = json.loads(text, parse_float=decimal.Decimal, parse_int=decimal.Decimal,
                          parse_constant=_reject_constant, object_pairs_hook=_unique_keys)
    except RecursionError:
        return None, "is nested too deeply to read"
    except _RepeatedKey:
        return None, "is not a valid ledger entry (it has a key written more than once)"
    except ValueError:
        return None, "is not a valid ledger entry (not JSON)"
    if not isinstance(data, dict):
        return None, "is not a valid ledger entry (not a JSON object)"
    at, cost = data.get(KEY_AT), data.get(KEY_COST)
    estimated, byok = data.get(KEY_ESTIMATED), data.get(KEY_BYOK)
    if not isinstance(at, str):
        return None, "has no timestamp"
    try:
        moment = datetime.datetime.strptime(at, LEDGER_TIME_FORMAT)
    except ValueError:
        return None, "has a timestamp that is not in the form YYYY-MM-DDTHH:MM:SSZ"
    if not isinstance(cost, decimal.Decimal) or not cost.is_finite() or cost < 0:
        return None, "has no cost written as a non-negative number"
    if not isinstance(estimated, bool) or not isinstance(byok, bool):
        return None, "is missing its estimated or byok mark (true or false)"
    return (moment, cost, estimated, byok), None


def read_month_spend(ledger_path, clock):
    """Total the ledger's entries in the current UTC calendar month.
    A missing ledger counts as zero. Reads only; creates nothing."""
    now = _utc_now(clock)
    month = now.strftime(MONTH_FORMAT)

    def failed(refusal):
        return MonthSpend(ok=False, month=month, total=None, entries=0, estimated_entries=0,
                          byok_entries=0, refusal=refusal, message=refusal.message)

    try:
        with open(ledger_path, "rb") as handle:
            data = handle.read()
    except (FileNotFoundError, NotADirectoryError):
        data = b""
    except OSError as exc:
        return failed(_unreadable(ledger_path, "the file could not be opened (%s)"
                                  % _reason(exc)))

    total = decimal.Decimal(0)
    entries = estimated_entries = byok_entries = 0
    for number, raw in enumerate(data.split(b"\n"), 1):
        if not raw.strip():
            continue
        parsed, problem = _entry(raw)
        if parsed is None:
            return failed(_unreadable(ledger_path, "line %d %s" % (number, problem)))
        moment, cost, estimated, byok = parsed
        if (moment.year, moment.month) != (now.year, now.month):
            continue
        try:
            with decimal.localcontext(_money_context()):
                total += cost
        except decimal.DecimalException:
            return failed(_unreadable(ledger_path, "line %d has a cost that cannot be added "
                                                   "up exactly" % number))
        entries += 1
        estimated_entries += estimated
        byok_entries += byok
    message = ("The spend ledger records %s over %d paid calls in the UTC month %s."
               % (_usd(total), entries, month))
    if estimated_entries == 1:
        message += (" 1 of these calls is counted at its estimate because its cost was not "
                    "reported.")
    elif estimated_entries:
        message += (" %d of these calls are counted at their estimates because their cost was "
                    "not reported." % estimated_entries)
    return MonthSpend(ok=True, month=month, total=total, entries=entries,
                      estimated_entries=estimated_entries, byok_entries=byok_entries,
                      refusal=None, message=message)


def _make_folders(folder):
    """Create every missing folder on the way to `folder`, each owner-only."""
    missing = []
    current = folder
    while current and not os.path.isdir(current):
        missing.append(current)
        parent = os.path.dirname(current)
        if parent == current:
            break
        current = parent
    for path in reversed(missing):
        try:
            os.mkdir(path, LEDGER_FOLDER_MODE)
        except FileExistsError:
            if not os.path.isdir(path):
                raise


def _open_for_append(ledger_path):
    if not os.path.isabs(ledger_path):
        raise ValueError("The ledger path must be absolute.")
    _make_folders(os.path.dirname(ledger_path))
    return os.open(ledger_path, LEDGER_OPEN_FLAGS, LEDGER_FILE_MODE)


def _probe(ledger_path):
    """None when the ledger can be opened for appending, else the reason."""
    try:
        os.close(_open_for_append(ledger_path))
    except OSError as exc:
        return _reason(exc)
    return None


def _reported_cost(value):
    """usage.cost in dollars, or None when unknown. The cost is a JSON number;
    text in its place is not trusted, as the OpenRouter client does not."""
    if isinstance(value, str):
        return None
    cost = _money(value)
    if cost is None:
        return None
    with decimal.localcontext(_money_context()):
        try:
            return cost * USD_PER_CREDIT
        except decimal.DecimalException:
            return None


def _is_byok(call_record):
    usage = call_record.get(USAGE_FIELD)
    return isinstance(usage, Mapping) and usage.get(BYOK_FIELD) is True


def append_call(ledger_path, call_record, estimated_cost, clock, *, kind, model):
    """Append one line for one paid call, as soon as its record is held.

    `call_record` is a call record (a mapping with "cost" and "usage", as the
    council and checker modules and ChatResult.as_dict() produce). When its
    cost is unknown, `estimated_cost` (the call's planned cost, from
    Estimate.cost_for) is recorded instead and marked estimated. `kind` (one
    of CALL_KINDS) and `model` (the configured id the call was sent to, never
    a model name from the reply) are written after the four keys the reader
    uses.
    """
    if kind not in CALL_KINDS:
        raise ValueError("The call kind must be one of %s." % ", ".join(CALL_KINDS))
    if not isinstance(model, str) or not model:
        raise ValueError("The model must be the id the call was sent to, as text.")
    now = _utc_now(clock)
    unpaid = refused_unpaid(call_record.get(KEY_FAILURE))
    cost = decimal.Decimal(0) if unpaid else _reported_cost(call_record.get(KEY_COST))
    estimated = cost is None
    if estimated:
        cost = _money(estimated_cost)
        if cost is None:
            raise ValueError("A call with no reported cost needs its estimated cost.")
    byok = _is_byok(call_record)
    line = '{"%s": %s, "%s": %s, "%s": %s, "%s": %s, "%s": %s, "%s": %s}\n' % (
        KEY_AT, json.dumps(now.strftime(LEDGER_TIME_FORMAT)), KEY_COST, _plain(cost),
        KEY_ESTIMATED, json.dumps(estimated), KEY_BYOK, json.dumps(byok),
        KEY_KIND, json.dumps(kind), KEY_MODEL, json.dumps(model))
    data = line.encode(LEDGER_ENCODING)
    problem = None
    try:
        handle = _open_for_append(ledger_path)
        try:
            written = os.write(handle, data)
        finally:
            os.close(handle)
        if written != len(data):
            problem = "only part of the line was written"
    except OSError as exc:
        problem = _reason(exc)
    if problem is not None:
        message = ("The spend ledger at %s could not be written (%s), so a paid call costing "
                   "%s was not recorded and this month's recorded spending is too low by that "
                   "amount. Make the ledger file and its folder writable, or set ledger_path "
                   "to a writable file %s." % (ledger_path, problem, _usd(cost), FIX_HINT))
        return LedgerWrite(ok=False, cost=cost, estimated=estimated, byok=byok, message=message)
    if unpaid:
        message = REFUSED_CALL_RECORDED
    else:
        message = "Recorded a paid call of %s%s in the spend ledger." % (
            _usd(cost), " (an estimate: the cost was not reported)" if estimated else "")
    return LedgerWrite(ok=True, cost=cost, estimated=estimated, byok=byok, message=message)


# -- The limits ------------------------------------------------------------


def check_limits(estimate, *, per_run_limit_usd, monthly_limit_usd, ledger_path, clock):
    """The pre-spend checks, in order: a usable estimate; the per-run limit;
    a readable ledger (a missing one counts as zero); the monthly limit; a
    ledger that can be appended to (created if missing, with its folder). A
    run refused by a limit creates nothing. A figure equal to a limit passes."""
    per_run = _limit(per_run_limit_usd, "per_run_limit_usd")
    monthly = _limit(monthly_limit_usd, "monthly_limit_usd")

    def refused(refusal, spend=None):
        return LimitCheck(ok=False, refusal=refusal, estimate=estimate, month_spend=spend,
                          message=refusal.message)

    if not estimate.ok:
        return refused(estimate.refusal)
    if estimate.total > per_run:
        message = ("This run is estimated at %s for %d paid calls, which is more than the "
                   "per-run limit of %s (per_run_limit_usd); with every call at its full "
                   "output cap it would cost %s. The run was not started. Raise "
                   "per_run_limit_usd %s, or shorten the context package."
                   % (_usd(estimate.total), estimate.paid_calls, _usd(per_run),
                      _usd(estimate.total_at_cap), FIX_HINT))
        return refused(Refusal(REASON_PER_RUN_LIMIT, message, {
            "estimate": estimate.total, "estimate_at_cap": estimate.total_at_cap,
            "limit": per_run}))

    spend = read_month_spend(ledger_path, clock)
    if not spend.ok:
        return refused(spend.refusal, spend)

    try:
        with decimal.localcontext(_money_context()):
            combined = spend.total + estimate.total
    except decimal.DecimalException:
        return refused(_unreadable(ledger_path, "its total cannot be added to the estimate "
                                                "exactly"), spend)
    estimated_note = ""
    if spend.estimated_entries:
        estimated_note = (" %d of the recorded calls are counted at their estimates because "
                          "their cost was not reported." % spend.estimated_entries)
    if combined > monthly:
        message = ("This month's recorded spending (UTC month %s) is %s and this run is "
                   "estimated at %s, together %s, which is more than the monthly limit of %s "
                   "(monthly_limit_usd).%s The run was not started. Raise monthly_limit_usd "
                   "%s, or wait for the next UTC month."
                   % (spend.month, _usd(spend.total), _usd(estimate.total), _usd(combined),
                      _usd(monthly), estimated_note, FIX_HINT))
        return refused(Refusal(REASON_MONTHLY_LIMIT, message, {
            "month": spend.month, "month_spend": spend.total, "estimate": estimate.total,
            "total": combined, "limit": monthly,
            "estimated_entries": spend.estimated_entries}), spend)

    # Only a run both limits allow gets this far, so a refused run creates
    # no ledger file and no folder.
    problem = _probe(ledger_path)
    if problem is not None:
        message = ("The spend ledger at %s cannot be written (%s), so this run's spending "
                   "could not be recorded and the run was not started. Make the ledger file "
                   "and its folder writable, or set ledger_path to a writable file %s."
                   % (ledger_path, problem, FIX_HINT))
        return refused(Refusal(REASON_LEDGER_UNWRITABLE, message, {"ledger_path": ledger_path}),
                       spend)

    message = ("This run is estimated at %s, within the per-run limit of %s. With it this "
               "UTC month's spending would be %s of the monthly limit of %s.%s"
               % (_usd(estimate.total), _usd(per_run), _usd(combined), _usd(monthly),
                  estimated_note))
    return LimitCheck(ok=True, refusal=None, estimate=estimate, month_spend=spend,
                      message=message)


# -- The run total ---------------------------------------------------------


def _calls(count):
    return "%d call%s" % (count, "" if count == 1 else "s")


def run_total(call_records):
    """Sum the reported costs of a run's call records (every paid call,
    failed ones included). An unknown cost is counted, never added as 0; a
    call OpenRouter refused before it reached a model is a known 0."""
    records = list(call_records)
    known = decimal.Decimal(0)
    known_calls = unknown = byok = refused = 0
    for call_record in records:
        unpaid = refused_unpaid(call_record.get(KEY_FAILURE))
        refused += unpaid
        cost = decimal.Decimal(0) if unpaid else _reported_cost(call_record.get(KEY_COST))
        byok += _is_byok(call_record)
        if cost is None:
            unknown += 1
            continue
        with decimal.localcontext(_money_context()):
            known += cost
        known_calls += 1
    if not records:
        message = "This run made no paid call."
        known_cost = known
    elif not known_calls:
        message = ("The cost of this run is unknown: none of its %s reported a cost."
                   % _calls(len(records)))
        known_cost = None
    elif unknown:
        message = ("This run cost at least %s: %d of its %s reported no cost."
                   % (_usd(known), unknown, _calls(len(records))))
        known_cost = known
    else:
        message = "This run cost %s over %s." % (_usd(known), _calls(len(records)))
        known_cost = known
    if refused:
        message += REFUSED_CALLS_NOTE % (refused, "was" if refused == 1 else "were")
    if byok:
        message += (" %s used your own provider key (BYOK), so the provider's own charges "
                    "are not included." % _calls(byok))
    return RunTotal(calls=len(records), known_cost=known_cost, unknown_calls=unknown,
                    byok_calls=byok, message=message)
