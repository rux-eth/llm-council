"""Settings for the LLM Council plugin, and the model-id check.

This module is the one place that knows each setting's key, kind, default and
bounds (the SETTINGS table). The plugin manifest repeats them in its
userConfig and in the tool server's env block, and a test fails on any
difference. Adding a setting means adding one row to SETTINGS and the same
option to the manifest.

Nothing is read when the module is imported. The caller passes the process
environment (or any mapping) to load_config:

    load_config(environ) -> Config        raises ConfigError

Claude Code hands each option to the plugin's processes as text in the
variable CLAUDE_PLUGIN_OPTION_<KEY in upper case>. A number arrives as plain
decimal text ("0.75", "2"), a true/false option as "true" or "false", a list
of model ids joined by commas with no space, and a path exactly as typed,
with no "~" expanded. Surrounding whitespace is removed from every value,
the key included. Hook processes see only options that have a stored
value, so a missing, empty or unsubstituted ("${user_config.") variable means
"use this module's default".

Loading succeeds without the API key, because the free details tool needs
none. The Config object and every error message keep the key's value out of
their text.

The setting `preset` names one row of the PRESETS table. Each of the six
settings a preset governs (the council's models, the chairman, the checker,
the reasoning effort, the per-run limit and whether the members may search
the web) takes the user's value when one is set, and the preset's value
otherwise. This is resolved once, in load_config; Config.from_preset names
the keys the preset supplied. The setting `web_search` is written as "on" or
"off" and resolves to True or False.

The other web search settings (the engine, the most searches per member
call, results per search and characters per result, the price per search
and the tool's prompt overhead per step, both used by the estimate, and the
most sources kept per answer) have defaults here and apply only when search
is on.

check_model_ids compares every configured model id with the public model
list that the caller already fetched through backend/openrouter.py, and hands
that same list back for later use. check_reasoning_effort compares the
reasoning effort to be sent with what that list says each model supports.
"""

import dataclasses
import math
import os
import re
from typing import Any, Dict, List, Optional, Tuple

from .council import LABEL_LETTERS, STRUCTURAL_MIN_ANSWERS

OPTION_ENV_PREFIX = "CLAUDE_PLUGIN_OPTION_"
UNSUBSTITUTED_MARKER = "${user_config."

# Kinds of setting. The manifest declares a model list as a "string" option
# with "multiple": true, an integer as a "number", and a path as a "string".
KIND_SECRET = "secret"
KIND_STRING = "string"
KIND_MODEL_LIST = "model_list"
KIND_NUMBER = "number"
KIND_INTEGER = "integer"
KIND_BOOLEAN = "boolean"
KIND_PATH = "path"

# How to fix a value, appended to every refusal.
FIX_HINT = "Change it in the plugin's settings for llm-council."


@dataclasses.dataclass(frozen=True)
class Setting:
    """One setting. `minimum` and `maximum` are inclusive; `above` is a lower
    bound the value must exceed (the manifest's "min" carries it, so the
    settings dialog lets that exact value through and this module refuses it).
    """

    key: str
    kind: str
    default: Any = None
    minimum: Any = None
    maximum: Any = None
    above: Any = None
    sensitive: bool = False
    required: bool = False


@dataclasses.dataclass(frozen=True)
class Preset:
    """One named lineup: the value of each setting a preset governs.
    `reasoning_effort` None means no effort is sent. `web_search` is whether
    the council members may search the web in their first answers."""

    name: str
    council_models: Tuple[str, ...]
    chairman_model: str
    checker_model: str
    reasoning_effort: Optional[str]
    per_run_limit_usd: float
    web_search: bool


# The shipped lineups. Member order is the call order. Ids that start with
# "~" are aliases that follow a vendor's newest release; the other ids name
# one model, where no alias serves the model wanted.
PRESETS = (
    Preset("budget",
           ("~openai/gpt-luna-latest", "~anthropic/claude-haiku-latest",
            "google/gemini-3.5-flash-lite", "x-ai/grok-4.3"),
           "~anthropic/claude-sonnet-latest", "~google/gemini-pro-latest", "low", 1.00, False),
    Preset("balanced",
           ("~openai/gpt-sol-latest", "~google/gemini-flash-latest",
            "~anthropic/claude-sonnet-latest", "meta/muse-wonder"),
           "~anthropic/claude-opus-latest", "~google/gemini-pro-latest", "medium", 2.00, True),
    Preset("max",
           ("~openai/gpt-astra-latest", "google/gemini-4-neon",
            "~anthropic/claude-opus-latest", "meta/muse-wonder"),
           "~anthropic/claude-fable-latest", "~anthropic/claude-fable-latest", "high", 10.00,
           True),
    Preset("karpathy",
           ("~openai/gpt-astra-latest", "~google/gemini-pro-latest",
            "~anthropic/claude-sonnet-latest", "~x-ai/grok-latest"),
           "~google/gemini-pro-latest", "~google/gemini-pro-latest", None, 2.00, False),
)

PRESETS_BY_NAME = {preset.name: preset for preset in PRESETS}

# The settings a preset governs: every field of Preset but its name.
GOVERNED_KEYS = tuple(field.name for field in dataclasses.fields(Preset) if field.name != "name")

# How the web_search setting is written, and the engines OpenRouter's web
# search tool can be pinned to whose price per search is known before a call
# (a model vendor's own search is priced only afterwards).
WEB_SEARCH_ON = "on"
WEB_SEARCH_OFF = "off"
WEB_SEARCH_ENGINES = ("exa", "parallel", "perplexity")

SETTINGS = (
    Setting("openrouter_api_key", KIND_SECRET, sensitive=True, required=True),
    Setting("preset", KIND_STRING, default="balanced"),
    # No default for the next four and the per-run limit: unset means the preset's.
    Setting("council_models", KIND_MODEL_LIST),
    Setting("chairman_model", KIND_STRING),
    Setting("checker_model", KIND_STRING),
    Setting("reasoning_effort", KIND_STRING),
    Setting("checker_max_passes", KIND_INTEGER, default=4, minimum=1, maximum=6),
    # Confidence thresholds: shares of the answers, or of an answer's reviewers,
    # compared exactly. The high share may not be below the medium share.
    Setting("confidence_high_agreement", KIND_NUMBER, default=1.0, above=0.5, maximum=1.0),
    Setting("confidence_medium_agreement", KIND_NUMBER, default=0.75, above=0.5, maximum=1.0),
    # Just under two thirds: options arrive as decimal text, and 0.6667 would
    # refuse two of three reviewers.
    Setting("confidence_ranking_consensus", KIND_NUMBER, default=0.6666, above=0.5, maximum=1.0),
    Setting("confidence_ranking_min_voters", KIND_INTEGER, default=2, minimum=2),
    Setting("staleness_days", KIND_INTEGER, default=30, minimum=0),
    Setting("per_run_limit_usd", KIND_NUMBER, above=0),
    Setting("monthly_limit_usd", KIND_NUMBER, default=20.0, above=0),
    Setting("save_runs", KIND_BOOLEAN, default=True),
    Setting("runs_dir", KIND_PATH, default="~/.llm-council/runs"),
    # The upper bound is the number of council models, checked after decoding.
    Setting("min_answers", KIND_INTEGER, default=3, minimum=STRUCTURAL_MIN_ANSWERS),
    Setting("request_timeout_seconds", KIND_NUMBER, default=300.0, above=0),
    # Always a positive whole number: the cap cannot be switched off.
    Setting("max_output_tokens", KIND_INTEGER, default=16000, minimum=1),
    # The spend ledger has its own path, so changing runs_dir keeps the month's count.
    Setting("ledger_path", KIND_PATH, default="~/.llm-council/ledger.jsonl"),
    # The cost estimate's assumptions: the visible length of one answer or
    # review, how many times that much output a call is billed for (reasoning
    # included), and how many UTF-8 bytes of prompt make one token.
    Setting("estimate_answer_tokens", KIND_INTEGER, default=1500, minimum=1),
    Setting("estimate_reasoning_multiplier", KIND_NUMBER, default=3.0, above=0),
    Setting("estimate_bytes_per_token", KIND_NUMBER, default=4.0, above=0),
    # The longest text council_details returns, in UTF-16 code units. The
    # minimum leaves room for the first lines and the sentence a cut adds.
    Setting("details_max_chars", KIND_INTEGER, default=40000, minimum=2000),
    # How long one council run may go on, counted from the start of the call.
    # It is checked as each stage 1 or stage 2 call completes, never during
    # the chairman's call; a call already in flight ends by its own timeout.
    Setting("run_deadline_seconds", KIND_NUMBER, default=1200.0, above=0),
    # How long the permission gate's approval of one tool call stays usable.
    Setting("ticket_lifetime_seconds", KIND_INTEGER, default=600, minimum=30, maximum=3600),
    # How long one approved run, and a typed command's approval, stay usable.
    Setting("run_lifetime_seconds", KIND_INTEGER, default=3600, minimum=60, maximum=86400),
    # Web search by the council members in their first answers. No default:
    # unset means the preset's; otherwise "on" or "off".
    Setting("web_search", KIND_STRING),
    Setting("web_search_engine", KIND_STRING, default="exa"),
    # Most searches one member call may make; results per search, at most 10
    # so the engine's flat price per search holds; characters per result.
    Setting("web_search_max_uses", KIND_INTEGER, default=3, minimum=1, maximum=10),
    Setting("web_search_max_results", KIND_INTEGER, default=5, minimum=1, maximum=10),
    Setting("web_search_max_characters", KIND_INTEGER, default=2000, minimum=1, maximum=100000),
    # The estimate's figures for search: the engine's price per search (Exa's
    # listed price) and the prompt tokens the tool adds at each step (judged
    # from real searched calls). Changing the engine means setting its price.
    Setting("web_search_price_usd", KIND_NUMBER, default=0.007, minimum=0),
    Setting("web_search_step_overhead_tokens", KIND_INTEGER, default=1300, minimum=0),
    # Most sources kept per answer in the saved run: 3 searches of 5 results.
    Setting("web_search_max_sources", KIND_INTEGER, default=15, minimum=1, maximum=100),
)

SETTINGS_BY_KEY = {setting.key: setting for setting in SETTINGS}

# Labels run from A to Z, so a lineup holds at most this many models.
MAX_COUNCIL_MODELS = len(LABEL_LETTERS)

# Plain decimal text in ASCII digits: no exponent, no underscores, no words.
_DECIMAL_TEXT = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)\Z")

# A whole number as text: an optional sign, digits, and an optional decimal
# part made only of zeros ("3", "+3", "3.", "3.00").
_WHOLE_TEXT = re.compile(r"([+-]?)([0-9]+)(?:\.0*)?\Z")


# -- Errors ----------------------------------------------------------------


class InvalidValue(ValueError):
    """A decoder's refusal: the text is a predicate such as "must be true or
    false", completed into a sentence by the caller that knows the setting.
    It never contains the value itself."""


class ConfigError(ValueError):
    """One or more settings are unusable. `problems` holds (key, sentence)
    pairs; the text joins the sentences. No value is ever quoted."""

    def __init__(self, problems):
        self.problems = tuple(problems)
        super().__init__(" ".join(sentence for _, sentence in self.problems))


def _sentence(key, predicate):
    return "The setting %s %s. %s" % (key, predicate, FIX_HINT)


# -- Raw reading -----------------------------------------------------------


def env_name(key):
    """The variable that carries `key`: CLAUDE_PLUGIN_OPTION_<KEY>."""
    return OPTION_ENV_PREFIX + key.upper()


def read_raw(environ, key):
    """The setting's text, or None when it is unset: missing, empty or only
    whitespace, or still holding an unsubstituted ${user_config...} template."""
    text = environ.get(env_name(key))
    if text is None or not text.strip() or UNSUBSTITUTED_MARKER in text:
        return None
    return text


# -- Decoders (text to value, one per kind) --------------------------------


def _has_space_or_control(text):
    return any(ch.isspace() or not ch.isprintable() for ch in text)


def decode_secret(text):
    """Remove surrounding whitespace, such as the line break a paste brings.
    Whitespace or a control character left inside is refused; the refusal
    never shows any part of the key."""
    key = text.strip()
    if _has_space_or_control(key):
        raise InvalidValue(
            "has a space, line break or control character inside the key; paste the "
            "key again as one unbroken line")
    return key


def decode_string(text):
    return text.strip()


def decode_number(text):
    stripped = text.strip()
    if not _DECIMAL_TEXT.match(stripped):
        raise InvalidValue("must be a number written in plain decimal digits, such as 2.5")
    value = float(stripped)
    if not math.isfinite(value):
        raise InvalidValue("is too large to be read as a number")
    return value


def decode_integer(text):
    """Wholeness is decided from the text, never from a float: "2.0000000000000001"
    is refused although it rounds to 2.0 as a float."""
    match = _WHOLE_TEXT.match(text.strip())
    if not match:
        raise InvalidValue("must be a whole number written in plain digits, such as 3")
    sign, digits = match.group(1), match.group(2).lstrip("0") or "0"
    # The same size limit as decode_number. Once the digits pass it they are a
    # few hundred at most, so int() reads them the same on every supported Python.
    if not math.isfinite(float(digits)):
        raise InvalidValue("is too large to be read as a number")
    number = int(digits)
    return -number if sign == "-" else number


def decode_boolean(text):
    stripped = text.strip()
    if stripped == "true":
        return True
    if stripped == "false":
        return False
    raise InvalidValue("must be true or false")


def decode_model_list(text):
    """Model ids joined by commas. A model id cannot contain a comma."""
    items = tuple(item.strip() for item in text.split(","))
    if any(not item for item in items):
        raise InvalidValue(
            "has an empty entry; list model ids separated by commas, with an id "
            "between every two commas and none after the last")
    if any(_has_space_or_control(item) for item in items):
        raise InvalidValue(
            "has a model id with a space or other whitespace inside it; model ids hold "
            "no spaces, so separate the ids with commas only")
    if len(set(items)) != len(items):
        raise InvalidValue("lists the same model id more than once; list each model once")
    if len(items) > MAX_COUNCIL_MODELS:
        raise InvalidValue("lists more than %d model ids; list at most %d"
                           % (MAX_COUNCIL_MODELS, MAX_COUNCIL_MODELS))
    return items


def decode_path(text, environ):
    """Remove surrounding whitespace, expand a leading "~" or "~/" from the
    mapping's HOME, and return the absolute, normalised path. Nothing outside
    the mapping is read: with no HOME in it, a path starting with "~" is
    refused, and so is the "~name" form. A relative path is refused, because
    the plugin's processes do not share a working folder."""
    path = text.strip()
    if path == "~" or path.startswith("~/"):
        home = environ.get("HOME")
        if not home:
            raise InvalidValue(
                "starts with ~, but the home folder (HOME) is not set for the plugin's "
                "processes; set it to an absolute folder path instead")
        expanded = home + path[1:]
    elif path.startswith("~"):
        raise InvalidValue(
            "starts with ~ followed by a name, which is not supported; set it to an "
            "absolute folder path or one that starts with ~/")
    else:
        expanded = path
    if not os.path.isabs(expanded):
        raise InvalidValue("must be an absolute folder path, or one that starts with ~/")
    return os.path.normpath(expanded)


_DECODERS = {
    KIND_SECRET: decode_secret,
    KIND_STRING: decode_string,
    KIND_MODEL_LIST: decode_model_list,
    KIND_NUMBER: decode_number,
    KIND_INTEGER: decode_integer,
    KIND_BOOLEAN: decode_boolean,
}


def _decode(setting, text, environ):
    if setting.kind == KIND_PATH:
        return decode_path(text, environ)
    return _DECODERS[setting.kind](text)


def _check_bounds(setting, value):
    low, high, above = setting.minimum, setting.maximum, setting.above
    if low is not None and high is not None and not low <= value <= high:
        raise InvalidValue("must be from %s to %s" % (low, high))
    if low is not None and value < low:
        raise InvalidValue("must be at least %s" % low)
    if high is not None and value > high:
        raise InvalidValue("must be at most %s" % high)
    if above is not None and not value > above:
        raise InvalidValue("must be greater than %s" % above)


# -- The config object -----------------------------------------------------


def _config_fields():
    fields = []
    for setting in SETTINGS:
        # The key never appears in repr() or str().
        fields.append((setting.key, Any, dataclasses.field(repr=not setting.sensitive)))
    # Not a setting and never saved: the governed keys the preset supplied.
    fields.append(("from_preset", Tuple[str, ...], dataclasses.field(default=())))
    return fields


Config = dataclasses.make_dataclass(
    "Config",
    _config_fields(),
    frozen=True,
    namespace={
        "__doc__": "Every setting, decoded, resolved against the preset and checked. "
                   "Built by load_config.",
        "has_api_key": property(lambda self: self.openrouter_api_key is not None),
    },
)
Config.__module__ = __name__


def _check_effort_text(value):
    if _has_space_or_control(value):
        raise InvalidValue(
            "has a space, line break or control character inside it; a reasoning effort is "
            "one word with no spaces")


def _one_of(names):
    names = list(names)
    return ", ".join(names[:-1]) + " or " + names[-1]


def _preset_names():
    return _one_of(preset.name for preset in PRESETS)


def _decode_web_search(value):
    """"on" or "off" as True or False; anything else is refused in the same
    form as an unknown preset name, without the value."""
    if value == WEB_SEARCH_ON:
        return True
    if value == WEB_SEARCH_OFF:
        return False
    raise InvalidValue(
        "is not on or off; set it to on or off, written in lower case exactly as shown, or "
        "leave it empty for the preset's choice")


def _check_engine(value):
    if value not in WEB_SEARCH_ENGINES:
        raise InvalidValue(
            "is not the name of a search engine; set it to one of %s, written in lower case "
            "exactly as shown" % _one_of(WEB_SEARCH_ENGINES))


def _resolve_preset(values, problems):
    """Fill each unset governed setting from the preset; the keys filled, in order."""
    if "preset" not in values:
        return ()
    preset = PRESETS_BY_NAME.get(values["preset"])
    if preset is None:
        problems.append(("preset", _sentence(
            "preset", "is not the name of a preset; set it to one of %s, written in lower "
                      "case exactly as shown" % _preset_names())))
        return ()
    supplied = []
    for key in GOVERNED_KEYS:
        if key in values and values[key] is None:
            values[key] = getattr(preset, key)
            supplied.append(key)
    return tuple(supplied)


def load_config(environ):
    """Read, decode and check every setting from `environ` (a mapping), and
    resolve the settings a preset governs."""
    values = {}
    problems = []
    for setting in SETTINGS:
        text = read_raw(environ, setting.key)
        try:
            if text is None:
                if setting.kind == KIND_PATH and setting.default is not None:
                    value = decode_path(setting.default, environ)
                else:
                    value = setting.default
            else:
                value = _decode(setting, text, environ)
                if value is not None:
                    _check_bounds(setting, value)
                if setting.key == "reasoning_effort":
                    _check_effort_text(value)
                elif setting.key == "web_search":
                    value = _decode_web_search(value)
                elif setting.key == "web_search_engine":
                    _check_engine(value)
        except InvalidValue as exc:
            problems.append((setting.key, _sentence(setting.key, exc)))
            continue
        values[setting.key] = value

    from_preset = _resolve_preset(values, problems)

    high, medium = values.get("confidence_high_agreement"), values.get("confidence_medium_agreement")
    if high is not None and medium is not None and high < medium:
        problems.append(("confidence_high_agreement", _sentence(
            "confidence_high_agreement",
            "is below the setting confidence_medium_agreement; set it to at least that share, "
            "or lower confidence_medium_agreement")))

    models = values.get("council_models")
    answers = values.get("min_answers")
    if models is not None and answers is not None and answers > len(models):
        problems.append(("min_answers", _sentence(
            "min_answers",
            "is more than the number of model ids in council_models (%d); set it to a "
            "whole number from %d to that number, or add models to council_models"
            % (len(models), STRUCTURAL_MIN_ANSWERS))))

    if problems:
        raise ConfigError(problems)
    return Config(from_preset=from_preset, **values)


# -- The model-id check ----------------------------------------------------


@dataclasses.dataclass(frozen=True)
class ModelIdCheck:
    """The result of comparing the configured ids with the public model list.

    checked: False when the list could not be fetched; then `failure` is the
      client's Failure and nothing was compared.
    ok: True only when the list was checked and every id is in it.
    missing: configured ids not in the list, in configured order.
    models: the parsed list as handed in, for later use (None when unchecked).
    message: full sentences for the reader.
    """

    checked: bool
    ok: bool
    missing: Tuple[str, ...]
    models: Optional[List[Dict[str, Any]]]
    failure: Any
    message: str


def _model_settings(config):
    """(model id, setting key) pairs in configured order: council, chairman, checker."""
    pairs = [(model_id, "council_models") for model_id in config.council_models]
    pairs.append((config.chairman_model, "chairman_model"))
    pairs.append((config.checker_model, "checker_model"))
    return pairs


def configured_model_ids(config):
    """Every configured model id, each once, in configured order."""
    seen = []
    for model_id, _ in _model_settings(config):
        if model_id not in seen:
            seen.append(model_id)
    return tuple(seen)


# How a refusal names the part a model id plays, by the setting that holds it.
_ROLES = {"council_models": "council member", "chairman_model": "chairman",
          "checker_model": "checker"}


def _from_preset(config, key):
    return key in getattr(config, "from_preset", ())


def _missing_sentences(config, model_id, keys):
    sentences = []
    own = [key for key in keys if not _from_preset(config, key)]
    if own:
        sentences.append(
            "The model id %s (in %s) is not in OpenRouter's public model list; correct "
            "the setting to a listed id, including any suffix after a colon."
            % (model_id, " and ".join(own)))
    for key in keys:
        if _from_preset(config, key):
            sentences.append(
                "The model id %s, which the preset %s supplies as its %s, is not in "
                "OpenRouter's public model list; set the setting %s to a listed id, or "
                "choose another preset in the setting preset."
                % (model_id, config.preset, _ROLES[key], key))
    return sentences


def check_model_ids(config, listing):
    """Compare the configured ids with `listing`, a ModelListResult from
    openrouter.list_models. Ids match only as exact strings: the list also
    holds suffixed variants such as "vendor/model:batch". Makes no call."""
    if not listing.ok:
        reason = listing.failure.message if listing.failure is not None else ""
        message = ("OpenRouter's public model list could not be fetched, so the configured "
                   "model ids were not checked and no paid call should be made. %s"
                   % reason).strip()
        return ModelIdCheck(checked=False, ok=False, missing=(), models=None,
                            failure=listing.failure, message=message)

    listed = {entry["id"] for entry in listing.models}
    sources = {}
    for model_id, key in _model_settings(config):
        names = sources.setdefault(model_id, [])
        if key not in names:
            names.append(key)
    missing = tuple(model_id for model_id in configured_model_ids(config)
                    if model_id not in listed)
    if not missing:
        message = ("All %d configured model ids are in OpenRouter's public model list."
                   % len(configured_model_ids(config)))
    else:
        message = " ".join(
            sentence for model_id in missing
            for sentence in _missing_sentences(config, model_id, sources[model_id]))
    return ModelIdCheck(checked=True, ok=not missing, missing=missing,
                        models=listing.models, failure=None, message=message)


@dataclasses.dataclass(frozen=True)
class EffortCheck:
    """The result of comparing the reasoning effort with the model list.
    ok: True when no effort is sent or every configured model lists it.
    message: full sentences for the reader; empty when ok."""

    ok: bool
    message: str


def _supported_efforts(entry):
    """The levels an entry lists, or None when it lists none in a usable form."""
    reasoning = entry.get("reasoning") if isinstance(entry, dict) else None
    if not isinstance(reasoning, dict):
        return None
    efforts = reasoning.get("supported_efforts")
    if not isinstance(efforts, list) or not all(isinstance(level, str) for level in efforts):
        return None
    return efforts


def check_reasoning_effort(config, models):
    """Check that every configured model (members, chairman, checker) lists
    the reasoning effort to be sent in `models`, the parsed public model list.
    With no effort to send, nothing is checked. Makes no call, and its
    refusal holds no text taken from the list."""
    level = config.reasoning_effort
    if level is None:
        return EffortCheck(ok=True, message="")
    entries = {}
    for entry in models or ():
        if isinstance(entry, dict) and isinstance(entry.get("id"), str):
            entries.setdefault(entry["id"], entry)
    if _from_preset(config, "reasoning_effort"):
        level_source = "the preset %s" % config.preset
    else:
        level_source = "the setting reasoning_effort"
    no_effort = " or ".join(preset.name for preset in PRESETS if preset.reasoning_effort is None)
    sentences = []
    checked = []
    for model_id, key in _model_settings(config):
        if model_id in checked:
            continue
        checked.append(model_id)
        efforts = _supported_efforts(entries.get(model_id))
        if efforts is not None and level in efforts:
            continue
        if _from_preset(config, key):
            id_source = "the preset %s as its %s" % (config.preset, _ROLES[key])
        else:
            id_source = "the setting %s" % key
        sentences.append(
            "The model %s, from %s, does not list the reasoning effort %s, which comes from "
            "%s, in OpenRouter's public model list, so the run was refused and no paid call "
            "was made. Set reasoning_effort to a level every configured model lists, set %s "
            "to a model that lists %s, or choose a preset that sends no reasoning effort (%s) "
            "and leave reasoning_effort empty."
            % (model_id, id_source, level, level_source, key, level, no_effort))
    return EffortCheck(ok=not sentences, message=" ".join(sentences))
