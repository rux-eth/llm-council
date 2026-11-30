"""Tests for the release material: the marketplace file, the manifest's
publishing fields, the quoting of the hook commands, the README and the scan
of public text.

Each check reads its files from a plugin root and returns a list of problem
sentences, so a test runs it once on the repository (no problems) and once on
a scratch copy that holds one planted fault (at least one problem). Expected
values are written by hand in this file, with their arithmetic, or read from
the one module constant a criterion names.
"""

import datetime
import decimal
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TESTS_DIR = os.path.join(REPO_ROOT, "tests")
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)
if TESTS_DIR not in sys.path:
    sys.path.insert(0, TESTS_DIR)

import netguard  # noqa: E402,F401
from backend import config  # noqa: E402
from backend import costs  # noqa: E402
from backend import gate  # noqa: E402
from backend import openrouter  # noqa: E402
from backend import orchestrator  # noqa: E402

# Files, as the parts of a path from a plugin root.
MANIFEST_FILE = (".claude-plugin", "plugin.json")
MARKETPLACE_FILE = (".claude-plugin", "marketplace.json")
HOOKS_FILE = ("hooks", "hooks.json")
README_FILE = ("README.md",)
CHANGELOG_FILE = ("CHANGELOG.md",)
SKILL_FILE = ("skills", "council", "SKILL.md")

# Expected values, written by hand.
MARKETPLACE_NAME = "rux-eth"
AUTHOR_NAME = "rux-eth"
PLUGIN_SOURCE = "./"
# The GitHub repository users add as a marketplace. It is not held in any
# file of the plugin, so it is written here.
REPOSITORY = "rux-eth/llm-council"
# Fields that put plugin parts into a marketplace entry; the entry carries
# none, so the manifest alone describes the plugin.
COMPONENT_FIELDS = ("commands", "agents", "skills", "hooks", "mcpServers", "outputStyles",
                    "themes", "lspServers", "userConfig", "channels")
VERSION_KEY = "version"
EMAIL_KEY = "email"
FIELDS_NOT_SHIPPED = ("icon", "license")
SEMVER = re.compile(r"(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)"
                    r"(?:-[0-9A-Za-z.-]+)?(?:\+[0-9A-Za-z.-]+)?")
FIRST_SERIES = re.compile(r"0\.0\.[0-9]+")
CHANGELOG_SECTION = re.compile(r"(?m)^## \[([^\]]*)\](.*)$")
SECTION_DATE = re.compile(r" - ([0-9]{4}-[0-9]{2}-[0-9]{2})")
UNRELEASED = "unreleased"

# The hook entries, exactly. Only the quotes around the placeholder differ
# from the commands the gate shipped with before; the matchers, the timeout
# and the onFailure setting are the ones it had.
PLACEHOLDER = "${CLAUDE_PLUGIN_ROOT}"
EXPECTED_HOOKS = {
    "PreToolUse": [{
        "matcher": "mcp__plugin_llm-council_council__council_start"
                   "|mcp__plugin_llm-council_council__council_check"
                   "|mcp__plugin_llm-council_council__council_run",
        "hooks": [{
            "type": "command",
            "command": 'python3 -I "${CLAUDE_PLUGIN_ROOT}/hooks/gate.py" pre-tool-use',
            "timeout": 20,
            "onFailure": "block",
        }],
    }],
    "UserPromptExpansion": [{
        "matcher": "^llm-council:council$",
        "hooks": [{
            "type": "command",
            "command": 'python3 -I "${CLAUDE_PLUGIN_ROOT}/hooks/gate.py" prompt-expansion',
            "timeout": 20,
        }],
    }],
}
# Python's own message when the script it was given does not exist.
CANNOT_OPEN = b"can't open file"
FOLDER_WITH_SPACE = "plugin root"
HOOK_TIMEOUT_SECONDS = 60

# The README's sections, as heading lines.
REQUIRED_HEADINGS = (
    "## Install",
    "## The OpenRouter key",
    "## What a run costs",
    "## The permission prompt",
    "## Known limits of the permission prompt",
    "## What is sent, and to whom",
    "## Saved runs and the spend ledger",
    "## Settings",
    "## Credit",
    "## License",
)
SETTINGS_HEADING = "## Settings"
# How the settings table shows a setting with no default.
NO_DEFAULT_SECRET = "none (required)"
NO_DEFAULT_PLAIN = "empty"

# The README's fixed sentence forms for its cost figures. The shipped
# estimate is one sentence; a measured figure, when one is added, starts
# with "Measured on" and its date, and is never read as the estimate.
SHIPPED_ESTIMATE = re.compile(
    r"At the shipped defaults, a run on a context package of ([0-9,]+) bytes is "
    r"estimated at \$([0-9]+\.[0-9]{2}), and at \$([0-9]+\.[0-9]{2}) if every call "
    r"used its full output cap\.")
LIMIT_REACH = re.compile(
    r"At the shipped defaults, the per-run limit refuses a run whose context package "
    r"is larger than about ([0-9,]+) bytes\.")
# The quick start repeats the shipped estimate; the cost section says how
# many models the default preset prices and the date of those prices; the
# presets section gives the same date. PRICE_DATE is the date of the list the
# price fixture below was copied from.
INTRO_ESTIMATE = re.compile(
    r"the current default lineup is estimated at \$([0-9]+\.[0-9]{2}) for a short question")
PRICED_MODELS = re.compile(
    r"use the prices OpenRouter listed for its ([a-z]+) models on ([0-9]{4}-[0-9]{2}-[0-9]{2});")
PRESETS_PRICE_DATE = re.compile(
    r"at the prices OpenRouter listed on ([0-9]{4}-[0-9]{2}-[0-9]{2}),")
PRICE_DATE = "2026-11-30"
COUNT_WORDS = {3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight"}
MEASURED_FORM = "Measured on "
KEY_LENGTH_SENTENCE = re.compile(r"key shorter than ([0-9]+) characters")
CENT = decimal.Decimal("0.01")
REACH_STEP = 1000

# Prices of the 14 models of the four presets on OpenRouter's list of
# 2026-11-30, in US dollars per token (prompt, completion). The default
# preset's (balanced) members: $2 and $10 per million for the first and the
# third, $1.50 and $7.50 for the second, $4 and $20 for the last; its
# chairman $4 and $20; its checker $2 and $10.
# A test checks the default lineup against ids written by hand, so a changed
# default model makes it fail by name rather than estimate wrongly.
PRICE_FIXTURE = tuple({"id": model_id, "pricing": {"prompt": prompt, "completion": completion}}
                      for model_id, prompt, completion in (
    ("~openai/gpt-astra-latest", "0.000008", "0.00004"),
    ("~google/gemini-pro-latest", "0.000002", "0.00001"),
    ("~anthropic/claude-sonnet-latest", "0.000002", "0.00001"),
    ("~x-ai/grok-latest", "0.000002", "0.000006"),
    ("~openai/gpt-luna-latest", "0.0000001", "0.0000005"),
    ("~anthropic/claude-haiku-latest", "0.0000001", "0.0000005"),
    ("google/gemini-3.5-flash-lite", "0.0000003", "0.0000025"),
    ("x-ai/grok-4.3", "0.00000125", "0.0000025"),
    ("~openai/gpt-sol-latest", "0.000002", "0.00001"),
    ("~anthropic/claude-opus-latest", "0.000004", "0.00002"),
    ("~anthropic/claude-fable-latest", "0.000008", "0.00004"),
    ("google/gemini-4-neon", "0.000003", "0.000015"),
    ("~google/gemini-flash-latest", "0.0000015", "0.0000075"),
    ("meta/muse-wonder", "0.000004", "0.00002"),
))
DEFAULT_LINEUP_IDS = {"~openai/gpt-sol-latest", "~google/gemini-flash-latest",
                      "~anthropic/claude-sonnet-latest", "meta/muse-wonder",
                      "~anthropic/claude-opus-latest", "~google/gemini-pro-latest"}

# The presets section: one row per preset with its members in call order, its
# chairman, checker, reasoning effort, per-run limit, and its estimate for a
# package of PRESET_PACKAGE_BYTES, typical and with every call at its cap.
PRESETS_HEADING = "## Presets"
PRESET_PACKAGE_BYTES = 2000
PRESET_COLUMNS = 9
NO_EFFORT_CELL = "not sent"
SEARCH_ON_CELL = "on"
SEARCH_OFF_CELL = "off"
# The settings a preset governs, and the one default cell they all show.
GOVERNED_KEYS = ("council_models", "chairman_model", "checker_model", "reasoning_effort",
                 "per_run_limit_usd", "web_search")
GOVERNED_CELL = "the preset's"

# The settings table's Allowed column, and the bounds it states for a
# numeric setting. After the bounds a cell may add a clause in words, after a
# comma; a setting with no upper bound may name one in words ("2 to the
# number of council models"). Neither may hold another figure.
ALLOWED_COLUMN = 2
NUMERIC_KINDS = (config.KIND_INTEGER, config.KIND_NUMBER)
WORDS_AFTER_BOUNDS = re.compile(r"(?:, [^0-9]*)?")
WORDS_AFTER_MINIMUM = re.compile(r" or more| to the [^0-9]+")
KEY_SETTING = "openrouter_api_key"
KEY_LENGTH_CELL = "%d characters or more"

# Defaults and limits stated in the README's prose, in the forms
# "`name` setting, default $2.00" and "`name`, default 600, allowed 30 to
# 3600". Each setting named here must be stated at least once.
PROSE_DEFAULT = re.compile(r"`([a-z_]+)`(?: setting)?, default \$?([0-9][0-9,]*(?:\.[0-9]+)?)")
PROSE_ALLOWED = re.compile(r"`([a-z_]+)`, default [^,]+, allowed ([0-9]+) to ([0-9]+)")
PROSE_DEFAULTS_STATED = ("per_run_limit_usd", "monthly_limit_usd", "ticket_lifetime_seconds",
                         "run_lifetime_seconds", "web_search_max_uses", "web_search_price_usd")
# The README's cap on the search fee: four members, each at its most
# searches, at the price per search.
SEARCH_FEE_SENTENCE = re.compile(
    r"so the search fee is at most \$([0-9]+\.[0-9]+) a run with ([a-z]+) members")

# The README's paid-call counts. A run makes one answer and one review per
# council model, one chairman call and one second look, and between one
# checker pass (the start always makes the first) and the pass limit.
PAID_CALLS_SENTENCE = re.compile(
    r"At the default settings a run makes ([0-9]+) to ([0-9]+) paid calls")
MOST_PASSES_SENTENCE = re.compile(
    r"With `checker_max_passes` at its highest value, ([0-9]+), a run makes up to ([0-9]+)\.")
CALLS_PER_COUNCIL_MODEL = 2
CHAIRMAN_CALLS = 1
SECOND_LOOK_CALLS = 1
FIRST_CHECKER_PASS = 1
PASSES_KEY = "checker_max_passes"

# Text the README must carry word for word.
KNOWN_LIMIT_PARAGRAPH = (
    "Known limit: code you install can answer the council's Yes/No prompt for you. A "
    "PermissionRequest hook that approves requests, or a mod that approves tool calls (possible "
    "on an account without managed settings and outside a Team or Enterprise organization), lets "
    "a council run that Claude started go ahead with no prompt, and the run spends money. Such a "
    "mod can also let a paid call through after the gate refused it; the tool server then refuses "
    "that call, because the gate issued no ticket for it.")
CODE_MODE_SENTENCE = (
    "Calls made from Code Mode have not been tested; if Claude Code reports them differently, the "
    "council tools refuse them rather than run without your approval.")
WORD_FOR_WORD = (
    ("the known-limit paragraph", KNOWN_LIMIT_PARAGRAPH),
    ("the Code Mode sentence", CODE_MODE_SENTENCE),
)

# Statements the README must make, each in its section (compared with runs
# of white space read as one space), and flat statements it must not make.
ESC_ANCHOR = ("Pressing Esc while the council is running stops Claude from waiting for the "
              "result, but it does not necessarily stop the run.")
REQUIRED_STATEMENTS = (
    ("## Limits of a run", ESC_ANCHOR),
    ("## Limits of a run", "a call already in flight finishes"),
    ("## The OpenRouter key", "has not been checked to clear a required option"),
    ("## The OpenRouter key", "`claude plugin configure llm-council@rux-eth` with no input"),
    ("## The permission prompt", "the short form `/council` has been seen to"),
    ("## Saved runs and the spend ledger", "At the default `runs_dir` and `ledger_path`"),
    ("## Using it", "in one of three sessions"),
    ("## Presets", "not from measured runs of this plugin."),
    ("## Presets", "The `budget` lineup is a best guess."),
    ("## Presets", "The ids without `~` name one model and stay on it"),
    ("## Presets", "Alias ids, the ones that start with `~`, follow new releases, so the model "
                   "behind an alias and its price can change without notice."),
    ("## Presets", "To pin a model, put exact ids into the model settings; the details of a "
                   "saved run show the id each call was served by."),
    ("## Presets", "The `karpathy` preset sends no reasoning effort."),
    ("## Presets", "An unset `checker_model` is the preset's checker, so the context package "
                   "goes to that model's vendor even when you changed the other models."),
    ("## Presets", "The estimate does not change with the reasoning effort, and a higher "
                   "effort can cost more than the estimate."),
    ("## Using it", "asks you only what it could not settle, in one message per round"),
    ("## Using it", "Every gap is asked, small ones included"),
    ("## Using it", "the most pressing gap first"),
    ("## Limits of a run", "A council answer cut off at the output cap (`max_output_tokens`) is dropped"),
    ("## The context checker and the confidence label",
     "Curly and straight quotes, dashes and spacing may differ; Markdown marks may not"),
    ("## Using it", "\"I don't know\" is a fine answer: that gap is not asked again"),
    ("## Limits of a run", "the run stops at once: no further call is sent"),
    ("## Saved runs and the spend ledger", "is recorded at $0 and not as an estimate"),
    ("## The OpenRouter key", "that identifier is replaced with `[redacted]` in everything the "
                              "plugin stores or returns"),
    ("## What is sent, and to whom", "each council member writes its own search queries from the "
                                     "question and the context package"),
    ("## What is sent, and to whom", "Each query goes through OpenRouter to the search company, "
                                     "Exa unless the `web_search_engine` setting names"),
    ("## What is sent, and to whom", "which keeps its own retention policy"),
    ("## Limits of a run", "text from a web page can steer a member's answer; the other members' "
                           "reviews are the check on it"),
    ("## Limits of a run", "OpenRouter marks its web search tool as beta"),
    ("## What a run costs", "The estimate counts every web search the settings allow"),
    ("## What a run costs", "Changing `web_search_engine` means setting `web_search_price_usd` to "
                            "that engine's price too"),
)
FLAT_STATEMENTS = (
    "and so does the short form `/council`",
    "has been seen to ask up to three times in a run",
    "To remove the stored key, send an empty value",
)

# Public text: what it never holds. Python regexes with word boundaries.
PR_NUMBER = re.compile(r"\bPR-?[0-9]+\b", re.IGNORECASE)
RECORD_WORD = re.compile(r"\brul" + r"ings?\b", re.IGNORECASE)
RECORD_ID = re.compile(r"\b(?:NB|[ABCEFGNOPQRST])[0-9]+\b", re.IGNORECASE)
DECISION_ID = re.compile(r"\bD(?:1[0-4]|[1-9])\b")
# The private fragments are written in two parts so that this file itself
# does not hold them.
PRIVATE_PATH = re.compile(r"(?<![\w./-])(?:do" + "cs|p" + "rs|rese" + "arch)/|TRA" + "CK-|DESI" + "GN-log|"
                          r"llm-council-des" + "ign|PROCE" + "DURE-|/Us" + "ers/|/priv" + "ate/tmp/")
EMAIL_ADDRESS = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}")
EM_DASH = "\u2014"
PUBLIC_PATTERNS = (
    ("a PR number", PR_NUMBER),
    ("a word for a private record", RECORD_WORD),
    ("a question, review or edit id", RECORD_ID),
    ("a decision id", DECISION_ID),
    ("a private path", PRIVATE_PATH),
    ("an e-mail address", EMAIL_ADDRESS),
)
# The planted-line control: each planted line must be caught, no clean line.
# Each planted line is built from two parts, so that this file itself holds
# none of what the scan looks for.
PLANTED_PR_NUMBER = "(P" + "R-012)"
PLANTED_PATH = "do" + "cs/0.0/ROADMAP.md"
PLANTED_QUESTION_ID = "Q" + "6"
PLANTED_LOWER_CASE_ID = "q" + "6"
PLANTED_EMAIL = "someone" + "@example.com"
PLANTED_LINES = (
    "- Added the gate %s." % PLANTED_PR_NUMBER,
    "This follows the rul" + "ing of that day.",
    "See %s for the rule." % PLANTED_QUESTION_ID,
    "As N" + "B" + "14 says.",
    "See %s for the rule." % PLANTED_LOWER_CASE_ID,
    "The review found R" + "3.",
    "Settled by D" + "9.",
    "Read %s first." % PLANTED_PATH,
    "The file p" + "rs/summary.md says so.",
    "Write to %s for help." % PLANTED_EMAIL,
)
CLEAN_LINES = (
    "The max_output_tokens setting caps each call.",
    "See https://openrouter.ai/docs/api for the list.",
    "Install llm-council@rux-eth with the shell pair.",
    "Tested with Python 3.9.6 and Claude Code 2.1.332.",
    "The default model is openai/gpt-6.2-astra.",
    "Each file is checked with SHA-256.",
    "The council answers in three stages.",
)


# -- Reading and writing a plugin root -------------------------------------


def path_of(root, parts):
    return os.path.join(root, *parts)


def read_text(root, parts):
    path = path_of(root, parts)
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as handle:
        return handle.read()


def write_text(root, parts, text):
    with open(path_of(root, parts), "w", encoding="utf-8") as handle:
        handle.write(text)


def read_json(root, parts):
    """The parsed file, or None when it is missing or not valid JSON."""
    text = read_text(root, parts)
    if text is None:
        return None
    try:
        return json.loads(text)
    except ValueError:
        return None


def write_json(root, parts, value):
    write_text(root, parts, json.dumps(value, indent=2) + "\n")


def edit_json(root, parts, change):
    value = read_json(root, parts)
    change(value)
    write_json(root, parts, value)


def replace_text(root, parts, old, new):
    text = read_text(root, parts)
    if old not in text:
        raise AssertionError("the plant's text %r is not in %s" % (old, "/".join(parts)))
    write_text(root, parts, text.replace(old, new))


def keys_at_any_depth(value):
    if isinstance(value, dict):
        for key, inner in value.items():
            yield key
            for found in keys_at_any_depth(inner):
                yield found
    elif isinstance(value, list):
        for inner in value:
            for found in keys_at_any_depth(inner):
                yield found


def readme_sections(text):
    """{heading line: the section's text} for every '## ' heading."""
    sections, current = {}, None
    for line in text.split("\n"):
        if line.startswith("## "):
            current = line.rstrip()
            sections[current] = []
        elif current is not None:
            sections[current].append(line)
    return {heading: "\n".join(lines) for heading, lines in sections.items()}


def table_rows(section):
    """The cells of every table row whose first cell is a backticked name."""
    rows = []
    for line in section.split("\n"):
        stripped = line.strip()
        if stripped.startswith("| `"):
            rows.append([cell.strip() for cell in stripped.strip("|").split("|")])
    return rows


# -- The checks ------------------------------------------------------------


def marketplace_problems(root):
    market = read_json(root, MARKETPLACE_FILE)
    if not isinstance(market, dict):
        return ["the marketplace file is missing or is not a JSON object"]
    manifest = read_json(root, MANIFEST_FILE) or {}
    problems = []
    if market.get("name") != MARKETPLACE_NAME:
        problems.append("the marketplace is named %r, not %r" % (market.get("name"), MARKETPLACE_NAME))
    owner = market.get("owner")
    if not isinstance(owner, dict) or not isinstance(owner.get("name"), str) or not owner["name"]:
        problems.append("the marketplace file has no owner with a name")
    if VERSION_KEY in set(keys_at_any_depth(market)):
        problems.append("the marketplace file holds a version, which only the manifest may hold")
    entries = market.get("plugins")
    if not isinstance(entries, list) or len(entries) != 1 or not isinstance(entries[0], dict):
        problems.append("the marketplace file does not list exactly one plugin")
        return problems
    entry = entries[0]
    if entry.get("name") != manifest.get("name"):
        problems.append("the marketplace entry is named %r but the manifest names the plugin %r"
                        % (entry.get("name"), manifest.get("name")))
    if entry.get("source") != PLUGIN_SOURCE:
        problems.append("the marketplace entry's source is %r, not %r"
                        % (entry.get("source"), PLUGIN_SOURCE))
    for field in COMPONENT_FIELDS:
        if field in entry:
            problems.append("the marketplace entry holds the component field %r" % field)
    return problems


def install_lines(root):
    """The install and update commands, built from the marketplace file."""
    market = read_json(root, MARKETPLACE_FILE) or {}
    name = market.get("name")
    entries = market.get("plugins") or [{}]
    plugin_id = "%s@%s" % (entries[0].get("name"), name)
    return (
        "claude plugin marketplace add %s" % REPOSITORY,
        "claude plugin install %s" % plugin_id,
        "/plugin marketplace add %s" % REPOSITORY,
        "/plugin install %s" % plugin_id,
        "claude plugin marketplace update %s" % name,
        "claude plugin update %s" % plugin_id,
    )


def install_problems(root):
    text = read_text(root, README_FILE) or ""
    lines = set(line.strip() for line in text.split("\n"))
    problems = []
    for command in install_lines(root):
        if command not in lines and "`%s`" % command not in text:
            problems.append("the README does not give the command %r" % command)
    return problems


def default_cell(spec):
    """The settings table's default cell for one manifest setting."""
    if "default" not in spec:
        return NO_DEFAULT_SECRET if spec.get("sensitive") and spec.get("required") \
            else NO_DEFAULT_PLAIN
    value = spec["default"]
    if isinstance(value, list):
        return ", ".join("`%s`" % item for item in value)
    if isinstance(value, str):
        return "`%s`" % value
    return "`%s`" % json.dumps(value)


def settings_problems(root):
    manifest = read_json(root, MANIFEST_FILE) or {}
    options = manifest.get("userConfig") or {}
    section = readme_sections(read_text(root, README_FILE) or "").get(SETTINGS_HEADING)
    if section is None:
        return ["the README has no settings section"]
    rows = {}
    problems = []
    for cells in table_rows(section):
        key = cells[0].strip("`")
        if key in rows:
            problems.append("the settings table lists %s twice" % key)
        rows[key] = cells
    for key, spec in options.items():
        if key not in rows:
            problems.append("the settings table does not list %s" % key)
            continue
        expected = GOVERNED_CELL if key in GOVERNED_KEYS else default_cell(spec)
        if len(rows[key]) < 2 or rows[key][1] != expected:
            problems.append("the settings table gives %s the default %r, but the manifest's "
                            "is %r" % (key, rows[key][1] if len(rows[key]) > 1 else None, expected))
    for key in rows:
        if key not in options:
            problems.append("the settings table lists %s, which the manifest does not have" % key)
    return problems


def shipped_defaults():
    """Every setting's value in a config loaded from an empty environment."""
    loaded = config.load_config({"HOME": "/home/example"})
    return {setting.key: getattr(loaded, setting.key) for setting in config.SETTINGS}


def search_allowance(defaults):
    """The estimate's search allowance from the settings, or None with search off."""
    if not defaults["web_search"]:
        return None
    return costs.SearchAllowance(
        max_uses=defaults["web_search_max_uses"], max_results=defaults["web_search_max_results"],
        max_characters=defaults["web_search_max_characters"],
        step_overhead_tokens=defaults["web_search_step_overhead_tokens"],
        price_usd=defaults["web_search_price_usd"])


def estimate_at(defaults, package_bytes, models=PRICE_FIXTURE):
    chairman = defaults["chairman_model"]
    return costs.estimate_run(
        package_bytes=package_bytes,
        council_models=defaults["council_models"],
        chairman_model=chairman,
        checker_model=defaults["checker_model"] or chairman,
        checker_max_passes=defaults["checker_max_passes"],
        models=list(models),
        max_output_tokens=defaults["max_output_tokens"],
        answer_tokens=defaults["estimate_answer_tokens"],
        reasoning_multiplier=defaults["estimate_reasoning_multiplier"],
        bytes_per_token=defaults["estimate_bytes_per_token"],
        prompt_overhead_bytes=orchestrator.prompt_overhead_bytes(defaults["web_search"]),
        web_search=search_allowance(defaults))


def to_cents(amount):
    return str(amount.quantize(CENT, rounding=decimal.ROUND_HALF_UP))


def limit_reach(defaults):
    """The largest package size, in bytes, whose estimate the per-run limit
    lets through (a figure equal to the limit passes), rounded down to a
    thousand bytes. The estimate grows with the size, so a halving search
    finds the edge."""
    limit = decimal.Decimal(repr(defaults["per_run_limit_usd"]))
    low, high = 0, 1
    while estimate_at(defaults, high).total <= limit:
        low, high = high, high * 2
    while high - low > 1:
        middle = (low + high) // 2
        if estimate_at(defaults, middle).total <= limit:
            low = middle
        else:
            high = middle
    return low - low % REACH_STEP


def cost_problems(text, defaults):
    problems = []
    plain = " ".join(text.split())
    found = SHIPPED_ESTIMATE.findall(plain)
    if len(found) != 1:
        return ["the README has %d sentences giving the shipped estimate, not one" % len(found)]
    size, typical, at_cap = found[0]
    estimate = estimate_at(defaults, int(size.replace(",", "")))
    if not estimate.ok:
        return ["the shipped estimate cannot be computed: %s" % estimate.message]
    if (typical, at_cap) != (to_cents(estimate.total), to_cents(estimate.total_at_cap)):
        problems.append("the README gives the shipped estimate as $%s and $%s, but the defaults "
                        "give $%s and $%s" % (typical, at_cap, to_cents(estimate.total),
                                              to_cents(estimate.total_at_cap)))
    intro = INTRO_ESTIMATE.findall(plain)
    if intro != [to_cents(estimate.total)]:
        problems.append("the README's quick start does not give the shipped estimate, $%s, "
                        "exactly once" % to_cents(estimate.total))
    lineup = set(defaults["council_models"]) | {defaults["chairman_model"],
                                                defaults["checker_model"]}
    priced = PRICED_MODELS.findall(plain)
    if priced != [(COUNT_WORDS.get(len(lineup)), PRICE_DATE)]:
        problems.append("the README does not say the default preset's prices are for its %s "
                        "models on %s" % (COUNT_WORDS.get(len(lineup)), PRICE_DATE))
    if PRESETS_PRICE_DATE.findall(plain) != [PRICE_DATE]:
        problems.append("the README's presets section does not date its prices %s" % PRICE_DATE)
    reach = LIMIT_REACH.findall(plain)
    expected = limit_reach(defaults)
    if len(reach) != 1 or int(reach[0].replace(",", "")) != expected:
        problems.append("the README does not give the per-run limit's reach as about %s bytes"
                        % "{:,}".format(expected))
    members = len(defaults["council_models"])
    fee = (members * defaults["web_search_max_uses"]
           * decimal.Decimal(repr(defaults["web_search_price_usd"])))
    if SEARCH_FEE_SENTENCE.findall(plain) != [(_plain_money(fee), COUNT_WORDS.get(members))]:
        problems.append("the README does not give the search fee's cap as $%s for %s members"
                        % (_plain_money(fee), COUNT_WORDS.get(members)))
    return problems


def _plain_money(amount):
    text = format(amount, "f")
    return text.rstrip("0").rstrip(".") if "." in text else text


def key_length_problems(text):
    found = KEY_LENGTH_SENTENCE.findall(" ".join(text.split()))
    if not found:
        return ["the README does not give the shortest usable key length"]
    problems = ["the README gives the shortest key length as %s, but the gate uses %d"
                % (number, gate.MIN_KEY_LENGTH)
                for number in found if int(number) != gate.MIN_KEY_LENGTH]
    cells = settings_rows(text).get(KEY_SETTING) or []
    wanted = KEY_LENGTH_CELL % gate.MIN_KEY_LENGTH
    if len(cells) <= ALLOWED_COLUMN or cells[ALLOWED_COLUMN] != wanted:
        problems.append("the settings table does not allow %s %r" % (KEY_SETTING, wanted))
    return problems


def bound_text(value):
    """A bound as the README writes it: 1.0 as 1, 0.5 as 0.5."""
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value)


def allowed_cell_problem(setting, cell):
    """None when a numeric setting's Allowed cell states the code's bounds,
    else a problem sentence."""
    if setting.minimum is not None:
        low = bound_text(setting.minimum)
    elif setting.above is not None:
        low = "above " + bound_text(setting.above)
    else:
        return "%s has no lower bound in the code" % setting.key
    if setting.maximum is not None:
        joint = " to " if setting.minimum is not None else ", at most "
        head, rest_form = low + joint + bound_text(setting.maximum), WORDS_AFTER_BOUNDS
    elif setting.minimum is not None:
        head, rest_form = low, WORDS_AFTER_MINIMUM
    else:
        head, rest_form = low, WORDS_AFTER_BOUNDS
    if cell is None or not cell.startswith(head) or not rest_form.fullmatch(cell[len(head):]):
        return ("the settings table allows %s %r, but the code's bounds read %r"
                % (setting.key, cell, head))
    return None


def settings_rows(text):
    section = readme_sections(text).get(SETTINGS_HEADING) or ""
    return {cells[0].strip("`"): cells for cells in table_rows(section)}


def allowed_column_problems(text):
    rows = settings_rows(text)
    problems = []
    for setting in config.SETTINGS:
        if setting.kind not in NUMERIC_KINDS:
            continue
        cells = rows.get(setting.key) or []
        cell = cells[ALLOWED_COLUMN] if len(cells) > ALLOWED_COLUMN else None
        problem = allowed_cell_problem(setting, cell)
        if problem:
            problems.append(problem)
    return problems


def setting_named(key):
    return next(setting for setting in config.SETTINGS if setting.key == key)


def prose_figure_problems(text, manifest):
    plain = " ".join(text.split())
    options = manifest.get("userConfig") or {}
    problems = []
    stated = set()
    for key, figure in PROSE_DEFAULT.findall(plain):
        stated.add(key)
        default = shipped_defaults().get(key)
        if default is None or decimal.Decimal(figure.replace(",", "")) != decimal.Decimal(
                str(default)):
            problems.append("the README gives %s the default %s, but the manifest's is %r"
                            % (key, figure, default))
    for key, low, high in PROSE_ALLOWED.findall(plain):
        setting = setting_named(key)
        if (low, high) != (bound_text(setting.minimum), bound_text(setting.maximum)):
            problems.append("the README allows %s %s to %s, but the code allows %s to %s"
                            % (key, low, high, setting.minimum, setting.maximum))
    for key in PROSE_DEFAULTS_STATED:
        if key not in stated:
            problems.append("the README's prose does not state the default of %s" % key)
    return problems


def preset_values(preset):
    return {"council_models": preset.council_models, "chairman_model": preset.chairman_model,
            "checker_model": preset.checker_model, "reasoning_effort": preset.reasoning_effort,
            "per_run_limit_usd": preset.per_run_limit_usd, "web_search": preset.web_search}


def preset_table_problems(text, presets, defaults):
    """The README's preset table against the code's table, cell by cell."""
    section = readme_sections(text).get(PRESETS_HEADING)
    if section is None:
        return ["the README has no presets section"]
    rows = {}
    for cells in table_rows(section):
        rows[cells[0].strip("`")] = cells
    problems = []
    if sorted(rows) != sorted(preset.name for preset in presets):
        problems.append("the README's preset table lists %s, not the code's presets"
                        % ", ".join(sorted(rows)))
    for preset in presets:
        cells = rows.get(preset.name)
        if cells is None:
            continue
        values = dict(defaults, **preset_values(preset))
        estimate = estimate_at(values, PRESET_PACKAGE_BYTES)
        expected = [
            "`%s`" % preset.name,
            ", ".join("`%s`" % model_id for model_id in preset.council_models),
            "`%s`" % preset.chairman_model,
            "`%s`" % preset.checker_model,
            "`%s`" % preset.reasoning_effort if preset.reasoning_effort else NO_EFFORT_CELL,
            SEARCH_ON_CELL if preset.web_search else SEARCH_OFF_CELL,
            "$" + to_cents(decimal.Decimal(repr(preset.per_run_limit_usd))),
            "$" + to_cents(estimate.total),
            "$" + to_cents(estimate.total_at_cap),
        ]
        if cells != expected:
            problems.append("the README's row for %s is %r, but the code gives %r"
                            % (preset.name, cells, expected))
    return problems


def paid_call_counts(defaults):
    """(fewest at the defaults, most at the defaults, most at the highest pass
    limit). Fewest is one checker pass; most is the default pass limit; the
    last is the highest pass limit. At four council models, a default of four
    passes and a highest of six: 2 x 4 + 1 + 1 + 1 = 11, 2 x 4 + 1 + 4 + 1 =
    14, 2 x 4 + 1 + 6 + 1 = 16."""
    fixed = (CALLS_PER_COUNCIL_MODEL * len(defaults["council_models"]) + CHAIRMAN_CALLS
             + SECOND_LOOK_CALLS)
    return (fixed + FIRST_CHECKER_PASS, fixed + defaults[PASSES_KEY],
            fixed + setting_named(PASSES_KEY).maximum)


def paid_call_problems(text, defaults):
    plain = " ".join(text.split())
    fewest, most, most_at_highest = paid_call_counts(defaults)
    expected = [(str(fewest), str(most))]
    if PAID_CALLS_SENTENCE.findall(plain) != expected:
        return ["the README does not give the paid calls at the defaults as %d or %d"
                % (fewest, most)]
    expected = [(str(setting_named(PASSES_KEY).maximum), str(most_at_highest))]
    if MOST_PASSES_SENTENCE.findall(plain) != expected:
        return ["the README does not give the paid calls at the highest pass limit as %d"
                % most_at_highest]
    return []


def word_for_word_problems(text):
    return ["the README does not carry %s word for word" % label
            for label, wanted in WORD_FOR_WORD if wanted not in text]


def statement_problems(text):
    sections = {heading: " ".join(body.split())
                for heading, body in readme_sections(text).items()}
    plain = " ".join(text.split())
    problems = ["the README's section %r does not say %r" % (heading, phrase)
                for heading, phrase in REQUIRED_STATEMENTS
                if phrase not in sections.get(heading, "")]
    problems.extend("the README says %r" % phrase for phrase in FLAT_STATEMENTS if phrase in plain)
    return problems


def heading_problems(text):
    lines = set(line.rstrip() for line in text.split("\n"))
    return ["the README has no heading %r" % heading
            for heading in REQUIRED_HEADINGS if heading not in lines]


def text_problems(label, text):
    problems = ["%s holds %s: %r" % (label, what, pattern.search(text).group(0))
                for what, pattern in PUBLIC_PATTERNS if pattern.search(text)]
    if EM_DASH in text:
        problems.append("%s holds an em-dash" % label)
    return problems


def public_text_problems(root):
    problems = []
    for parts in (README_FILE, CHANGELOG_FILE, MANIFEST_FILE, MARKETPLACE_FILE, SKILL_FILE):
        text = read_text(root, parts)
        if text is None:
            if parts != CHANGELOG_FILE:
                problems.append("%s is missing" % "/".join(parts))
            continue
        problems.extend(text_problems("/".join(parts), text))
    return problems


def version_problems(root):
    manifest = read_json(root, MANIFEST_FILE) or {}
    version = manifest.get(VERSION_KEY)
    problems = []
    if not isinstance(version, str) or not SEMVER.fullmatch(version):
        return ["the manifest's version %r is not a semantic version" % (version,)]
    market = read_json(root, MARKETPLACE_FILE)
    if market is not None and VERSION_KEY in set(keys_at_any_depth(market)):
        problems.append("the marketplace file holds a version")
    changelog = read_text(root, CHANGELOG_FILE)
    if changelog is None:
        if not FIRST_SERIES.fullmatch(version):
            problems.append("the manifest is at %s, which needs a CHANGELOG.md" % version)
        return problems
    sections = CHANGELOG_SECTION.findall(changelog)
    if any(name.strip().lower() == UNRELEASED for name, _ in sections):
        problems.append("the changelog has an Unreleased section")
    if not sections or sections[0][0] != version:
        problems.append("the changelog's first section is not for the manifest's version %s"
                        % version)
    else:
        date = SECTION_DATE.fullmatch(sections[0][1])
        try:
            datetime.date(*(int(part) for part in date.group(1).split("-")))
        except (AttributeError, ValueError):
            problems.append("the changelog's section for %s has no real date in the form "
                            "' - YYYY-MM-DD'" % version)
    if sum(1 for name, _ in sections if name == version) != 1:
        problems.append("the changelog does not have exactly one section for %s" % version)
    if not re.search(r"(?m)^\[%s\]: \S+" % re.escape(version), changelog):
        problems.append("the changelog has no link line for %s" % version)
    return problems


def manifest_problems(root):
    manifest = read_json(root, MANIFEST_FILE) or {}
    problems = []
    author = manifest.get("author")
    if not isinstance(author, dict) or author.get("name") != AUTHOR_NAME:
        problems.append("the manifest's author is not named %r" % AUTHOR_NAME)
    elif EMAIL_KEY in author:
        problems.append("the manifest's author holds an e-mail address")
    hosts = (manifest.get("network") or {}).get("hosts")
    if hosts != [openrouter.ALLOWED_HOST]:
        problems.append("the manifest declares the hosts %r, but the OpenRouter client allows "
                        "only %r" % (hosts, openrouter.ALLOWED_HOST))
    for field in FIELDS_NOT_SHIPPED:
        if field in manifest:
            problems.append("the manifest holds the field %r" % field)
    return problems


def hook_entry_problems(root):
    hooks = (read_json(root, HOOKS_FILE) or {}).get("hooks")
    if hooks != EXPECTED_HOOKS:
        return ["the hook entries differ from the expected ones: %s"
                % json.dumps(hooks, sort_keys=True)]
    return []


def hook_commands(root):
    hooks = (read_json(root, HOOKS_FILE) or {}).get("hooks") or {}
    return [handler["command"] for event in sorted(hooks) for entry in hooks[event]
            for handler in entry["hooks"]]


def run_hook_command(command, plugin_root, data, expand):
    """Run one hook command through /bin/sh -c the way a hook runs: with the
    placeholder replaced in the text when `expand` is true, or set as an
    environment variable for the shell to expand. Empty standard input, a
    scratch plugin data folder and no key."""
    env = {"PATH": os.environ.get("PATH", ""), "HOME": data, "CLAUDE_PLUGIN_DATA": data}
    if expand:
        command = command.replace(PLACEHOLDER, plugin_root)
    else:
        env["CLAUDE_PLUGIN_ROOT"] = plugin_root
    return subprocess.run(["/bin/sh", "-c", command], input=b"", stdout=subprocess.PIPE,
                          stderr=subprocess.PIPE, env=env, cwd=data,
                          timeout=HOOK_TIMEOUT_SECONDS)


# -- Test cases ------------------------------------------------------------


class ScratchCase(unittest.TestCase):
    def copy(self):
        """A scratch copy of the plugin's files, without the tests and the
        repository's history."""
        base = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, base, True)
        root = os.path.join(base, "plugin")
        shutil.copytree(REPO_ROOT, root, ignore=shutil.ignore_patterns(
            ".git", "__pycache__", "tests"))
        return root

    def assert_plant_fails(self, check, plant):
        root = self.copy()
        self.assertEqual(check(root), [], "the copy fails before the plant")
        plant(root)
        self.assertNotEqual(check(root), [], "the planted fault was not caught")


class TestMarketplaceFile(ScratchCase):
    def test_the_repository_passes(self):
        self.assertEqual(marketplace_problems(REPO_ROOT), [])

    def test_the_install_id(self):
        market = read_json(REPO_ROOT, MARKETPLACE_FILE)
        self.assertEqual("%s@%s" % (market["plugins"][0]["name"], market["name"]),
                         "llm-council@rux-eth")

    def test_entry_named_differently_from_the_manifest_is_caught(self):
        self.assert_plant_fails(marketplace_problems, lambda r: edit_json(
            r, MARKETPLACE_FILE, lambda m: m["plugins"][0].update(name="llm_council")))

    def test_version_in_the_entry_is_caught(self):
        self.assert_plant_fails(marketplace_problems, lambda r: edit_json(
            r, MARKETPLACE_FILE, lambda m: m["plugins"][0].update(version="0.0.1")))

    def test_owner_removed_is_caught(self):
        self.assert_plant_fails(marketplace_problems, lambda r: edit_json(
            r, MARKETPLACE_FILE, lambda m: m.pop("owner")))

    def test_component_field_in_the_entry_is_caught(self):
        self.assert_plant_fails(marketplace_problems, lambda r: edit_json(
            r, MARKETPLACE_FILE, lambda m: m["plugins"][0].update(skills=["./skills"])))

    def test_source_other_than_the_root_is_caught(self):
        self.assert_plant_fails(marketplace_problems, lambda r: edit_json(
            r, MARKETPLACE_FILE, lambda m: m["plugins"][0].update(source="./plugin")))

    def test_invalid_json_is_caught(self):
        self.assert_plant_fails(marketplace_problems, lambda r: write_text(
            r, MARKETPLACE_FILE, "{\"name\": \"rux-eth\",\n"))


class TestInstallLines(ScratchCase):
    def test_the_repository_passes(self):
        self.assertEqual(install_problems(REPO_ROOT), [])

    def test_the_lines_built_from_the_files(self):
        # The marketplace rux-eth with the entry llm-council gives these six.
        self.assertEqual(install_lines(REPO_ROOT), (
            "claude plugin marketplace add rux-eth/llm-council",
            "claude plugin install llm-council@rux-eth",
            "/plugin marketplace add rux-eth/llm-council",
            "/plugin install llm-council@rux-eth",
            "claude plugin marketplace update rux-eth",
            "claude plugin update llm-council@rux-eth",
        ))

    def test_readme_without_the_install_lines_is_caught(self):
        def plant(root):
            text = read_text(root, README_FILE)
            write_text(root, README_FILE, "\n".join(
                line for line in text.split("\n") if "plugin install" not in line))
        self.assert_plant_fails(install_problems, plant)

    def test_marketplace_renamed_without_the_readme_is_caught(self):
        self.assert_plant_fails(install_problems, lambda r: edit_json(
            r, MARKETPLACE_FILE, lambda m: m.update(name="rux")))


class TestSettingsTable(ScratchCase):
    def test_the_repository_passes(self):
        self.assertEqual(settings_problems(REPO_ROOT), [])

    def test_default_cells_by_hand(self):
        self.assertEqual(default_cell({"type": "number", "default": 1.0}), "`1.0`")
        self.assertEqual(default_cell({"type": "number", "default": 20}), "`20`")
        self.assertEqual(default_cell({"type": "boolean", "default": True}), "`true`")
        self.assertEqual(default_cell({"type": "string", "default": "~/x"}), "`~/x`")
        self.assertEqual(default_cell({"type": "string", "multiple": True, "default": ["a/b", "c/d"]}),
                         "`a/b`, `c/d`")
        self.assertEqual(default_cell({"type": "string", "sensitive": True, "required": True}),
                         "none (required)")
        self.assertEqual(default_cell({"type": "string"}), "empty")

    def test_the_key_and_the_checker_model_have_no_default(self):
        rows = {cells[0]: cells for cells in table_rows(
            readme_sections(read_text(REPO_ROOT, README_FILE))[SETTINGS_HEADING])}
        self.assertEqual(rows["`openrouter_api_key`"][1], "none (required)")
        self.assertEqual(rows["`checker_model`"][1], "the preset's")
        self.assertEqual(rows["`preset`"][1], "`balanced`")
        for key in GOVERNED_KEYS:
            self.assertEqual(rows["`%s`" % key][1], "the preset's")

    def test_setting_added_to_the_manifest_only_is_caught(self):
        self.assert_plant_fails(settings_problems, lambda r: edit_json(
            r, MANIFEST_FILE, lambda m: m["userConfig"].update(new_setting={
                "type": "number", "title": "New", "description": "New.", "default": 1})))

    def test_default_changed_in_the_manifest_only_is_caught(self):
        self.assert_plant_fails(settings_problems, lambda r: edit_json(
            r, MANIFEST_FILE, lambda m: m["userConfig"]["staleness_days"].update(default=45)))

    def test_setting_removed_from_the_manifest_only_is_caught(self):
        self.assert_plant_fails(settings_problems, lambda r: edit_json(
            r, MANIFEST_FILE, lambda m: m["userConfig"].pop("details_max_chars")))


class TestCostFigures(unittest.TestCase):
    def test_the_estimate_by_hand(self):
        # A 2,000-byte package, 4 bytes a token, 1,500-token answers billed 3
        # times over (4,500 output tokens a call), cap 8,000, two checker
        # passes. Council: $8/$40, $2/$10, $2/$10, $2/$6 per million; the
        # chairman and checker at $2/$10. Prompt overheads in bytes: answer
        # 440, review 1,023, chairman 1,569, checker pass 1,431, second look 1,084.
        # Prompt tokens: answer ceil(2440/4) = 610; review ceil(3023/4) = 756
        # + 3 x 1500 = 5256; chairman ceil(3569/4) = 893 + 4 x 1500 + 4 x 1500
        # = 12893; checker pass ceil(3431/4) = 858; second look ceil(3084/4)
        # = 771 + 4 x 1500 = 6771.
        # Input: 610 x 14e-6 = 0.00854; 5256 x 14e-6 = 0.073584; 12893 x 2e-6
        # = 0.025786; 2 x 858 x 2e-6 = 0.003432; 6771 x 2e-6 = 0.013542; sum
        # 0.124884. Output at 4,500: 2 x 4500 x 66e-6 + 4 x 4500 x 10e-6 =
        # 0.594 + 0.18 = 0.774. Total 0.898884. At the cap of 8,000: 2 x 8000
        # x 66e-6 + 4 x 8000 x 10e-6 = 1.056 + 0.32 = 1.376; total 1.500884.
        estimate = costs.estimate_run(
            package_bytes=2000,
            council_models=("~openai/gpt-astra-latest", "~google/gemini-pro-latest",
                            "~anthropic/claude-sonnet-latest", "~x-ai/grok-latest"),
            chairman_model="~google/gemini-pro-latest", checker_model="~google/gemini-pro-latest",
            checker_max_passes=2, models=list(PRICE_FIXTURE), max_output_tokens=8000,
            answer_tokens=1500, reasoning_multiplier=3, bytes_per_token=4,
            prompt_overhead_bytes={"answer": 440, "review": 1023, "chairman": 1569,
                                   "checker_pass": 1431, "second_look": 1084})
        self.assertEqual(estimate.paid_calls, 12)
        self.assertEqual(estimate.total, decimal.Decimal("0.898884"))
        self.assertEqual(estimate.total_at_cap, decimal.Decimal("1.500884"))

    def test_the_price_fixture_covers_the_shipped_models(self):
        defaults = shipped_defaults()
        wanted = set(defaults["council_models"]) | {defaults["chairman_model"],
                                                    defaults["checker_model"]}
        self.assertEqual(wanted, DEFAULT_LINEUP_IDS)
        self.assertLessEqual(wanted, set(entry["id"] for entry in PRICE_FIXTURE))
        self.assertEqual(len(PRICE_FIXTURE), 14)

    def test_the_readme_figures_equal_the_estimate(self):
        self.assertEqual(cost_problems(read_text(REPO_ROOT, README_FILE), shipped_defaults()), [])

    def test_the_figures_at_todays_defaults(self):
        # The default preset is balanced, with web search on. 2,000 bytes is
        # 500 tokens. Without search and with no prompt overhead: input,
        # answers 500 x (2+1.5+2+4)e-6 = 0.00475; reviews (500 + 3 x 1500) x
        # 9.5e-6 = 0.0475; chairman (Opus) (500 + 8 x 1500) x 4e-6 = 0.05;
        # second look (500 + 4 x 1500) x 2e-6 = 0.013; four passes 4 x 500 x
        # 2e-6 = 0.004; 0.11925 in all. Output, 1500 x 3 = 4500 tokens a call:
        # members 2 x 4500 x (10+7.5+10+20)e-6 = 0.4275; chairman 4500 x 20e-6 =
        # 0.09; second look and four passes 5 x 4500 x 10e-6 = 0.225; 0.7425.
        # Total 0.86175. Search, at 3 searches of 5 results of 2,000
        # characters and 1,300 tokens a step: each answer reads 4 x (500 +
        # 1300) + ceil(10000 / 4) x 6 = 22200 tokens instead of 500, 21700 x
        # 9.5e-6 = 0.20615 more, and the fee is 4 x 3 x 0.007 = 0.084; 1.1519.
        # The prompt overheads (the answer's prompt adds 667 bytes with the
        # search paragraph, which makes each searched answer 22868 tokens,
        # 668 more than 22200, x 9.5e-6 = 0.0063;
        # the other calls' about 0.0073) add about 0.0136: 1.17 to the cent.
        # At the cap of 16,000: 2 x 16000 x 47.5e-6 = 1.52, 16000 x 20e-6 =
        # 0.32, 5 x 16000 x 10e-6 = 0.8; 2.64 + 0.11925 + 0.20615 + 0.084 +
        # 0.0136 = 3.06. The reach: each byte more adds a quarter token to the
        # ten other calls, whose input prices sum to 9.5e-6 + 4e-6 + 2e-6 + 4 x
        # 2e-6 = 23.5e-6 a token, and one token to each answer (read at four
        # steps), 9.5e-6; 15.375e-6 a byte in all, so the $2 limit is reached
        # about (2.00 - 1.1655) / 15.375e-6 = 54,000 bytes above 2,000, near
        # 56,300, which rounds down to 56,000.
        defaults = shipped_defaults()
        self.assertIs(defaults["web_search"], True)
        estimate = estimate_at(defaults, 2000)
        self.assertEqual((to_cents(estimate.total), to_cents(estimate.total_at_cap)),
                         ("1.17", "3.06"))
        self.assertEqual(limit_reach(defaults), 56000)
        self.assertEqual(estimate.search_fee, decimal.Decimal("0.084"))

    def test_the_figures_with_search_off(self):
        # The same lineup with search off is the figure of the version before:
        # 0.86175 + about 0.0083 of prompt overheads = 0.87; at the cap 2.64 +
        # 0.11925 + 0.0083 = 2.77.
        defaults = dict(shipped_defaults(), web_search=False)
        estimate = estimate_at(defaults, 2000)
        self.assertEqual((to_cents(estimate.total), to_cents(estimate.total_at_cap)),
                         ("0.87", "2.77"))

    def test_the_search_fee_changed_in_the_code_only_is_caught(self):
        for change in (dict(web_search_price_usd=0.005), dict(web_search_max_uses=2)):
            with self.subTest(change=change):
                defaults = dict(shipped_defaults(), **change)
                self.assertNotEqual(cost_problems(read_text(REPO_ROOT, README_FILE), defaults),
                                    [])

    def test_answer_length_changed_without_the_readme_is_caught(self):
        defaults = dict(shipped_defaults(), estimate_answer_tokens=1600)
        self.assertNotEqual(cost_problems(read_text(REPO_ROOT, README_FILE), defaults), [])

    def test_the_default_lineup_has_six_models(self):
        # Four members, the chairman and the checker, none of them twice.
        defaults = shipped_defaults()
        self.assertEqual(len(set(defaults["council_models"]) | {
            defaults["chairman_model"], defaults["checker_model"]}), 6)

    def test_each_stale_cost_statement_is_caught(self):
        text = read_text(REPO_ROOT, README_FILE)
        for old, new in (
                ("is estimated at $1.17 for a short question",
                 "is estimated at $0.87 for a short question"),
                ("so the search fee is at most $0.084 a run",
                 "so the search fee is at most $0.063 a run"),
                ("for its six models on", "for its five models on"),
                ("for its six models on 2026-11-30;", "for its six models on 2026-11-28;"),
                ("at the prices OpenRouter listed on 2026-11-30,",
                 "at the prices OpenRouter listed on 2026-11-28,")):
            with self.subTest(plant=new):
                self.assertNotEqual(cost_problems(changed(text, old, new), shipped_defaults()),
                                    [])

    def test_the_two_price_fixtures_agree(self):
        # The preset tests keep their own hand-written price list; a price
        # changed in one file only would let two tests disagree in silence.
        import test_presets
        fixture = {entry["id"]: (entry["pricing"]["prompt"], entry["pricing"]["completion"])
                   for entry in PRICE_FIXTURE}
        self.assertEqual(fixture, test_presets.PRICES)

    def test_a_measured_line_is_not_read_as_the_estimate(self):
        text = read_text(REPO_ROOT, README_FILE) + (
            "\n" + MEASURED_FORM + "2026-12-01: one run cost $0.75 for 11 paid calls.\n")
        self.assertEqual(cost_problems(text, shipped_defaults()), [])

    def test_a_second_estimate_sentence_is_caught(self):
        text = read_text(REPO_ROOT, README_FILE)
        sentence = SHIPPED_ESTIMATE.search(" ".join(text.split())).group(0)
        self.assertNotEqual(cost_problems(text + "\n" + sentence + "\n", shipped_defaults()), [])

    def test_the_key_length_is_the_gates(self):
        self.assertEqual(key_length_problems(read_text(REPO_ROOT, README_FILE)), [])
        changed = read_text(REPO_ROOT, README_FILE).replace(
            "key shorter than %d characters" % gate.MIN_KEY_LENGTH, "key shorter than 40 characters")
        self.assertNotEqual(key_length_problems(changed), [])


class TestPublicText(ScratchCase):
    def test_the_repository_passes(self):
        self.assertEqual(public_text_problems(REPO_ROOT), [])

    def test_every_planted_line_is_caught(self):
        for line in PLANTED_LINES:
            with self.subTest(line=line):
                self.assertNotEqual(text_problems("a planted line", line), [])

    def test_no_clean_line_is_caught(self):
        for line in CLEAN_LINES:
            with self.subTest(line=line):
                self.assertEqual(text_problems("a clean line", line), [])

    def test_pr_number_in_a_changelog_is_caught(self):
        self.assert_plant_fails(public_text_problems, lambda r: write_text(
            r, CHANGELOG_FILE, "# Changelog\n\n## [0.0.1] - 2026-11-28\n\n### Added\n\n"
                               "- The gate %s.\n" % PLANTED_PR_NUMBER))

    def test_private_path_in_the_readme_is_caught(self):
        self.assert_plant_fails(public_text_problems, lambda r: write_text(
            r, README_FILE, read_text(r, README_FILE) + "\nSee %s.\n" % PLANTED_PATH))

    def test_question_id_in_the_readme_is_caught(self):
        self.assert_plant_fails(public_text_problems, lambda r: write_text(
            r, README_FILE, read_text(r, README_FILE) + "\nThe defaults follow %s.\n" % PLANTED_QUESTION_ID))

    def test_lower_case_id_in_the_readme_is_caught(self):
        self.assert_plant_fails(public_text_problems, lambda r: write_text(
            r, README_FILE, read_text(r, README_FILE) + "\nThe defaults follow %s.\n"
            % PLANTED_LOWER_CASE_ID))

    def test_em_dash_in_the_readme_is_caught(self):
        self.assert_plant_fails(public_text_problems, lambda r: write_text(
            r, README_FILE, read_text(r, README_FILE) + "\nOne " + EM_DASH + " two.\n"))


class TestVersions(ScratchCase):
    CHANGELOG = ("# Changelog\n\n## [0.1.0] - 2026-12-01\n\n### Added\n\n- The council.\n\n"
                 "[0.1.0]: https://example.com/tree/v0.1.0\n")

    def set_version(self, root, version):
        edit_json(root, MANIFEST_FILE, lambda m: m.update(version=version))

    def test_the_repository_passes(self):
        self.assertEqual(version_problems(REPO_ROOT), [])

    def test_a_release_with_its_changelog_passes(self):
        root = self.copy()
        self.set_version(root, "0.1.0")
        write_text(root, CHANGELOG_FILE, self.CHANGELOG)
        self.assertEqual(version_problems(root), [])

    def test_release_without_a_changelog_is_caught(self):
        # The repository's version has its changelog; removing it is caught.
        self.assert_plant_fails(version_problems,
                                lambda r: os.remove(path_of(r, CHANGELOG_FILE)))

    def test_changelog_ahead_of_the_manifest_is_caught(self):
        self.assert_plant_fails(version_problems, lambda r: self.set_version(r, "0.0.6"))

    def test_unreleased_section_is_caught(self):
        def plant(root):
            self.set_version(root, "0.1.0")
            write_text(root, CHANGELOG_FILE, self.CHANGELOG.replace(
                "## [0.1.0]", "## [Unreleased]\n\n## [0.1.0]"))
        self.assert_plant_fails(version_problems, plant)

    def test_impossible_date_is_caught(self):
        def plant(root):
            self.set_version(root, "0.1.0")
            write_text(root, CHANGELOG_FILE, self.CHANGELOG.replace("2026-12-01", "2026-13-01"))
        self.assert_plant_fails(version_problems, plant)

    def test_missing_link_line_is_caught(self):
        def plant(root):
            self.set_version(root, "0.1.0")
            write_text(root, CHANGELOG_FILE, self.CHANGELOG.split("[0.1.0]: ")[0])
        self.assert_plant_fails(version_problems, plant)

    def test_version_that_is_not_semver_is_caught(self):
        self.assert_plant_fails(version_problems, lambda r: self.set_version(r, "0.1"))


class TestManifestFields(ScratchCase):
    def test_the_repository_passes(self):
        self.assertEqual(manifest_problems(REPO_ROOT), [])

    def test_another_host_is_caught(self):
        self.assert_plant_fails(manifest_problems, lambda r: edit_json(
            r, MANIFEST_FILE, lambda m: m.update(network={"hosts": ["api.openrouter.ai"]})))

    def test_email_in_the_author_is_caught(self):
        self.assert_plant_fails(manifest_problems, lambda r: edit_json(
            r, MANIFEST_FILE, lambda m: m["author"].update(email=PLANTED_EMAIL)))

    def test_license_field_is_caught(self):
        self.assert_plant_fails(manifest_problems, lambda r: edit_json(
            r, MANIFEST_FILE, lambda m: m.update(license="MIT")))


class TestHookCommands(ScratchCase):
    def test_the_repository_passes(self):
        self.assertEqual(hook_entry_problems(REPO_ROOT), [])

    def test_quotes_removed_is_caught(self):
        self.assert_plant_fails(hook_entry_problems, lambda r: replace_text(
            r, HOOKS_FILE, '\\"${CLAUDE_PLUGIN_ROOT}/hooks/gate.py\\" pre-tool-use',
            "${CLAUDE_PLUGIN_ROOT}/hooks/gate.py pre-tool-use"))

    def test_on_failure_removed_is_caught(self):
        self.assert_plant_fails(hook_entry_problems, lambda r: edit_json(
            r, HOOKS_FILE, lambda h: h["hooks"]["PreToolUse"][0]["hooks"][0].pop("onFailure")))

    def hook_folders(self):
        base = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, base, True)
        plugin_root = os.path.join(base, FOLDER_WITH_SPACE)
        shutil.copytree(REPO_ROOT, plugin_root, ignore=shutil.ignore_patterns(
            ".git", "__pycache__", "tests"))
        data = os.path.join(base, "data")
        os.mkdir(data)
        return plugin_root, data

    def test_each_command_reaches_the_gate_from_a_folder_with_a_space(self):
        plugin_root, data = self.hook_folders()
        commands = hook_commands(plugin_root)
        self.assertEqual(len(commands), 2)
        for command in commands:
            for expand in (True, False):
                with self.subTest(command=command, expand=expand):
                    proc = run_hook_command(command, plugin_root, data, expand)
                    self.assertNotIn(CANNOT_OPEN, proc.stderr)

    def test_the_unquoted_form_fails_from_a_folder_with_a_space(self):
        # The control: without the quotes the same run cannot open the script.
        plugin_root, data = self.hook_folders()
        for command in hook_commands(plugin_root):
            unquoted = command.replace('"', "")
            with self.subTest(command=unquoted):
                proc = run_hook_command(unquoted, plugin_root, data, True)
                self.assertIn(CANNOT_OPEN, proc.stderr)


class TestReadmeHeadings(ScratchCase):
    def test_the_repository_passes(self):
        self.assertEqual(heading_problems(read_text(REPO_ROOT, README_FILE)), [])

    def test_known_limits_heading_removed_is_caught(self):
        self.assert_plant_fails(lambda r: heading_problems(read_text(r, README_FILE)),
                                lambda r: replace_text(r, README_FILE,
                                                       "## Known limits of the permission prompt\n",
                                                       ""))


def readme_text():
    return read_text(REPO_ROOT, README_FILE)


def changed(text, old, new):
    if old not in text:
        raise AssertionError("the plant's text %r is not in the README" % old)
    return text.replace(old, new, 1)


class TestReadmeFigures(unittest.TestCase):
    def test_the_limits_bullet_states_the_manifests_cap(self):
        cap = read_json(REPO_ROOT, MANIFEST_FILE)["userConfig"]["max_output_tokens"]["default"]
        self.assertIn("the default cap is {:,} tokens".format(cap), readme_text())

    def test_the_allowed_column_follows_the_code(self):
        self.assertEqual(allowed_column_problems(readme_text()), [])

    def test_the_allowed_cells_by_hand(self):
        # Written from the code's bounds: minimum 1 and maximum 6; above 0.5
        # and maximum 1.0; minimum 2 with no maximum; above 0.
        rows = settings_rows(readme_text())
        self.assertEqual(rows["checker_max_passes"][ALLOWED_COLUMN], "1 to 6")
        self.assertTrue(rows["confidence_high_agreement"][ALLOWED_COLUMN].startswith(
            "above 0.5, at most 1"))
        self.assertEqual(rows["confidence_ranking_min_voters"][ALLOWED_COLUMN], "2 or more")
        self.assertEqual(rows["per_run_limit_usd"][ALLOWED_COLUMN], "above 0")
        self.assertEqual(rows["ticket_lifetime_seconds"][ALLOWED_COLUMN], "30 to 3600")

    def test_planted_allowed_cells_are_caught(self):
        for old, new in (("| `600` | 30 to 3600 |", "| `600` | 30 to 7200 |"),
                         ("| `3` | 2 to the number", "| `3` | 2 to 5, the number"),
                         ("| `2` | 2 or more |", "| `2` | 3 or more |"),
                         ("| the preset's | above 0 |", "| the preset's | above 1 |"),
                         ("| `0.75` | above 0.5, at most 1 |", "| `0.75` | above 0.5, at most 2 |"),
                         ("| `4` | 1 to 6 |", "| `4` | 1 to 6, or 7 |")):
            with self.subTest(plant=new):
                self.assertNotEqual(allowed_column_problems(changed(readme_text(), old, new)), [])

    def test_the_key_length_in_the_table_is_the_gates(self):
        self.assertEqual(KEY_LENGTH_CELL % gate.MIN_KEY_LENGTH, "41 characters or more")
        planted = changed(readme_text(), "| 41 characters or more |", "| 40 characters or more |")
        self.assertNotEqual(key_length_problems(planted), [])

    def test_the_prose_defaults_follow_the_manifest(self):
        manifest = read_json(REPO_ROOT, MANIFEST_FILE)
        self.assertEqual(prose_figure_problems(readme_text(), manifest), [])

    def test_planted_prose_figures_are_caught(self):
        manifest = read_json(REPO_ROOT, MANIFEST_FILE)
        for old, new in (("default $2.00,", "default $5.00,"),
                         ("default $20,", "default $50,"),
                         ("`ticket_lifetime_seconds`, default 600,",
                          "`ticket_lifetime_seconds`, default 900,"),
                         ("`run_lifetime_seconds`, default 3600,",
                          "`run_lifetime_seconds`, default 7200,"),
                         ("default 600, allowed 30 to 3600", "default 600, allowed 30 to 7200")):
            with self.subTest(plant=new):
                self.assertNotEqual(prose_figure_problems(changed(readme_text(), old, new),
                                                          manifest), [])

    def test_a_missing_prose_default_is_caught(self):
        manifest = read_json(REPO_ROOT, MANIFEST_FILE)
        planted = changed(readme_text(), "`monthly_limit_usd` setting, default $20,",
                          "`monthly_limit_usd` setting,")
        self.assertNotEqual(prose_figure_problems(planted, manifest), [])

    def test_the_paid_call_counts_by_hand(self):
        # 4 answers + 4 reviews + 1 chairman + 1 second look = 10, plus one
        # to four checker passes at the defaults (11 to 14) and six at the
        # highest pass limit (16).
        self.assertEqual(paid_call_counts(shipped_defaults()), (11, 14, 16))

    def test_the_counts_agree_with_the_estimate(self):
        defaults = shipped_defaults()
        _, most, most_at_highest = paid_call_counts(defaults)
        self.assertEqual(estimate_at(defaults, 2000).paid_calls, most)
        at_highest = dict(defaults, checker_max_passes=setting_named(PASSES_KEY).maximum)
        self.assertEqual(estimate_at(at_highest, 2000).paid_calls, most_at_highest)

    def test_the_readme_counts_follow_the_defaults(self):
        self.assertEqual(paid_call_problems(readme_text(), shipped_defaults()), [])

    def test_planted_counts_are_caught(self):
        for old, new in (("makes 11 to 14 paid calls", "makes 11 to 12 paid calls"),
                         ("a run makes up to 16.", "a run makes up to 13.")):
            with self.subTest(plant=new):
                self.assertNotEqual(paid_call_problems(changed(readme_text(), old, new),
                                                       shipped_defaults()), [])
        self.assertNotEqual(paid_call_problems(readme_text(), dict(
            shipped_defaults(), checker_max_passes=2)), [])


class TestReadmeWordForWord(unittest.TestCase):
    def test_the_repository_passes(self):
        self.assertEqual(word_for_word_problems(readme_text()), [])

    def test_each_text_removed_is_caught(self):
        for _, wanted in WORD_FOR_WORD:
            with self.subTest(text=wanted[:40]):
                self.assertNotEqual(word_for_word_problems(changed(readme_text(), wanted, "")), [])

    def test_one_word_changed_in_each_is_caught(self):
        for old, new in (("and the run spends money", "and the run costs money"),
                         ("the council tools refuse them", "the council tools reject them")):
            with self.subTest(plant=new):
                self.assertNotEqual(word_for_word_problems(changed(readme_text(), old, new)), [])


class TestReadmeStatements(unittest.TestCase):
    def test_the_repository_passes(self):
        self.assertEqual(statement_problems(readme_text()), [])

    def test_each_statement_removed_is_caught(self):
        text = " ".join(readme_text().split())
        for _, phrase in REQUIRED_STATEMENTS:
            with self.subTest(phrase=phrase):
                self.assertNotEqual(statement_problems(changed(text, phrase, "")), [])

    def test_the_esc_paragraph_removed_is_caught(self):
        lines = [line for line in readme_text().split("\n") if ESC_ANCHOR not in " ".join(
            line.split())]
        self.assertNotEqual(statement_problems("\n".join(lines)), [])

    def test_each_flat_statement_is_caught(self):
        for phrase in FLAT_STATEMENTS:
            with self.subTest(phrase=phrase):
                self.assertNotEqual(statement_problems(readme_text() + "\n" + phrase + "\n"), [])


# The vendors the shipped presets send the question and the package to, by the
# prefix of a model id, each with the name the README gives it. Written by
# hand: a preset that adds a vendor fails here until the README names it.
SENT_TO_HEADING = "## What is sent, and to whom"
VENDOR_NAMES = {"openai": "OpenAI", "google": "Google", "anthropic": "Anthropic",
                "meta": "Meta", "x-ai": "xAI"}


def vendors_of(presets):
    ids = set()
    for preset in presets:
        ids.update(preset.council_models)
        ids.update((preset.chairman_model, preset.checker_model))
    return set(model_id.split("/", 1)[0].lstrip("~") for model_id in ids)


def names_vendor(section, name):
    """Whether the section has the name as a word of its own."""
    return re.search(r"(?<![A-Za-z])%s(?![A-Za-z])" % re.escape(name), section) is not None


def vendor_problems(text, presets):
    section = " ".join(readme_sections(text).get(SENT_TO_HEADING, "").split())
    used = vendors_of(presets)
    problems = []
    for vendor in sorted(used):
        name = VENDOR_NAMES.get(vendor)
        if name is None:
            problems.append("the presets use the vendor %r, which has no name here" % vendor)
        elif not names_vendor(section, name):
            problems.append("the README's section %r does not name %s" % (SENT_TO_HEADING, name))
    for vendor, name in sorted(VENDOR_NAMES.items()):
        if vendor not in used and names_vendor(section, name):
            problems.append("the README's section %r names %s, which no preset sends to"
                            % (SENT_TO_HEADING, name))
    return problems


# The presets section lists the ids that are not aliases, each with the reason.
PINNED_ANCHOR = "- The ids without `~` name one model and stay on it"
BACKTICKED_ID = re.compile(r"`([^`\s]+/[^`\s]+)`")


def pinned_ids_of(presets):
    ids = set()
    for preset in presets:
        ids.update(preset.council_models)
        ids.update((preset.chairman_model, preset.checker_model))
    return set(model_id for model_id in ids if not model_id.startswith("~"))


def pinned_problems(text, presets):
    lines = [line for line in readme_sections(text).get(PRESETS_HEADING, "").split("\n")
             if line.startswith(PINNED_ANCHOR)]
    if len(lines) != 1:
        return ["the README's presets section has %d lines listing the ids that are not "
                "aliases, not one" % len(lines)]
    listed, wanted = set(BACKTICKED_ID.findall(lines[0])), pinned_ids_of(presets)
    if listed != wanted:
        return ["the README lists %s as the ids that are not aliases, but the presets have %s"
                % (sorted(listed), sorted(wanted))]
    return []


class TestVendorsNamed(unittest.TestCase):
    def test_the_repository_passes(self):
        self.assertEqual(vendor_problems(readme_text(), config.PRESETS), [])

    def test_the_shipped_vendors_by_hand(self):
        self.assertEqual(vendors_of(config.PRESETS),
                         {"openai", "google", "anthropic", "meta", "x-ai"})

    def test_each_vendor_dropped_from_the_readme_is_caught(self):
        for name in VENDOR_NAMES.values():
            with self.subTest(vendor=name):
                # Every mention in the section goes, not only the first.
                text = readme_text()
                section = readme_sections(text)[SENT_TO_HEADING]
                planted = text.replace(section, section.replace(name, ""))
                self.assertNotEqual(vendor_problems(planted, config.PRESETS), [])

    def test_a_new_vendor_in_the_code_only_is_caught(self):
        import dataclasses
        presets = tuple(dataclasses.replace(p, chairman_model="lab-q/new-model")
                        if p.name == "budget" else p for p in config.PRESETS)
        self.assertNotEqual(vendor_problems(readme_text(), presets), [])

    def test_a_name_inside_another_word_does_not_count(self):
        planted = changed(readme_text(), "Anthropic, Meta and xAI", "Anthropic and xAI (Metadata)")
        self.assertNotEqual(vendor_problems(planted, config.PRESETS), [])

    def test_a_vendor_no_preset_sends_to_is_caught(self):
        # With Meta's model replaced everywhere, the README still names Meta.
        import dataclasses
        presets = tuple(dataclasses.replace(p, council_models=tuple(
            "~openai/gpt-luna-latest" if m.startswith("meta/") else m for m in p.council_models))
            for p in config.PRESETS)
        self.assertNotIn("meta", vendors_of(presets))
        self.assertNotEqual(vendor_problems(readme_text(), presets), [])


class TestPinnedIdsListed(unittest.TestCase):
    def test_the_repository_passes(self):
        self.assertEqual(pinned_problems(readme_text(), config.PRESETS), [])

    def test_the_pinned_ids_by_hand(self):
        self.assertEqual(pinned_ids_of(config.PRESETS),
                         {"google/gemini-4-neon", "meta/muse-wonder",
                          "google/gemini-3.5-flash-lite", "x-ai/grok-4.3"})

    def test_an_id_dropped_from_the_line_is_caught(self):
        planted = changed(readme_text(), "and `meta/muse-wonder`, `google/gemini-3.5-flash-lite`",
                          "and `google/gemini-3.5-flash-lite`")
        self.assertNotEqual(pinned_problems(planted, config.PRESETS), [])

    def test_an_alias_added_to_the_line_is_caught(self):
        planted = changed(readme_text(), "`google/gemini-4-neon` because",
                          "`google/gemini-4-neon` and `~google/gemini-flash-latest` because")
        self.assertNotEqual(pinned_problems(planted, config.PRESETS), [])

    def test_a_member_pinned_in_the_code_only_is_caught(self):
        import dataclasses
        presets = tuple(dataclasses.replace(p, chairman_model="lab-q/pinned-model")
                        if p.name == "budget" else p for p in config.PRESETS)
        self.assertNotEqual(pinned_problems(readme_text(), presets), [])

    def test_the_line_removed_is_caught(self):
        lines = [line for line in readme_text().split("\n") if not line.startswith(PINNED_ANCHOR)]
        self.assertNotEqual(pinned_problems("\n".join(lines), config.PRESETS), [])


class TestPresetTable(unittest.TestCase):
    def test_the_repository_passes(self):
        self.assertEqual(preset_table_problems(readme_text(), config.PRESETS, shipped_defaults()),
                         [])

    def test_the_default_preset_estimates_by_hand(self):
        # karpathy at 2,000 bytes is the shipped estimate: $0.99 and $3.20.
        row = [cells for cells in table_rows(readme_sections(readme_text())[PRESETS_HEADING])
               if cells[0] == "`karpathy`"][0]
        self.assertEqual(row[7:], ["$0.99", "$3.20"])

    def test_a_member_changed_in_the_readme_only_is_caught(self):
        planted = changed(readme_text(), "`x-ai/grok-4.3`", "`x-ai/grok-4.2`")
        self.assertNotEqual(preset_table_problems(planted, config.PRESETS, shipped_defaults()), [])

    def test_a_limit_changed_in_the_code_only_is_caught(self):
        import dataclasses
        presets = tuple(dataclasses.replace(p, per_run_limit_usd=4.0) if p.name == "max" else p
                        for p in config.PRESETS)
        self.assertNotEqual(preset_table_problems(readme_text(), presets, shipped_defaults()), [])

    def test_the_default_preset_changed_in_the_code_only_is_caught(self):
        # The default is balanced; a code-only change to karpathy is caught.
        karpathy = [p for p in config.PRESETS if p.name == "karpathy"][0]
        defaults = dict(shipped_defaults(), preset="karpathy", **preset_values(karpathy))
        self.assertNotEqual(cost_problems(readme_text(), defaults), [])

    def test_a_row_missing_is_caught(self):
        lines = [line for line in readme_text().split("\n") if not line.startswith("| `max` |")]
        self.assertNotEqual(preset_table_problems("\n".join(lines), config.PRESETS,
                                                  shipped_defaults()), [])


if __name__ == "__main__":
    unittest.main()
