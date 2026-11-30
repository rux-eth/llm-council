"""Stdio tool server for the llm-council plugin.

Started as a script, not as a module:

    python3 -I ${CLAUDE_PLUGIN_ROOT}/backend/mcp_server.py

With -I, sys.path holds neither the working directory nor the script's
folder, and PYTHON* variables are ignored, so the first lines below put the
plugin root at the front of sys.path and every later import is absolute.

Speaks the Model Context Protocol handshake revision (2025-11-25) over
stdio: one JSON-RPC message per line on stdin and stdout, diagnostics on
stderr only. Handles initialize, ping, tools/list and tools/call, and the
notifications/initialized and notifications/cancelled notifications. Any
other request method gets a "method not found" error at once; other
notifications are ignored.

Four tools. council_start, council_check and council_run are the paid tools
(GATED_TOOL_NAMES): a call to one goes through the permission gate's ticket
check in backend/gate.py first, and reaches its handler only when the hook
issued a ticket for that very call. The handler hands the call to the
orchestration module (backend/orchestrator.py), which runs one paid call at a
time, and words the value it returns as the tool result: every line the code
wrote comes first, then the notice and every piece of model text, quoted; the
API key is replaced, and then the text is cut at details_max_chars.
council_details reads a saved run back; it is not gated, makes no paid call
and is answered on the reader thread.

The shipped entry point, main, builds the one real transport. A launcher
under tests/ calls serve_with with a fake one instead. Standard library only.
"""

import os
import sys

PLUGIN_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if sys.path[:1] != [PLUGIN_ROOT]:
    sys.path.insert(0, PLUGIN_ROOT)

import datetime  # noqa: E402
import json  # noqa: E402
import random  # noqa: E402
import threading  # noqa: E402
import time  # noqa: E402

from backend import checker, confidence, config, council, openrouter, orchestrator, storage  # noqa: E402
from backend.openrouter import REDACTION  # noqa: E402

try:
    from backend import gate as gate_module  # noqa: E402
except ImportError:  # a copy of this file without the gate module: every gated call is refused
    gate_module = None

# Protocol stdout is kept private; anything printed by mistake goes to stderr.
_PROTOCOL_OUT = sys.stdout.buffer
sys.stdout = sys.stderr

SERVER_NAME = "llm-council"
# Handshake revisions this server speaks, latest first. The first is returned
# when the client asks for one that is not listed.
SUPPORTED_PROTOCOL_VERSIONS = ("2025-11-25",)

MANIFEST_PATH = os.path.join(PLUGIN_ROOT, ".claude-plugin", "plugin.json")
API_KEY_OPTION = "openrouter_api_key"

# Test sessions only: when set, the method of every received message is
# appended to this file, with the full params for the methods listed below.
PROTOCOL_LOG_ENV = "LLM_COUNCIL_PROTOCOL_LOG"
LOGGED_PARAMS_METHODS = frozenset(("initialize", "server/discover"))

TOOL_START = "council_start"
TOOL_CHECK = "council_check"
TOOL_RUN = "council_run"
TOOL_DETAILS = "council_details"
# The paid tools. A call to one of these names passes the permission gate's
# ticket check before any handler runs.
GATED_TOOL_NAMES = (TOOL_START, TOOL_CHECK, TOOL_RUN)
TOOL_NAMES = GATED_TOOL_NAMES + (TOOL_DETAILS,)

# The arguments each tool takes, in the order the sentences name them.
TOOL_ARGUMENTS = {
    TOOL_START: ("package",),
    TOOL_CHECK: ("run_id", "package", "dont_know"),
    TOOL_RUN: ("run_id",),
    TOOL_DETAILS: ("section", "run_id", "item"),
}

GATE_MISSING_TEXT = (
    "The llm-council permission gate could not be loaded, so this council tool was refused. "
    "Nothing was run. Reinstall the llm-council plugin.")

# -- Sentences of this module --------------------------------------------------

BEFORE_HANDSHAKE_MESSAGE = (
    "The council tools cannot be called before the session's handshake with the "
    "llm-council tool server has completed, so nothing was run. Call the tool again once "
    "the server has started.")
DETAILS_SETTINGS_FAILED_MESSAGE = (
    "council_details could not read a saved run because the plugin's settings could not "
    "be loaded, so nothing was read. Fix the setting named here in the plugin's settings "
    "for llm-council, then call council_details again.")
RESULT_CUT_MESSAGE = (
    "This result was cut to {limit} characters (the details_max_chars setting); the quoted "
    "model text that did not fit can be read in full with council_details.")
PROGRESS_MESSAGE = "{done} of {total} paid calls done"
UNKNOWN_ARGUMENT_MESSAGE = (
    "The {tool} tool was sent an argument it does not take, so the call was refused and "
    "nothing was spent. It takes only: {allowed}.")
ARGUMENT_TYPE_MESSAGE = (
    "The argument {name} of council_details must be text, so the call was refused. Send it "
    "as text, or leave it out.")
RESULT_FAULT_MESSAGE = (
    "The llm-council tool server failed while putting this result together, because of an "
    "unexpected error ({error_type}). If this was a paid council tool, a paid call may have "
    "been made, so check the spend ledger and council_details before trying again; report "
    "the error type named here if it happens again.")
SETTINGS_UNAVAILABLE_MESSAGE = (
    "This llm-council call was refused because the plugin's settings could not be read. "
    "Nothing was run.")

# Code-written lines of a result. Every value put into one of them is a
# number, a code value checked against its fixed set, an id or a path from
# the settings, or a sentence the plugin wrote; model text goes only into
# the quoted tail.
LINE_RUN_ID = "Run id: {run_id}"
LINE_PASS = "Checker pass {number}: status {status}; verdict {verdict}; checker state {state}."
LINE_PASSES = "Checker passes used: {used} of {allowed}."
LINE_GAPS = ("Gaps found in this pass: {count}. Each is quoted below with the number "
             "that council_check's dont_know uses.")
LINE_NO_GAPS = "Gaps found in this pass: none."
LINE_SUFFICIENT = ("The checker found the context sufficient, so nothing is to be asked of "
                   "the user; the next step is council_run.")
LINE_OPEN = "Gaps still open: {count}, the gaps numbered {numbers} above, the most pressing first."
LINE_OPEN_NONE = "Gaps still open: none."
LINE_DONT_KNOW = ("Gaps the user does not know, closed for the rest of the run: {count}; each "
                  "is quoted below.")
LINE_LEADING = "Leading language found in this pass: {count} entries, quoted below."
LINE_LEADING_SOURCE = ("A flagged phrase inside a source's text is never reworded: move it to that "
                       "source's cut, put any position in stance_record and restate any fact it "
                       "holds in facts. A held-back source stays whole until the user confirms it.")
LINE_ADJUSTMENTS = ("Source labels the plugin changed: {count}; each submitted label and "
                    "reason is quoted below.")
LINE_ESTIMATE = "Estimate: {message}"
LINE_ESTIMATE_FIGURES = ("Estimate figures in US dollars: {total} for the whole run, {at_cap} "
                         "if every call used its full output allowance.")
LINE_PASS_REASON = "The checker pass's reason is quoted below."
LINE_STATUS = "Run status: {status}."
LINE_CONFIDENCE = "Confidence: {label}"
LINE_ANSWER = "The council's answer is quoted below."
LINE_DROPPED = "Models dropped from this run: {models}; each reason is quoted below."
LINE_STOP = "The reason the run stopped is quoted below."
LINE_COST_SO_FAR = "Cost so far: {cost}"
LINE_WEB_SEARCHES = "The council made {count} web searches."
LINE_WEB_SEARCHES_ONE = "The council made 1 web search."
LINE_WEB_SEARCH_DROPPED = ("OpenRouter refused the search tool for {count} members' calls, which "
                           "ran without search.")
LINE_WEB_SEARCH_DROPPED_ONE = ("OpenRouter refused the search tool for 1 member's call, which ran "
                               "without search.")
LINE_WEB_SEARCHES_UNKNOWN = ("The council could search the web; how many searches it made is "
                             "not known.")
LINE_COST = "Cost: {cost}"
LINE_SAVED = "Saved run: {path}"
UNKNOWN_VALUE = "unknown"

HEADING_ANSWER = "Answer:"
HEADING_GAP = "Gap {number} ({where}), what is needed:"
HEADING_GAP_WHY = "Gap {number}, why it matters:"
HEADING_DONT_KNOW = "Gap the user does not know ({index}), what is needed:"
HEADING_LEADING = "Leading language:"
HEADING_ADJUSTMENT_LABEL = "Source {source}, submitted label:"
HEADING_ADJUSTMENT_REASON = "Source {source}, why its label changed:"
HEADING_PASS_REASON = "Checker pass reason:"
HEADING_DROPPED = "Why {model} was dropped:"
HEADING_STOP = "Why the run stopped:"

# JSON-RPC 2.0 error codes.
PARSE_ERROR = -32700
INVALID_REQUEST = -32600
METHOD_NOT_FOUND = -32601
INVALID_PARAMS = -32602
INTERNAL_ERROR = -32603

_START = time.monotonic()

_RUN_ID_PROPERTY = {"type": "string", "description": "The run id exactly as council_start returned it."}
_PACKAGE_PROPERTY = {
    "type": "object",
    "description": ("The context package: the question, the facts, the sources with their "
                    "labels and dates, and optionally the held-back sources (past the "
                    "staleness limit; shown to the checker only), the options and the "
                    "stance record."),
}

TOOLS = [
    {
        "name": TOOL_START,
        "description": (
            "Start a council run: checks the context package, the model ids, the cost limits "
            "and the runs folder, then makes the first paid context check. Returns the run id, "
            "the gaps found and the cost estimate. Asks the user before it runs."),
        "inputSchema": {
            "type": "object",
            "properties": {"package": _PACKAGE_PROPERTY},
            "required": ["package"],
            "additionalProperties": False,
        },
    },
    {
        "name": TOOL_CHECK,
        "description": (
            "Check an improved context package for a started run: one more paid context check, "
            "if one is left. dont_know lists the numbers of the previous pass's gaps the user "
            "cannot answer."),
        "inputSchema": {
            "type": "object",
            "properties": {
                "run_id": _RUN_ID_PROPERTY,
                "package": _PACKAGE_PROPERTY,
                "dont_know": {"type": "array", "items": {"type": "integer", "minimum": 1},
                              "description": "Gap numbers of the previous pass the user cannot answer."},
            },
            "required": ["run_id", "package"],
            "additionalProperties": False,
        },
    },
    {
        "name": TOOL_RUN,
        "description": (
            "Run the council for a started run: the models answer, rank each other and the "
            "chairman writes the answer with its confidence label. Paid; one run at a time."),
        "inputSchema": {
            "type": "object",
            "properties": {"run_id": _RUN_ID_PROPERTY},
            "required": ["run_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": TOOL_DETAILS,
        "description": (
            "Read one section of a saved run: overview, gaps, answers, reviews, rankings, "
            "costs or confidence. Free; makes no model call."),
        "inputSchema": {
            "type": "object",
            "properties": {
                "section": {"type": "string", "enum": list(storage.SECTIONS)},
                "run_id": {"type": "string", "default": storage.LATEST,
                           "description": "A run id, or latest for the newest saved run."},
                "item": {"type": "string", "description": "One item of the section, by name."},
            },
            "required": ["section"],
            "additionalProperties": False,
        },
    },
]


def diag(text):
    """Write one diagnostic line to stderr. Never pass setting values here."""
    try:
        sys.stderr.write("llm-council server: %s\n" % text)
        sys.stderr.flush()
    except (OSError, ValueError):
        pass


def load_manifest():
    try:
        with open(MANIFEST_PATH, encoding="utf-8") as handle:
            manifest = json.load(handle)
    except (OSError, ValueError, RecursionError) as exc:
        diag("cannot read the plugin manifest (%s)" % type(exc).__name__)
        return {}
    if not isinstance(manifest, dict):
        diag("the plugin manifest is not a JSON object")
        return {}
    return manifest


_MANIFEST = load_manifest()
SERVER_VERSION = str(_MANIFEST.get("version", "unknown"))


class ProtocolLog:
    def __init__(self, path):
        self._path = path or None
        self._lock = threading.Lock()

    def record(self, method, req_id=None, params=None, note=None):
        if self._path is None:
            return
        entry = {"t": round(time.monotonic() - _START, 6), "method": method}
        if req_id is not None:
            entry["id"] = req_id
        if method in LOGGED_PARAMS_METHODS and params is not None:
            entry["params"] = params
        if note is not None:
            entry["note"] = note
        try:
            line = json.dumps(entry, sort_keys=True) + "\n"
        except (RecursionError, ValueError):
            entry.pop("params", None)
            entry["note"] = "params too deeply nested to record"
            line = json.dumps(entry, sort_keys=True) + "\n"
        with self._lock:
            try:
                with open(self._path, "a", encoding="utf-8") as handle:
                    handle.write(line)
            except OSError as exc:
                diag("cannot write the protocol log (%s)" % type(exc).__name__)


class Call:
    def __init__(self, req_id, server=None):
        self.req_id = req_id
        self.server = server
        self.cancelled = threading.Event()


class Output:
    """Serialises every write to stdout; drops writes for cancelled calls."""

    def __init__(self, stream):
        self._stream = stream
        self._lock = threading.Lock()

    def send(self, message, call=None):
        line = json.dumps(message, ensure_ascii=True, separators=(",", ":")) + "\n"
        with self._lock:
            if call is not None and call.cancelled.is_set():
                return
            try:
                self._stream.write(line.encode("ascii"))
                self._stream.flush()
            except (OSError, ValueError) as exc:
                diag("cannot write to stdout (%s)" % type(exc).__name__)


def is_valid_id(value):
    return isinstance(value, str) or (isinstance(value, int) and not isinstance(value, bool))


def error_response(req_id, code, message):
    return {"jsonrpc": "2.0", "id": req_id, "error": {"code": code, "message": message}}


def result_response(req_id, result):
    return {"jsonrpc": "2.0", "id": req_id, "result": result}


def text_result(text, is_error=False):
    """A tool result. OpenRouter's key identifier is scrubbed from every text
    returned, older saved runs read by council_details included."""
    return {"content": [{"type": "text", "text": openrouter.scrub_key_identifier(text)}],
            "isError": is_error}


# -- Wording a result --------------------------------------------------------


def _known(value, allowed):
    return value if isinstance(value, str) and value in allowed else UNKNOWN_VALUE


def _text(value):
    return value if isinstance(value, str) else json.dumps(value)


def _numbers(values):
    """Gap numbers as text; anything but a whole number is left out."""
    return [str(value) for value in values
            if isinstance(value, int) and not isinstance(value, bool)]


def compose_outcome(outcome):
    """The text of one orchestration value: every code-written line first,
    then the notice and each piece of model text quoted under a heading."""
    parts = outcome.parts
    head = [sentence for sentence in outcome.sentences]
    tail = []

    def quote(heading, value):
        tail.append(heading)
        tail.extend(storage.quote_untrusted(_text(value)))

    if "run_id" in parts:
        head.append(LINE_RUN_ID.format(run_id=parts["run_id"]))
    if "pass_number" in parts:
        head.append(LINE_PASS.format(
            number=parts["pass_number"],
            status=_known(parts.get("pass_status"), checker.PASS_STATUSES),
            verdict=_known(parts.get("verdict"), checker.VERDICTS),
            state=_known(parts.get("checker_status"), checker.CHECKER_STATUSES)))
    if "status" in parts:
        head.append(LINE_STATUS.format(status=_known(parts["status"], RUN_STATUSES)))
    if "confidence_label" in parts:
        head.append(LINE_CONFIDENCE.format(label=_known(parts["confidence_label"], CONFIDENCE_LABELS)))
        head.append(parts.get("confidence_sentence") or "")
    if "answer" in parts:
        head.append(LINE_ANSWER)
        quote(HEADING_ANSWER, parts["answer"])
    if "gaps" in parts:
        gaps = parts["gaps"]
        head.append(LINE_GAPS.format(count=len(gaps)) if gaps else LINE_NO_GAPS)
        for gap in gaps:
            number = gap.get("number")
            quote(HEADING_GAP.format(number=number, where=_known(gap.get("where"), checker.WHERES)),
                  gap.get("needed"))
            quote(HEADING_GAP_WHY.format(number=number), gap.get("why"))
    if parts.get("pass_status") == checker.STATUS_OK \
            and parts.get("verdict") == checker.VERDICT_SUFFICIENT:
        head.append(LINE_SUFFICIENT)
    if parts.get("verdict") == checker.VERDICT_INSUFFICIENT and "open" in parts:
        numbers = _numbers(parts["open"])
        head.append(LINE_OPEN.format(count=len(numbers), numbers=", ".join(numbers))
                    if numbers else LINE_OPEN_NONE)
    if parts.get("dont_know"):
        head.append(LINE_DONT_KNOW.format(count=len(parts["dont_know"])))
        for index, gap in enumerate(parts["dont_know"], 1):
            quote(HEADING_DONT_KNOW.format(index=index), gap.get("needed"))
    if parts.get("leading_language"):
        head.append(LINE_LEADING.format(count=len(parts["leading_language"])))
        head.append(LINE_LEADING_SOURCE)
        for entry in parts["leading_language"]:
            quote(HEADING_LEADING, entry)
    if "passes_used" in parts:
        head.append(LINE_PASSES.format(used=parts["passes_used"], allowed=parts["passes_allowed"]))
    if parts.get("adjustments"):
        head.append(LINE_ADJUSTMENTS.format(count=len(parts["adjustments"])))
        for item in parts["adjustments"]:
            source = item.get("source_index")
            source = source + 1 if isinstance(source, int) and not isinstance(source, bool) else UNKNOWN_VALUE
            quote(HEADING_ADJUSTMENT_LABEL.format(source=source), item.get("submitted_label"))
            quote(HEADING_ADJUSTMENT_REASON.format(source=source), item.get("reason"))
    if "pass_reason" in parts:
        head.append(LINE_PASS_REASON)
        quote(HEADING_PASS_REASON, parts["pass_reason"])
    if parts.get("dropped"):
        models = [item.get("model") for item in parts["dropped"]]
        head.append(LINE_DROPPED.format(models=", ".join(_text(m) for m in models)))
        for item in parts["dropped"]:
            quote(HEADING_DROPPED.format(model=_text(item.get("model"))), item.get("reason"))
    if "stop_reason" in parts:
        head.append(LINE_STOP)
        quote(HEADING_STOP, parts["stop_reason"])
    if "estimate" in parts:
        estimate = parts["estimate"]
        head.append(LINE_ESTIMATE.format(message=estimate.get("message")))
        head.append(LINE_ESTIMATE_FIGURES.format(total=estimate.get("total"),
                                                 at_cap=estimate.get("total_at_cap")))
    if "web_searches" in parts:
        count = parts["web_searches"]
        known = isinstance(count, int) and not isinstance(count, bool) and count >= 0
        if not known:
            head.append(LINE_WEB_SEARCHES_UNKNOWN)
        elif count == 1:
            head.append(LINE_WEB_SEARCHES_ONE)
        else:
            head.append(LINE_WEB_SEARCHES.format(count=count))
        dropped = parts.get("web_search_dropped")
        if isinstance(dropped, int) and not isinstance(dropped, bool) and dropped > 0:
            head.append(LINE_WEB_SEARCH_DROPPED_ONE if dropped == 1
                        else LINE_WEB_SEARCH_DROPPED.format(count=dropped))
    if "cost" in parts:
        line = LINE_COST if "pass_number" not in parts else LINE_COST_SO_FAR
        head.append(line.format(cost=parts["cost"]))
    if "saved_path" in parts:
        head.append(LINE_SAVED.format(path=parts["saved_path"]))
    text = "\n".join(head)
    if tail:
        text += "\n\n" + storage.NOTICE + "\n" + "\n".join(tail)
    return text


def _constants(module, prefix):
    return tuple(value for name, value in vars(module).items()
                 if name.startswith(prefix) and isinstance(value, str))


RUN_STATUSES = _constants(council, "STATUS_")
CONFIDENCE_LABELS = confidence.LABELS


def guard_secrets(text, secrets):
    """`text` with every occurrence of each secret replaced, longest first."""
    for secret in sorted((s for s in secrets if s), key=len, reverse=True):
        text = text.replace(secret, REDACTION)
    return text


def _prefix_within(text, budget):
    """The longest prefix of `text` within `budget` UTF-16 code units."""
    used = 0
    for index, char in enumerate(text):
        used += storage.count_units(char)
        if used > budget:
            return text[:index]
    return text


def cut_to_limit(text, limit):
    """`text` when it fits in `limit` UTF-16 code units; otherwise its
    longest prefix that leaves room for the cut sentence, then the sentence.
    The code-written lines come first, so a cut removes model text first;
    when they alone are too long, the limit still wins."""
    if storage.count_units(text) <= limit:
        return text
    tail = "\n\n" + RESULT_CUT_MESSAGE.format(limit=limit)
    head = _prefix_within(text, max(limit - storage.count_units(tail), 0))
    last = head.rsplit("\n", 1)[-1]
    if last and storage.QUOTE_PREFIX.startswith(last):
        head = head[:len(head) - len(last)]
    return head.rstrip("\n") + tail


def finish_text(text, limit, secrets):
    """The key guard first, then the cut: a key that straddles the cut is
    still replaced whole."""
    return cut_to_limit(guard_secrets(text, secrets), limit)


# -- The paid tools' handlers --------------------------------------------------
# Registered at import; reached only from Server.run_gated after the ticket
# check accepted the call. Each is called as handler(call, arguments, params,
# accepted ticket).


def _handle_start(call, arguments, params, accepted):
    server = call.server
    refusal = server.paid_call_refusal(TOOL_START, arguments)
    if refusal is not None:
        return refusal
    outcome = server.orchestrator.start(arguments.get("package"), accepted.session_id,
                                        **server.call_hooks(call, params))
    return server.word(outcome)


def _handle_check(call, arguments, params, accepted):
    server = call.server
    refusal = server.paid_call_refusal(TOOL_CHECK, arguments)
    if refusal is not None:
        return refusal
    outcome = server.orchestrator.check(accepted.run_id, arguments.get("package"),
                                        arguments.get("dont_know", ()),
                                        **server.call_hooks(call, params))
    return server.word(outcome)


def _handle_run(call, arguments, params, accepted):
    server = call.server
    refusal = server.paid_call_refusal(TOOL_RUN, arguments)
    if refusal is not None:
        return refusal
    outcome = server.orchestrator.run(accepted.run_id, **server.call_hooks(call, params))
    return server.word(outcome)


GATED_HANDLERS = {
    TOOL_START: _handle_start,
    TOOL_CHECK: _handle_check,
    TOOL_RUN: _handle_run,
}


def _unknown_arguments(tool, arguments):
    allowed = TOOL_ARGUMENTS[tool]
    if any(name not in allowed for name in arguments):
        return text_result(UNKNOWN_ARGUMENT_MESSAGE.format(tool=tool, allowed=", ".join(allowed)),
                           is_error=True)
    return None


class Server:
    def __init__(self, output, log, gate=None, council_runs=None, settings=None,
                 settings_error=None, secrets=()):
        self.out = output
        self.log = log
        self.gate = gate
        self.orchestrator = council_runs
        self.settings = settings
        self.settings_error = settings_error
        self.secrets = tuple(secrets)
        self.initialized = False
        self._calls = {}
        self._calls_lock = threading.Lock()

    # ----- reading -----

    def serve(self, stream):
        for raw in iter(stream.readline, b""):
            self.handle_line(raw)
        self.cancel_all()
        return 0

    def handle_line(self, raw):
        if not raw.strip():
            return
        try:
            msg = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, ValueError, RecursionError):  # too deep counts as unparsable
            self.log.record(None, note="unparsable")
            diag("parse error: unparsable line of %d bytes ignored" % len(raw))
            return
        if not isinstance(msg, dict):
            self.log.record(None, note="not an object")
            diag("invalid message: not a JSON object, ignored")
            return

        method = msg.get("method")
        has_id = "id" in msg
        req_id = msg.get("id")
        self.log.record(method if isinstance(method, str) else None,
                        req_id if has_id and is_valid_id(req_id) else None,
                        msg.get("params"))

        if "method" not in msg and ("result" in msg or "error" in msg):
            diag("response from the client ignored")
            return
        if has_id and not is_valid_id(req_id):
            diag("invalid request: id is not a string or integer, ignored")
            return
        if msg.get("jsonrpc") != "2.0" or not isinstance(method, str):
            if has_id:
                self.out.send(error_response(req_id, INVALID_REQUEST, "Invalid Request"))
            else:
                diag("invalid message without an id ignored")
            return

        params = msg.get("params", {})
        if not has_id:
            self.handle_notification(method, params)
            return
        if params is None:
            params = {}
        if not isinstance(params, dict):
            self.out.send(error_response(req_id, INVALID_PARAMS, "params must be an object"))
            return
        self.handle_request(req_id, method, params)

    def handle_notification(self, method, params):
        if method == "notifications/cancelled":
            target = params.get("requestId") if isinstance(params, dict) else None
            with self._calls_lock:
                call = self._calls.get(target) if is_valid_id(target) else None
            if call is not None:
                call.cancelled.set()
        # notifications/initialized needs nothing; others are ignored.

    def handle_request(self, req_id, method, params):
        if method == "initialize":
            response = self.initialize(req_id, params)
            self.out.send(response)
            if "result" in response:
                self.initialized = True
        elif method == "ping":
            self.out.send(result_response(req_id, {}))
        elif method == "tools/list":
            self.out.send(result_response(req_id, {"tools": TOOLS}))
        elif method == "tools/call":
            self.start_call(req_id, params)
        else:
            self.out.send(error_response(req_id, METHOD_NOT_FOUND, "Method not found"))

    def initialize(self, req_id, params):
        requested = params.get("protocolVersion")
        if not isinstance(requested, str):
            return error_response(req_id, INVALID_PARAMS, "protocolVersion must be a string")
        version = (requested if requested in SUPPORTED_PROTOCOL_VERSIONS
                   else SUPPORTED_PROTOCOL_VERSIONS[0])
        return result_response(req_id, {
            "protocolVersion": version,
            "capabilities": {"tools": {"listChanged": False}},
            "serverInfo": {"name": SERVER_NAME, "version": SERVER_VERSION},
        })

    # ----- tool calls -----

    def start_call(self, req_id, params):
        name = params.get("name")
        if not isinstance(name, str):
            # Never format a non-string name: a deeply nested one overflows the stack.
            self.out.send(error_response(
                req_id, INVALID_PARAMS, "Unknown tool: the name was not a string."))
            return
        if name not in TOOL_NAMES:
            self.out.send(error_response(req_id, INVALID_PARAMS, "Unknown tool: %s" % name))
            return
        if not self.initialized:
            self.out.send(error_response(req_id, INVALID_REQUEST, BEFORE_HANDSHAKE_MESSAGE))
            return
        arguments = params.get("arguments")
        if arguments is None:
            arguments = {}
        if not isinstance(arguments, dict):
            self.out.send(error_response(req_id, INVALID_PARAMS, "arguments must be an object"))
            return
        if name == TOOL_DETAILS:
            # Free and quick: answered here, on the reader thread.
            self.out.send(result_response(req_id, self.finished(self.run_details, arguments)))
            return
        call = Call(req_id, self)
        with self._calls_lock:
            self._calls[req_id] = call
        worker = threading.Thread(target=self.run_call, args=(call, name, arguments, params),
                                  daemon=True)
        worker.start()

    @staticmethod
    def safely(step, *args):
        try:
            return step(*args)
        except Exception as exc:  # a failed call must not stop the server
            diag("tool call failed (%s)" % type(exc).__name__)
            return text_result(RESULT_FAULT_MESSAGE.format(error_type=type(exc).__name__),
                               is_error=True)

    def finish(self, result):
        """The key guard on every text of a result before it leaves the process."""
        for item in result.get("content", []):
            item["text"] = guard_secrets(item["text"], self.secrets)
        return result

    def finished(self, step, *args):
        """The result of `step`, through the key guard. A fault in either one
        still answers the call, with the fault sentence, which holds only the
        error's type name."""
        result = self.safely(step, *args)
        if result is None:
            return None
        try:
            return self.finish(result)
        except Exception as exc:  # the call must still be answered
            diag("finishing a tool result failed (%s)" % type(exc).__name__)
            return text_result(RESULT_FAULT_MESSAGE.format(error_type=type(exc).__name__),
                               is_error=True)

    def run_call(self, call, name, arguments, params):
        try:
            result = self.finished(self.run_gated, call, name, arguments, params)
            if result is not None:
                self.out.send(result_response(call.req_id, result), call)
        finally:
            with self._calls_lock:
                if self._calls.get(call.req_id) is call:
                    del self._calls[call.req_id]

    def run_gated(self, call, name, arguments, params):
        """The ticket check first; a handler only after an accepted ticket. Every
        refusal is a tool result with isError true whose text is the sentence."""
        if self.gate is None or gate_module is None:
            diag("gated call refused: the gate module is not loaded")
            return text_result(GATE_MISSING_TEXT, is_error=True)
        meta = params.get("_meta")
        tool_use_id = meta.get(gate_module.TOOL_USE_ID_META_KEY) if isinstance(meta, dict) else None
        if not isinstance(tool_use_id, str):
            tool_use_id = None
        run_id = None
        if name != gate_module.TOOL_START:
            run_id = arguments.get("run_id")
            if not isinstance(run_id, str):
                return text_result(gate_module.REFUSE_MALFORMED_CALL, is_error=True)
        outcome = self.gate.consume_ticket(name, tool_use_id, run_id)
        if not isinstance(outcome, gate_module.TicketAccepted):
            text = outcome if isinstance(outcome, str) and outcome else gate_module.INTERNAL_FAULT
            return text_result(text, is_error=True)
        handler = GATED_HANDLERS.get(name)
        if handler is None:
            return text_result(gate_module.REFUSE_NOT_AVAILABLE, is_error=True)
        return handler(call, arguments, params, outcome)

    # ----- what the handlers use -----

    def paid_call_refusal(self, tool, arguments):
        """A refusal before the orchestration module is called, or None."""
        if self.orchestrator is None:
            detail = "" if self.settings_error is None else " %s" % self.settings_error
            return text_result(SETTINGS_UNAVAILABLE_MESSAGE + detail, is_error=True)
        return _unknown_arguments(tool, arguments)

    def call_hooks(self, call, params):
        """The cancel check and, when the call carries a progress token, the
        progress report for one paid call."""
        meta = params.get("_meta")
        token = meta.get("progressToken") if isinstance(meta, dict) else None
        on_progress = None
        if is_valid_id(token):
            def on_progress(done, total):
                self.out.send({
                    "jsonrpc": "2.0",
                    "method": "notifications/progress",
                    "params": {"progressToken": token, "progress": done, "total": total,
                               "message": PROGRESS_MESSAGE.format(done=done, total=total)},
                }, call)
        return {"is_cancelled": call.cancelled.is_set, "on_progress": on_progress}

    def word(self, outcome):
        """The tool result of one orchestration value."""
        text = finish_text(compose_outcome(outcome), self.settings.details_max_chars,
                           self.secrets)
        return text_result(text, is_error=outcome.status != orchestrator.OUTCOME_RESULT)

    def run_details(self, arguments):
        if self.settings is None:
            return text_result("%s %s" % (DETAILS_SETTINGS_FAILED_MESSAGE, self.settings_error),
                               is_error=True)
        refusal = _unknown_arguments(TOOL_DETAILS, arguments)
        if refusal is not None:
            return refusal
        for name in TOOL_ARGUMENTS[TOOL_DETAILS]:
            if name in arguments and not isinstance(arguments[name], str):
                return text_result(ARGUMENT_TYPE_MESSAGE.format(name=name), is_error=True)
        cfg = self.settings
        return text_result(storage.run_details(
            runs_dir=cfg.runs_dir, save_runs=cfg.save_runs,
            run_id=arguments.get("run_id", storage.LATEST), section=arguments.get("section"),
            item=arguments.get("item"), details_max_chars=cfg.details_max_chars))

    def cancel_all(self):
        with self._calls_lock:
            calls = list(self._calls.values())
        for call in calls:
            call.cancelled.set()


def utc_now():
    return datetime.datetime.now(datetime.timezone.utc)


def build_server(transport, environ, output, log):
    """The server with its settings, the one gate and the orchestration
    module, which holds that same gate and the given transport."""
    gate = gate_module.ServerGate(environ) if gate_module is not None else None
    raw_key = environ.get(config.env_name(API_KEY_OPTION))
    secrets = [raw_key, raw_key.strip()] if raw_key else []
    try:
        settings = config.load_config(environ)
    except config.ConfigError as exc:
        return Server(output, log, gate, None, None, exc, secrets)
    secrets.append(settings.openrouter_api_key)
    runs = orchestrator.Orchestrator(settings, transport=transport, gate=gate, clock=utc_now,
                                     random_source=random.SystemRandom())
    return Server(output, log, gate, runs, settings, None, secrets)


def serve_with(transport):
    """Serve stdio with this transport behind the orchestration module."""
    server = build_server(transport, os.environ, Output(_PROTOCOL_OUT),
                          ProtocolLog(os.environ.get(PROTOCOL_LOG_ENV)))
    return server.serve(sys.stdin.buffer)


def main():
    return serve_with(openrouter.UrllibTransport())


if __name__ == "__main__":
    sys.exit(main())
