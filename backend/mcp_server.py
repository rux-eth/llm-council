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

Two harmless tools: council_ping reports what the process received and can
sleep while sending progress; council_ping_marked returns a fixed string and
is listed with the required-interaction marker. Standard library only.

Calls to the paid tools' names (GATED_TOOL_NAMES) go through the permission
gate's ticket check in backend/gate.py before any handler, and are refused
unless the hook issued a ticket for that very call. No handler is registered
for them in this version and they are not listed, so an accepted call still
ends in a refusal.
"""

import os
import sys

PLUGIN_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if sys.path[:1] != [PLUGIN_ROOT]:
    sys.path.insert(0, PLUGIN_ROOT)

import importlib.util  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import threading  # noqa: E402
import time  # noqa: E402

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
OPTION_ENV_PREFIX = "CLAUDE_PLUGIN_OPTION_"
API_KEY_OPTION = "openrouter_api_key"
UNSUBSTITUTED_TEMPLATE = "${user_config.%s}"
PATH_ENV_NAMES = (
    ("plugin_root", "CLAUDE_PLUGIN_ROOT"),
    ("plugin_data", "CLAUDE_PLUGIN_DATA"),
    ("project_dir", "CLAUDE_PROJECT_DIR"),
)

# Test sessions only: when set, the method of every received message is
# appended to this file, with the full params for the methods listed below.
PROTOCOL_LOG_ENV = "LLM_COUNCIL_PROTOCOL_LOG"
LOGGED_PARAMS_METHODS = frozenset(("initialize", "server/discover"))

PING_TOOL = "council_ping"
MARKED_TOOL = "council_ping_marked"
MARKED_TOOL_TEXT = "council_ping_marked: ok"
REQUIRES_INTERACTION_META_KEY = "anthropic/requiresUserInteraction"

# The paid tools. A call to one of these names passes the permission gate's
# ticket check before any handler runs.
GATED_TOOL_NAMES = ("council_start", "council_check", "council_run")
# Handlers for the gated names, called with (call, arguments, params, accepted
# ticket). Empty in this version.
GATED_HANDLERS = {}
GATE_MISSING_TEXT = (
    "The llm-council permission gate could not be loaded, so this council tool was refused. "
    "Nothing was run. Reinstall the llm-council plugin.")

# Longest sleep council_ping accepts, in seconds.
MAX_SLEEP_SECONDS = 600.0
# Progress interval when the call carries a token but names no interval.
DEFAULT_PROGRESS_INTERVAL_SECONDS = 10.0
# Shortest progress interval accepted, so a call cannot flood stdout.
MIN_PROGRESS_INTERVAL_SECONDS = 0.05

# JSON-RPC 2.0 error codes.
PARSE_ERROR = -32700
INVALID_REQUEST = -32600
METHOD_NOT_FOUND = -32601
INVALID_PARAMS = -32602
INTERNAL_ERROR = -32603

_START = time.monotonic()

PING_INPUT_SCHEMA = {
    "type": "object",
    "properties": {
        "message": {"type": "string", "description": "Text to echo back."},
        "sleep_seconds": {
            "type": "number",
            "minimum": 0,
            "maximum": MAX_SLEEP_SECONDS,
            "description": "Seconds to wait before answering.",
        },
        "progress_every_seconds": {
            "type": "number",
            "minimum": MIN_PROGRESS_INTERVAL_SECONDS,
            "description": "Seconds between progress notifications while waiting.",
        },
    },
    "additionalProperties": False,
}

TOOLS = [
    {
        "name": PING_TOOL,
        "description": (
            "Harmless test tool. Echoes a message, reports whether settings "
            "reached the tool server, and can wait while sending progress."
        ),
        "inputSchema": PING_INPUT_SCHEMA,
    },
    {
        "name": MARKED_TOOL,
        "description": "Harmless test tool that always asks for approval. Returns a fixed text.",
        "inputSchema": {"type": "object", "additionalProperties": False},
        "_meta": {REQUIRES_INTERACTION_META_KEY: True},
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


def plain_option_keys():
    """userConfig keys that are not sensitive, in manifest order."""
    options = _MANIFEST.get("userConfig")
    if not isinstance(options, dict):
        return []
    return [
        key for key, spec in options.items()
        if option_env_name(key) != option_env_name(API_KEY_OPTION)
        and not (isinstance(spec, dict) and spec.get("sensitive") is True)
    ]


def option_env_name(key):
    return OPTION_ENV_PREFIX + key.upper()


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
    def __init__(self, req_id):
        self.req_id = req_id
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


def is_number(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:  # an integer beyond float range
        return False


def error_response(req_id, code, message):
    return {"jsonrpc": "2.0", "id": req_id, "error": {"code": code, "message": message}}


def result_response(req_id, result):
    return {"jsonrpc": "2.0", "id": req_id, "result": result}


def text_result(text, is_error=False):
    return {"content": [{"type": "text", "text": text}], "isError": is_error}


def validate_ping_arguments(arguments):
    """Return an error text, or None when the arguments are acceptable."""
    unknown = sorted(set(arguments) - set(PING_INPUT_SCHEMA["properties"]))
    if unknown:
        return "unknown argument(s): %s" % ", ".join(unknown)
    if "message" in arguments and not isinstance(arguments["message"], str):
        return "message must be a string"
    if "sleep_seconds" in arguments:
        value = arguments["sleep_seconds"]
        if not is_number(value) or value < 0 or value > MAX_SLEEP_SECONDS:
            return ("The sleep_seconds argument was not a number from 0 to %g; send a "
                    "number of seconds in that range, or leave it out." % MAX_SLEEP_SECONDS)
    if "progress_every_seconds" in arguments:
        value = arguments["progress_every_seconds"]
        if not is_number(value) or value < MIN_PROGRESS_INTERVAL_SECONDS:
            return ("The progress_every_seconds argument was not a number of at least %g; "
                    "send a number of seconds of at least %g, or leave it out."
                    % (MIN_PROGRESS_INTERVAL_SECONDS, MIN_PROGRESS_INTERVAL_SECONDS))
    return None


def ping_report(arguments, params):
    key_value = os.environ.get(option_env_name(API_KEY_OPTION))
    meta = params.get("_meta")
    backend_spec = importlib.util.find_spec("backend")
    report = {
        "message": arguments.get("message"),
        "key_present": bool(key_value),
        "key_placeholder_unsubstituted": key_value == UNSUBSTITUTED_TEMPLATE % API_KEY_OPTION,
        "options": {key: os.environ.get(option_env_name(key)) for key in plain_option_keys()},
        "sys_executable": sys.executable,
        "sys_version": sys.version,
        "cwd": os.getcwd(),
        "sys_path": list(sys.path),
        "extra_param_fields": sorted(k for k in params if k not in ("name", "arguments")),
        "meta_keys": sorted(meta) if isinstance(meta, dict) else [],
        "server_file": os.path.abspath(__file__),
        "json_file": json.__file__,
        "backend_origin": backend_spec.origin if backend_spec else None,
    }
    for field, env_name in PATH_ENV_NAMES:
        report[field] = os.environ.get(env_name)
    return report


class Server:
    def __init__(self, output, log, gate=None):
        self.out = output
        self.log = log
        self.gate = gate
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
            self.out.send(self.initialize(req_id, params))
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
        if name not in (PING_TOOL, MARKED_TOOL) and name not in GATED_TOOL_NAMES:
            self.out.send(error_response(req_id, INVALID_PARAMS, "Unknown tool: %s" % name))
            return
        arguments = params.get("arguments")
        if arguments is None:
            arguments = {}
        if not isinstance(arguments, dict):
            self.out.send(error_response(req_id, INVALID_PARAMS, "arguments must be an object"))
            return
        call = Call(req_id)
        with self._calls_lock:
            self._calls[req_id] = call
        worker = threading.Thread(target=self.run_call, args=(call, name, arguments, params),
                                  daemon=True)
        worker.start()

    def run_call(self, call, name, arguments, params):
        try:
            if name in GATED_TOOL_NAMES:
                result = self.run_gated(call, name, arguments, params)
            elif name == MARKED_TOOL:
                result = text_result(MARKED_TOOL_TEXT)
            else:
                result = self.run_ping(call, arguments, params)
            if result is not None:
                self.out.send(result_response(call.req_id, result), call)
        except Exception as exc:  # a failed call must not stop the server
            diag("tool call failed (%s)" % type(exc).__name__)
            self.out.send(error_response(call.req_id, INTERNAL_ERROR, "Internal error"), call)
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

    def run_ping(self, call, arguments, params):
        problem = validate_ping_arguments(arguments)
        if problem is not None:
            return text_result(problem, is_error=True)
        sleep_seconds = arguments.get("sleep_seconds", 0)
        interval = arguments.get("progress_every_seconds", DEFAULT_PROGRESS_INTERVAL_SECONDS)
        meta = params.get("_meta")
        token = meta.get("progressToken") if isinstance(meta, dict) else None
        if not is_valid_id(token):
            token = None
        end = time.monotonic() + sleep_seconds
        tick = 0
        while True:
            left = end - time.monotonic()
            if left <= 0:
                break
            wait = min(left, interval) if token is not None else left
            if call.cancelled.wait(wait):
                return None
            if token is not None and time.monotonic() < end:
                tick += 1
                self.out.send({
                    "jsonrpc": "2.0",
                    "method": "notifications/progress",
                    "params": {
                        "progressToken": token,
                        "progress": tick * interval,
                        "total": sleep_seconds,
                    },
                }, call)
        if call.cancelled.is_set():
            return None
        report = ping_report(arguments, params)
        return text_result(json.dumps(report, sort_keys=True))

    def cancel_all(self):
        with self._calls_lock:
            calls = list(self._calls.values())
        for call in calls:
            call.cancelled.set()


def main():
    gate = gate_module.ServerGate(os.environ) if gate_module is not None else None
    server = Server(Output(_PROTOCOL_OUT), ProtocolLog(os.environ.get(PROTOCOL_LOG_ENV)), gate)
    return server.serve(sys.stdin.buffer)


if __name__ == "__main__":
    sys.exit(main())
