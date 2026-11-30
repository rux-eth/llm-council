"""Tests for backend/mcp_server.py and the plugin manifest.

Standard library only. Runs on Python 3.9 and later. The server is started
as a subprocess exactly as .claude-plugin/plugin.json declares it, with the
interpreter running this suite in place of "python3", and driven over stdio
with JSON-RPC messages written by hand from the MCP specification, revision
2025-11-25 (lifecycle, transports, ping, progress, cancellation, tools).

Every line the server writes to stdout is checked to be one complete
JSON-RPC message. Sleeping calls use fractions of a second.
"""

import ast
import importlib.util
import io
import json
import os
import queue
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unittest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MANIFEST_PATH = os.path.join(REPO_ROOT, ".claude-plugin", "plugin.json")
SERVER_PATH = os.path.join(REPO_ROOT, "backend", "mcp_server.py")

SERVER_KEY = "council"
PROTOCOL_VERSION = "2025-11-25"  # the handshake revision the server speaks
TOOL_NAMES = ("council_start", "council_check", "council_run", "council_details")
DETAILS_TOOL = "council_details"
API_KEY_OPTION = "openrouter_api_key"
OPTION_ENV_PREFIX = "CLAUDE_PLUGIN_OPTION_"
LOG_ENV = "LLM_COUNCIL_PROTOCOL_LOG"

# JSON-RPC 2.0 standard error codes.
PARSE_ERROR = -32700
INVALID_REQUEST = -32600
METHOD_NOT_FOUND = -32601
INVALID_PARAMS = -32602

# Option fields documented in the Claude Code plugins reference.
DOCUMENTED_OPTION_FIELDS = {
    "type", "title", "description", "required", "default", "options",
    "multiple", "sensitive", "min", "max",
}
DOCUMENTED_OPTION_TYPES = {"string", "number", "boolean", "directory", "file"}

# How long a reply that must come "at once" may take.
PROMPT_REPLY_SECONDS = 1.0
# How long to wait for anything else before failing.
WAIT_SECONDS = 5.0

FAKE_KEY = "sk-or-v1-test-FAKE-9f3c1d7e5b2a4c6e8d0f1a3b5c7d9e1f"

KEY_DESCRIPTION = (
    "Your OpenRouter API key. It is kept in the secure credential store and "
    "passed only to this plugin's own processes."
)

# Unclosed nesting: unparsable on every interpreter, as too deep or as unterminated.
DEEP_NESTING = 100000
# Balanced nesting, so the text is valid JSON that is only too deep. Interpreters
# with a stack-based limit took about 130,000 levels on the machine it was measured on.
BALANCED_DEEP_NESTING = 1000000
# How long the first of two concurrent writes waits for the second to start.
OVERLAP_WINDOW_SECONDS = 0.2


def load_manifest():
    with open(MANIFEST_PATH, encoding="utf-8") as handle:
        return json.load(handle)


def declared_command():
    """The server command from the manifest, with the plugin root and the
    interpreter running this suite substituted."""
    server = load_manifest()["mcpServers"][SERVER_KEY]
    args = [a.replace("${CLAUDE_PLUGIN_ROOT}", REPO_ROOT) for a in server["args"]]
    return [sys.executable] + args


def plugin_copy(test, manifest_text):
    """A temporary plugin root holding a copy of the whole backend folder and
    the given manifest text. Returns the command that starts the copy."""
    root = tempfile.mkdtemp()
    test.addCleanup(shutil.rmtree, root)
    shutil.copytree(os.path.join(REPO_ROOT, "backend"), os.path.join(root, "backend"),
                    ignore=shutil.ignore_patterns("__pycache__"))
    os.mkdir(os.path.join(root, ".claude-plugin"))
    with open(os.path.join(root, ".claude-plugin", "plugin.json"), "w", encoding="utf-8") as handle:
        handle.write(manifest_text)
    return [sys.executable, "-I", os.path.join(root, "backend", "mcp_server.py")]


def load_server_module():
    """Import the server file under a private name. Its stdout swap, its
    sys.path change and any bytecode file are kept out of this process."""
    saved = sys.stdout, list(sys.path), sys.dont_write_bytecode
    sys.stdout = io.TextIOWrapper(io.BytesIO())
    sys.dont_write_bytecode = True
    try:
        spec = importlib.util.spec_from_file_location("mcp_server_under_test", SERVER_PATH)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        sys.stdout, sys.path[:], sys.dont_write_bytecode = saved
    return module


def leaves(value):
    """Every scalar inside a parsed JSON value."""
    if isinstance(value, dict):
        for item in value.values():
            for leaf in leaves(item):
                yield leaf
    elif isinstance(value, list):
        for item in value:
            for leaf in leaves(item):
                yield leaf
    else:
        yield value


def clean_env(extra=None):
    env = {
        k: v for k, v in os.environ.items()
        if not k.startswith("CLAUDE_") and k != LOG_ENV
    }
    if extra:
        env.update(extra)
    return env


def home_env(test, extra=None):
    """A clean environment whose home, runs folder and ledger are a temporary
    folder, so nothing under the real home is read or written."""
    home = tempfile.mkdtemp()
    test.addCleanup(shutil.rmtree, home, True)
    env = clean_env({
        "HOME": home,
        OPTION_ENV_PREFIX + "RUNS_DIR": os.path.join(home, "runs"),
        OPTION_ENV_PREFIX + "LEDGER_PATH": os.path.join(home, "ledger.jsonl"),
    })
    env.update(extra or {})
    return env


def is_jsonrpc_message(obj):
    if not isinstance(obj, dict) or obj.get("jsonrpc") != "2.0":
        return False
    if "method" in obj:
        return isinstance(obj["method"], str)
    if "id" not in obj:
        return False
    return ("result" in obj) != ("error" in obj)


class Server:
    """A server subprocess with stdout and stderr read on background threads."""

    def __init__(self, test, cwd=None, env=None, command=None):
        self.test = test
        self.raw_lines = []
        self.stderr_chunks = []
        self.messages = queue.Queue()
        self.proc = subprocess.Popen(
            command or declared_command(),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            cwd=cwd or REPO_ROOT,
            env=env if env is not None else clean_env(),
        )
        self._out = threading.Thread(target=self._read_stdout, daemon=True)
        self._err = threading.Thread(target=self._read_stderr, daemon=True)
        self._out.start()
        self._err.start()

    def _read_stdout(self):
        for line in iter(self.proc.stdout.readline, b""):
            self.raw_lines.append(line)
            try:
                obj = json.loads(line.decode("utf-8"))
            except ValueError:
                obj = {"__invalid__": line}
            self.messages.put((time.monotonic(), obj))

    def _read_stderr(self):
        fd = self.proc.stderr.fileno()
        for chunk in iter(lambda: os.read(fd, 4096), b""):
            self.stderr_chunks.append(chunk)

    def send(self, obj):
        self.send_raw(json.dumps(obj).encode("utf-8") + b"\n")

    def send_raw(self, data):
        self.proc.stdin.write(data)
        self.proc.stdin.flush()

    def recv(self, timeout=WAIT_SECONDS):
        try:
            _, obj = self.messages.get(timeout=timeout)
        except queue.Empty:
            self.test.fail("no message from the server within %.1f s" % timeout)
        self.test.assertTrue(is_jsonrpc_message(obj), "not a JSON-RPC message: %r" % (obj,))
        return obj

    def recv_timed(self, timeout=WAIT_SECONDS):
        try:
            at, obj = self.messages.get(timeout=timeout)
        except queue.Empty:
            self.test.fail("no message from the server within %.1f s" % timeout)
        self.test.assertTrue(is_jsonrpc_message(obj), "not a JSON-RPC message: %r" % (obj,))
        return at, obj

    def drain(self, seconds):
        """Every message that arrives within the given time."""
        got = []
        end = time.monotonic() + seconds
        while True:
            left = end - time.monotonic()
            if left <= 0:
                return got
            try:
                _, obj = self.messages.get(timeout=left)
            except queue.Empty:
                return got
            self.test.assertTrue(is_jsonrpc_message(obj), "not a JSON-RPC message: %r" % (obj,))
            got.append(obj)

    def request(self, req_id, method, params=None):
        msg = {"jsonrpc": "2.0", "id": req_id, "method": method}
        if params is not None:
            msg["params"] = params
        self.send(msg)
        reply = self.recv()
        self.test.assertEqual(reply.get("id"), req_id, reply)
        return reply

    def initialize(self, version=PROTOCOL_VERSION):
        reply = self.request(0, "initialize", {
            "protocolVersion": version,
            "capabilities": {},
            "clientInfo": {"name": "unit-test", "version": "0"},
        })
        self.send({"jsonrpc": "2.0", "method": "notifications/initialized"})
        return reply

    def close(self, timeout=WAIT_SECONDS):
        """Close stdin and return the exit code."""
        try:
            self.proc.stdin.close()
        except (BrokenPipeError, OSError):
            pass
        try:
            code = self.proc.wait(timeout=timeout)
        finally:
            if self.proc.poll() is None:
                self.proc.kill()
                self.proc.wait()
        self._out.join(timeout)
        self._err.join(timeout)
        self.proc.stdout.close()
        self.proc.stderr.close()
        for line in self.raw_lines:
            self.test.assertTrue(line.endswith(b"\n"), "unterminated line %r" % line)
            self.test.assertEqual(line.count(b"\n"), 1)
            obj = json.loads(line.decode("utf-8"))
            self.test.assertTrue(is_jsonrpc_message(obj), "stray stdout line %r" % line)
        return code

    @property
    def stderr(self):
        return b"".join(self.stderr_chunks)

    @property
    def stdout(self):
        return b"".join(self.raw_lines)


def call_result_json(test, reply):
    test.assertIn("result", reply, reply)
    result = reply["result"]
    test.assertIs(result.get("isError"), False, result)
    content = result["content"]
    test.assertEqual(content[0]["type"], "text")
    return json.loads(content[0]["text"])


class ServerTestCase(unittest.TestCase):
    def start(self, **kwargs):
        server = Server(self, **kwargs)
        self.addCleanup(self._stop, server)
        return server

    @staticmethod
    def _stop(server):
        if server.proc.poll() is None:
            server.proc.kill()
            server.proc.wait()
        for stream in (server.proc.stdin, server.proc.stdout, server.proc.stderr):
            try:
                stream.close()
            except (BrokenPipeError, OSError, ValueError):
                pass


class TestManifest(unittest.TestCase):
    def test_manifest_parses_and_names_the_plugin(self):
        manifest = load_manifest()
        self.assertEqual(manifest["name"], "llm-council")
        self.assertIsInstance(manifest["version"], str)
        self.assertIsInstance(manifest["description"], str)

    def test_server_command_and_args(self):
        server = load_manifest()["mcpServers"][SERVER_KEY]
        self.assertEqual(server["command"], "python3")
        self.assertEqual(server["args"], ["-I", "${CLAUDE_PLUGIN_ROOT}/backend/mcp_server.py"])

    def test_not_started_as_a_module(self):
        # The manifest starts the file as a script (test_server_command_and_args),
        # so the file must not need package-relative imports.
        with open(SERVER_PATH, encoding="utf-8") as handle:
            tree = ast.parse(handle.read())
        relative = [node.module for node in ast.walk(tree)
                    if isinstance(node, ast.ImportFrom) and node.level]
        self.assertEqual(relative, [])

    def test_key_description_says_where_the_key_goes(self):
        description = load_manifest()["userConfig"][API_KEY_OPTION]["description"]
        self.assertEqual(description, KEY_DESCRIPTION)
        with open(MANIFEST_PATH, encoding="utf-8") as handle:
            self.assertNotIn("only the tool server", handle.read().lower())

    def test_env_names_every_option_and_nothing_else(self):
        manifest = load_manifest()
        options = manifest["userConfig"]
        env = manifest["mcpServers"][SERVER_KEY]["env"]
        expected = {
            OPTION_ENV_PREFIX + key.upper(): "${user_config.%s}" % key
            for key in options
        }
        self.assertEqual(env, expected)

    def test_options_use_documented_fields_only(self):
        options = load_manifest()["userConfig"]
        for key, spec in options.items():
            self.assertLessEqual(set(spec), DOCUMENTED_OPTION_FIELDS, key)
            self.assertIn(spec["type"], DOCUMENTED_OPTION_TYPES, key)
            for field in ("title", "description"):
                self.assertIsInstance(spec[field], str, key)
                self.assertTrue(spec[field].strip(), key)
                self.assertNotIn("\u2014", spec[field], key)

    def test_settings_and_defaults(self):
        options = load_manifest()["userConfig"]
        self.assertEqual(set(options), {
            "openrouter_api_key", "preset", "council_models", "chairman_model",
            "checker_model", "reasoning_effort", "checker_max_passes", "staleness_days",
            "confidence_high_agreement", "confidence_medium_agreement",
            "confidence_ranking_consensus", "confidence_ranking_min_voters",
            "per_run_limit_usd", "monthly_limit_usd", "save_runs", "runs_dir",
            "min_answers", "request_timeout_seconds", "max_output_tokens",
            "ledger_path", "estimate_answer_tokens", "estimate_reasoning_multiplier",
            "estimate_bytes_per_token", "details_max_chars", "run_deadline_seconds",
            "ticket_lifetime_seconds", "run_lifetime_seconds", "web_search",
            "web_search_engine", "web_search_max_uses", "web_search_max_results",
            "web_search_max_characters", "web_search_price_usd",
            "web_search_step_overhead_tokens", "web_search_max_sources",
        })
        key = options["openrouter_api_key"]
        self.assertEqual(key["type"], "string")
        self.assertIs(key["sensitive"], True)
        self.assertIs(key["required"], True)
        self.assertNotIn("default", key)
        models = options["council_models"]
        self.assertEqual(models["type"], "string")
        self.assertIs(models["multiple"], True)
        # Empty means the preset's lineup, so no default is shipped here.
        self.assertNotIn("default", models)
        self.assertEqual(options["preset"]["type"], "string")
        self.assertEqual(options["preset"]["default"], "balanced")
        self.assertEqual(options["chairman_model"]["type"], "string")
        self.assertNotIn("default", options["chairman_model"])
        self.assertNotIn("default", options["reasoning_effort"])
        self.assertEqual(options["per_run_limit_usd"]["type"], "number")
        self.assertNotIn("default", options["per_run_limit_usd"])
        self.assertEqual(options["save_runs"]["type"], "boolean")
        self.assertIs(options["save_runs"]["default"], True)
        self.assertEqual(options["runs_dir"]["type"], "string")
        self.assertEqual(options["runs_dir"]["default"], "~/.llm-council/runs")
        for key, spec in options.items():
            if key != API_KEY_OPTION:
                self.assertNotIn("sensitive", spec, key)


class TestHandshake(ServerTestCase):
    def test_initialize_echoes_a_supported_version(self):
        server = self.start()
        reply = server.initialize(PROTOCOL_VERSION)
        result = reply["result"]
        self.assertEqual(result["protocolVersion"], PROTOCOL_VERSION)
        self.assertIsInstance(result["capabilities"]["tools"], dict)
        self.assertIsInstance(result["serverInfo"]["name"], str)
        self.assertIsInstance(result["serverInfo"]["version"], str)
        self.assertEqual(server.close(), 0)

    def test_initialize_with_unsupported_version_returns_a_supported_one(self):
        server = self.start()
        reply = server.initialize("1999-01-01")
        self.assertEqual(reply["result"]["protocolVersion"], PROTOCOL_VERSION)
        self.assertEqual(server.close(), 0)

    def test_initialized_notification_gets_no_reply(self):
        server = self.start()
        server.initialize()
        # The notification was sent by initialize(); the next message must be
        # the reply to this ping, not anything for the notification.
        server.send({"jsonrpc": "2.0", "id": "p1", "method": "ping"})
        reply = server.recv()
        self.assertEqual(reply, {"jsonrpc": "2.0", "id": "p1", "result": {}})
        self.assertEqual(server.drain(0.1), [])
        self.assertEqual(server.close(), 0)

    def test_ping(self):
        server = self.start()
        server.initialize()
        reply = server.request(7, "ping")
        self.assertEqual(reply, {"jsonrpc": "2.0", "id": 7, "result": {}})
        self.assertEqual(server.close(), 0)

    def test_unknown_method_and_discover_get_an_error_at_once(self):
        server = self.start()
        for req_id, method in ((1, "server/discover"), (2, "resources/list"), (3, "no/such")):
            sent = time.monotonic()
            server.send({"jsonrpc": "2.0", "id": req_id, "method": method, "params": {}})
            at, reply = server.recv_timed()
            self.assertLess(at - sent, PROMPT_REPLY_SECONDS)
            self.assertEqual(reply["id"], req_id)
            self.assertNotIn("result", reply)
            self.assertEqual(reply["error"]["code"], METHOD_NOT_FOUND)
            self.assertIsInstance(reply["error"]["message"], str)
        self.assertEqual(server.close(), 0)

    def test_unknown_notification_is_ignored(self):
        server = self.start()
        server.initialize()
        server.send({"jsonrpc": "2.0", "method": "notifications/whatever", "params": {"a": 1}})
        server.send({"jsonrpc": "2.0", "method": "notifications/roots/list_changed"})
        server.send({"jsonrpc": "2.0", "id": "after", "method": "ping"})
        self.assertEqual(server.recv(), {"jsonrpc": "2.0", "id": "after", "result": {}})
        self.assertEqual(server.close(), 0)

    def test_exit_on_end_of_input(self):
        server = self.start()
        server.initialize()
        started = time.monotonic()
        self.assertEqual(server.close(), 0)
        self.assertLess(time.monotonic() - started, PROMPT_REPLY_SECONDS * 2)

    def test_exit_on_end_of_input_before_anything(self):
        server = self.start()
        self.assertEqual(server.close(), 0)
        self.assertEqual(server.stdout, b"")


class TestMalformedInput(ServerTestCase):
    def test_malformed_json_is_not_answered_on_stdout(self):
        server = self.start()
        server.initialize()
        server.send_raw(b'{"jsonrpc": "2.0", "id": 5, "method": \n')
        server.send_raw(b"[1, 2]\n")
        server.send_raw(b"42\n")
        server.send({"jsonrpc": "2.0", "id": "next", "method": "ping"})
        self.assertEqual(server.recv(), {"jsonrpc": "2.0", "id": "next", "result": {}})
        self.assertEqual(server.close(), 0)
        self.assertTrue(server.stderr.strip(), "diagnostics expected on stderr")

    def test_invalid_request_with_known_id(self):
        server = self.start()
        server.initialize()
        server.send({"jsonrpc": "2.0", "id": 11})
        reply = server.recv()
        self.assertEqual(reply["id"], 11)
        self.assertEqual(reply["error"]["code"], INVALID_REQUEST)
        server.send({"jsonrpc": "1.0", "id": 12, "method": "ping"})
        reply = server.recv()
        self.assertEqual(reply["id"], 12)
        self.assertEqual(reply["error"]["code"], INVALID_REQUEST)
        server.send({"jsonrpc": "2.0", "id": 13, "method": 5})
        reply = server.recv()
        self.assertEqual(reply["id"], 13)
        self.assertEqual(reply["error"]["code"], INVALID_REQUEST)
        self.assertEqual(server.close(), 0)


    def test_too_deeply_nested_line_is_a_parse_error(self):
        server = self.start(env=home_env(self))
        server.initialize()
        server.send({"jsonrpc": "2.0", "id": "call", "method": "tools/call", "params": {
            "name": DETAILS_TOOL, "arguments": {"section": "overview", "run_id": "no-such-id"}}})
        server.send_raw(b"[" * DEEP_NESTING + b"\n")
        server.send({"jsonrpc": "2.0", "id": "after", "method": "ping"})
        replies = {}
        while len(replies) < 2:
            msg = server.recv()
            replies[msg["id"]] = msg
        self.assertEqual(replies["after"], {"jsonrpc": "2.0", "id": "after", "result": {}})
        self.assertIs(replies["call"]["result"]["isError"], False)
        self.assertEqual(server.close(), 0)
        self.assertIn(b"parse error", server.stderr)
        self.assertNotIn(b"Traceback", server.stderr)

    def test_balanced_too_deep_line_is_a_parse_error(self):
        server = self.start()
        server.initialize()
        server.send_raw(b"[" * BALANCED_DEEP_NESTING + b"]" * BALANCED_DEEP_NESTING + b"\n")
        server.send({"jsonrpc": "2.0", "id": "after", "method": "ping"})
        self.assertEqual(server.recv(), {"jsonrpc": "2.0", "id": "after", "result": {}})
        self.assertEqual(server.close(), 0)
        self.assertIn(b"parse error", server.stderr)
        self.assertNotIn(b"Traceback", server.stderr)

    def test_deeply_nested_tool_name_never_stops_the_server(self):
        # Depths on both sides of each interpreter's parsing limit: where the line
        # parses, the name is not a string and the call is refused by name.
        server = self.start()
        server.initialize()
        for depth in (3, 500, 50000, DEEP_NESTING):
            deep = "[" * depth + "]" * depth
            server.send_raw((
                '{"jsonrpc":"2.0","id":"c%d","method":"tools/call","params":{"name":%s}}\n'
                % (depth, deep)).encode("ascii"))
            server.send({"jsonrpc": "2.0", "id": "p%d" % depth, "method": "ping"})
            while True:
                msg = server.recv()
                if msg.get("id") == "p%d" % depth:
                    break
                self.assertEqual(msg, {"jsonrpc": "2.0", "id": "c%d" % depth, "error": {
                    "code": -32602, "message": "Unknown tool: the name was not a string."}})
        self.assertEqual(server.close(), 0)
        self.assertNotIn(b"Traceback", server.stderr)

    def test_unknown_tool_reply(self):
        server = self.start()
        server.initialize()
        expected = (
            ("no_such_tool", "Unknown tool: no_such_tool"),
            (["council_ping"], "Unknown tool: the name was not a string."),
            (7, "Unknown tool: the name was not a string."),
            (None, "Unknown tool: the name was not a string."),
        )
        for number, (name, message) in enumerate(expected):
            server.send({"jsonrpc": "2.0", "id": number, "method": "tools/call",
                         "params": {"name": name}})
            self.assertEqual(server.recv(), {"jsonrpc": "2.0", "id": number, "error": {
                "code": -32602, "message": message}})

    def test_nesting_near_the_interpreter_limit_never_stops_the_server(self):
        tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp)
        server = self.start(env=clean_env({LOG_ENV: os.path.join(tmp, "protocol.log")}))
        limit = sys.getrecursionlimit()
        for depth in range(limit - 40, limit + 10, 2):
            deep = "[" * depth + "]" * depth
            server.send_raw((
                '{"jsonrpc":"2.0","id":"i%d","method":"initialize",'
                '"params":{"protocolVersion":"%s","deep":%s}}\n'
                % (depth, PROTOCOL_VERSION, deep)).encode("ascii"))
            server.send_raw((
                '{"jsonrpc":"2.0","id":"c%d","method":"tools/call","params":{"name":%s}}\n'
                % (depth, deep)).encode("ascii"))
            server.send({"jsonrpc": "2.0", "id": "p%d" % depth, "method": "ping"})
            while server.recv().get("id") != "p%d" % depth:
                pass
        self.assertEqual(server.close(), 0)
        self.assertNotIn(b"Traceback", server.stderr)

    def test_malformed_notification_gets_no_reply(self):
        server = self.start()
        server.initialize()
        for msg in ({"jsonrpc": "1.0", "method": "notifications/x"},
                    {"jsonrpc": "2.0", "method": 5},
                    {"method": "notifications/x"},
                    {"jsonrpc": "2.0"}):
            server.send(msg)
        server.send({"jsonrpc": "2.0", "id": "after", "method": "ping"})
        self.assertEqual(server.recv(), {"jsonrpc": "2.0", "id": "after", "result": {}})
        self.assertEqual(server.drain(0.1), [])
        self.assertEqual(server.close(), 0)

    def test_invalid_ids_get_no_reply(self):
        server = self.start()
        server.initialize()
        for bad in (None, 1.5, True, {"a": 1}, [1]):
            server.send({"jsonrpc": "2.0", "id": bad, "method": "ping"})
        server.send({"jsonrpc": "2.0", "id": "after", "method": "ping"})
        self.assertEqual(server.recv(), {"jsonrpc": "2.0", "id": "after", "result": {}})
        self.assertEqual(server.drain(0.1), [])
        self.assertEqual(server.close(), 0)


class TestManifestRead(ServerTestCase):
    def test_too_deeply_nested_manifest_is_unreadable(self):
        command = plugin_copy(self, "[" * DEEP_NESTING)
        env = clean_env({OPTION_ENV_PREFIX + API_KEY_OPTION.upper(): FAKE_KEY})
        server = self.start(command=command, env=env)
        self.assertEqual(server.initialize()["result"]["serverInfo"]["version"], "unknown")
        tools = server.request(1, "tools/list")["result"]["tools"]
        self.assertEqual([tool["name"] for tool in tools], list(TOOL_NAMES))
        self.assertEqual(server.close(), 0)
        self.assertIn(b"cannot read the plugin manifest", server.stderr)
        self.assertNotIn(b"Traceback", server.stderr)
        self.assertNotIn(FAKE_KEY.encode("utf-8"), server.stdout + server.stderr)

    def test_manifest_that_is_not_an_object_is_reported(self):
        server = self.start(command=plugin_copy(self, "[1, 2]"))
        self.assertEqual(server.initialize()["result"]["serverInfo"]["version"], "unknown")
        self.assertEqual(server.close(), 0)
        self.assertIn(b"plugin manifest", server.stderr)


class TestOutput(unittest.TestCase):
    def test_writes_never_overlap(self):
        module = load_server_module()
        entered, second_started = threading.Event(), threading.Event()
        guard = threading.Lock()
        state = {"writers": 0, "overlap": False, "writes": []}

        class Stream:
            def write(self, data):
                with guard:
                    state["writers"] += 1
                    first = not state["writes"] and not entered.is_set()
                    if state["writers"] > 1:
                        state["overlap"] = True
                        second_started.set()
                entered.set()
                if first:
                    second_started.wait(OVERLAP_WINDOW_SECONDS)
                with guard:
                    state["writes"].append(data)
                    state["writers"] -= 1

            def flush(self):
                pass

        out = module.Output(Stream())
        first = threading.Thread(target=out.send, args=({"jsonrpc": "2.0", "method": "a"},))
        first.start()
        self.assertTrue(entered.wait(WAIT_SECONDS))
        second = threading.Thread(target=out.send, args=({"jsonrpc": "2.0", "method": "b"},))
        second.start()
        first.join(WAIT_SECONDS)
        second.join(WAIT_SECONDS)
        self.assertFalse(state["overlap"], "two writes to stdout overlapped")
        self.assertEqual(b"".join(state["writes"]).count(b"\n"), 2)


class TestTools(ServerTestCase):
    def list_tools(self, server):
        reply = server.request("list", "tools/list", {})
        return {tool["name"]: tool for tool in reply["result"]["tools"]}

    def test_tools_list(self):
        server = self.start()
        server.initialize()
        tools = self.list_tools(server)
        self.assertEqual(set(tools), set(TOOL_NAMES))
        for tool in tools.values():
            self.assertIsInstance(tool["description"], str)
            schema = tool["inputSchema"]
            self.assertEqual(schema["type"], "object")
            self.assertIs(schema["additionalProperties"], False)
        self.assertEqual(tools[DETAILS_TOOL]["inputSchema"]["required"], ["section"])
        self.assertEqual(server.close(), 0)

    def test_unknown_tool_is_a_protocol_error(self):
        server = self.start()
        server.initialize()
        reply = server.request(41, "tools/call", {"name": "no_such_tool", "arguments": {}})
        self.assertEqual(reply["error"]["code"], INVALID_PARAMS)
        self.assertEqual(server.close(), 0)

    def test_bad_arguments_are_tool_errors(self):
        server = self.start(env=home_env(self))
        server.initialize()
        bad = [
            {"section": 5},
            {"section": "overview", "item": 3},
            {"section": "overview", "run_id": None},
            {"section": "overview", "unexpected": 1},
        ]
        for n, args in enumerate(bad):
            reply = server.request(50 + n, "tools/call", {"name": DETAILS_TOOL, "arguments": args})
            self.assertIs(reply["result"]["isError"], True, args)
            self.assertEqual(reply["result"]["content"][0]["type"], "text")
        reply = server.request(60, "tools/call", {"name": DETAILS_TOOL, "arguments": [1]})
        self.assertEqual(reply["error"]["code"], INVALID_PARAMS)
        self.assertEqual(server.close(), 0)


class TestStartCommand(ServerTestCase):
    def make_decoy(self):
        decoy = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, decoy)
        marker = os.path.join(decoy, "DECOY_RAN")
        trap = (
            "open(%r, 'a').write(__name__ + '\\n')\n"
            "raise SystemExit('decoy imported')\n" % marker
        )
        os.mkdir(os.path.join(decoy, "backend"))
        for rel in ("json.py", os.path.join("backend", "__init__.py"),
                    os.path.join("backend", "mcp_server.py"), os.path.join("backend", "config.py"),
                    os.path.join("backend", "orchestrator.py"), os.path.join("backend", "gate.py")):
            with open(os.path.join(decoy, rel), "w", encoding="utf-8") as handle:
                handle.write(trap)
        return decoy, marker

    def test_decoys_in_cwd_and_pythonpath_are_not_imported(self):
        decoy, marker = self.make_decoy()
        server = self.start(cwd=decoy, env=home_env(self, {"PYTHONPATH": decoy}))
        server.initialize()
        reply = server.request(1, "tools/call", {"name": DETAILS_TOOL,
                                                 "arguments": {"section": "overview"}})
        self.assertIs(reply["result"]["isError"], False, reply)
        self.assertEqual(server.close(), 0)
        self.assertFalse(os.path.exists(marker), "a decoy module ran")


class TestProtocolLog(ServerTestCase):
    def test_log_records_methods_and_handshake_params(self):
        tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp)
        log_path = os.path.join(tmp, "protocol.log")
        server = self.start(env=clean_env({LOG_ENV: log_path}))
        server.request(1, "server/discover", {"probe": "x"})
        server.initialize()
        server.request(2, "ping", {"probe": "p"})
        server.request(3, "tools/list", {"cursor": "c"})
        self.assertEqual(server.close(), 0)
        with open(log_path, encoding="utf-8") as handle:
            entries = [json.loads(line) for line in handle]
        methods = [e["method"] for e in entries]
        self.assertEqual(methods, ["server/discover", "initialize",
                                   "notifications/initialized", "ping", "tools/list"])
        self.assertEqual(entries[0]["params"], {"probe": "x"})
        self.assertEqual(entries[1]["params"]["protocolVersion"], PROTOCOL_VERSION)
        self.assertEqual(entries[1]["params"]["clientInfo"]["name"], "unit-test")
        for entry in entries[2:]:
            self.assertNotIn("params", entry)
        offsets = [e["t"] for e in entries]
        self.assertEqual(offsets, sorted(offsets))
        self.assertGreaterEqual(offsets[0], 0)

    def test_no_log_without_the_variable(self):
        tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp)
        env = clean_env({"HOME": tmp, "TMPDIR": tmp})
        server = self.start(cwd=tmp, env=env)
        server.initialize()
        server.request(2, "ping")
        self.assertEqual(server.close(), 0)
        self.assertEqual(os.listdir(tmp), [])


class TestSecrecy(ServerTestCase):
    def test_key_never_appears_in_any_output(self):
        tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp)
        log_path = os.path.join(tmp, "protocol.log")
        env = home_env(self, {
            OPTION_ENV_PREFIX + API_KEY_OPTION.upper(): FAKE_KEY,
            OPTION_ENV_PREFIX + "CHAIRMAN_MODEL": "x/y",
            LOG_ENV: log_path,
        })
        server = self.start(env=env)
        server.initialize()
        server.send_raw(b"not json\n")
        texts = []
        for req_id, params in (
                (1, {"name": DETAILS_TOOL, "arguments": {"section": "overview"}}),
                (2, {"name": "council_start", "arguments": {"package": {}},
                     "_meta": {"progressToken": 1}}),
                (3, {"name": "council_run", "arguments": {"run_id": 7}}),
                (4, {"name": DETAILS_TOOL, "arguments": {"section": 5}})):
            reply = server.request(req_id, "tools/call", params)
            texts.append(reply["result"]["content"][0]["text"])
        server.request(5, "no/such")
        self.assertEqual(server.close(), 0)
        with open(log_path, encoding="utf-8") as handle:
            log_text = handle.read()
        streams = [("stdout", server.stdout.decode("utf-8")),
                   ("stderr", server.stderr.decode("utf-8", "replace")),
                   ("protocol log", log_text)]
        streams += [("tool result %d" % n, text) for n, text in enumerate(texts)]
        windows = [FAKE_KEY[i:i + 8] for i in range(len(FAKE_KEY) - 7)]
        for name, text in streams:
            for window in windows:
                self.assertNotIn(window, text, name)


if __name__ == "__main__":
    unittest.main()
