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
PING_TOOL = "council_ping"
MARKED_TOOL = "council_ping_marked"
MARKER = "anthropic/requiresUserInteraction"
MARKED_TOOL_TEXT = "council_ping_marked: ok"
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
    """A temporary plugin root holding a copy of the server and the given
    manifest text. Returns the command that starts the copy."""
    root = tempfile.mkdtemp()
    test.addCleanup(shutil.rmtree, root)
    os.mkdir(os.path.join(root, "backend"))
    os.mkdir(os.path.join(root, ".claude-plugin"))
    shutil.copy(SERVER_PATH, os.path.join(root, "backend", "mcp_server.py"))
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
            "openrouter_api_key", "council_models", "chairman_model",
            "checker_model", "checker_max_passes", "staleness_days",
            "confidence_high_agreement", "confidence_medium_agreement",
            "confidence_ranking_consensus", "confidence_ranking_min_voters",
            "per_run_limit_usd", "monthly_limit_usd", "save_runs", "runs_dir",
            "min_answers", "request_timeout_seconds", "max_output_tokens",
            "ledger_path", "estimate_answer_tokens", "estimate_reasoning_multiplier",
            "estimate_bytes_per_token", "details_max_chars", "run_deadline_seconds",
            "ticket_lifetime_seconds", "run_lifetime_seconds",
        })
        key = options["openrouter_api_key"]
        self.assertEqual(key["type"], "string")
        self.assertIs(key["sensitive"], True)
        self.assertIs(key["required"], True)
        self.assertNotIn("default", key)
        models = options["council_models"]
        self.assertEqual(models["type"], "string")
        self.assertIs(models["multiple"], True)
        self.assertEqual(models["default"], [
            "openai/gpt-6.2-astra", "google/gemini-4-argon",
            "anthropic/claude-sonnet-5.5", "x-ai/grok-4.7",
        ])
        self.assertEqual(options["chairman_model"]["type"], "string")
        self.assertEqual(options["chairman_model"]["default"], "google/gemini-4-argon")
        self.assertEqual(options["per_run_limit_usd"]["type"], "number")
        self.assertEqual(options["per_run_limit_usd"]["default"], 2.00)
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
        server = self.start()
        server.initialize()
        server.send({"jsonrpc": "2.0", "id": "call", "method": "tools/call", "params": {
            "name": PING_TOOL, "arguments": {"sleep_seconds": 0.2}}})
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
        report = call_result_json(self, server.request(1, "tools/call", {"name": PING_TOOL}))
        self.assertEqual(report["options"], {})
        self.assertEqual(server.close(), 0)
        self.assertIn(b"cannot read the plugin manifest", server.stderr)
        self.assertNotIn(b"Traceback", server.stderr)
        self.assertNotIn(FAKE_KEY.encode("utf-8"), server.stdout + server.stderr)

    def test_manifest_that_is_not_an_object_is_reported(self):
        server = self.start(command=plugin_copy(self, "[1, 2]"))
        self.assertEqual(server.initialize()["result"]["serverInfo"]["version"], "unknown")
        self.assertEqual(server.close(), 0)
        self.assertIn(b"plugin manifest", server.stderr)

    def test_key_is_excluded_by_variable_name(self):
        manifest = load_manifest()
        plain = {"type": "string", "title": "T", "description": "D."}
        manifest["userConfig"] = {
            "chairman_model": dict(plain),
            "OPENROUTER_API_KEY": dict(plain),
            "OpenRouter_Api_Key": dict(plain),
        }
        env = clean_env({
            OPTION_ENV_PREFIX + API_KEY_OPTION.upper(): FAKE_KEY,
            OPTION_ENV_PREFIX + "CHAIRMAN_MODEL": "x/y",
        })
        server = self.start(command=plugin_copy(self, json.dumps(manifest)), env=env)
        server.initialize()
        report = call_result_json(self, server.request(1, "tools/call", {"name": PING_TOOL}))
        self.assertEqual(report["options"], {"chairman_model": "x/y"})
        self.assertIs(report["key_present"], True)
        self.assertEqual(server.close(), 0)
        self.assertNotIn(FAKE_KEY.encode("utf-8"), server.stdout + server.stderr)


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
        self.assertEqual(set(tools), {PING_TOOL, MARKED_TOOL})
        for tool in tools.values():
            self.assertIsInstance(tool["description"], str)
            schema = tool["inputSchema"]
            self.assertIsInstance(schema, dict)
            self.assertEqual(schema["type"], "object")
        props = tools[PING_TOOL]["inputSchema"]["properties"]
        self.assertEqual(props["message"]["type"], "string")
        self.assertEqual(props["sleep_seconds"]["type"], "number")
        self.assertEqual(props["progress_every_seconds"]["type"], "number")
        self.assertNotIn("required", tools[PING_TOOL]["inputSchema"])
        self.assertEqual(tools[MARKED_TOOL]["inputSchema"].get("properties", {}), {})
        self.assertIs(tools[MARKED_TOOL]["_meta"][MARKER], True)
        self.assertNotIn(MARKER, tools[PING_TOOL].get("_meta", {}))
        raw = [l for l in server.raw_lines if b'"list"' in l][0]
        self.assertIn(b'"anthropic/requiresUserInteraction": true', raw.replace(b'":true', b'": true'))
        self.assertEqual(server.close(), 0)

    def test_council_ping_reports_environment(self):
        data_dir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, data_dir)
        env = clean_env({
            "CLAUDE_PLUGIN_ROOT": REPO_ROOT,
            "CLAUDE_PLUGIN_DATA": data_dir,
            "CLAUDE_PROJECT_DIR": "/some/project",
            OPTION_ENV_PREFIX + "COUNCIL_MODELS": '["a/b","c/d"]',
            OPTION_ENV_PREFIX + "PER_RUN_LIMIT_USD": "2.5",
            OPTION_ENV_PREFIX + "SAVE_RUNS": "true",
            OPTION_ENV_PREFIX + "RUNS_DIR": "",
        })
        server = self.start(cwd=data_dir, env=env)
        server.initialize()
        reply = server.request(21, "tools/call", {
            "name": PING_TOOL,
            "arguments": {"message": "hello"},
            "_meta": {"progressToken": "tok", "claudecode/toolUseId": "x"},
            "extraField": 1,
        })
        report = call_result_json(self, reply)
        self.assertEqual(report["message"], "hello")
        self.assertIs(report["key_present"], False)
        self.assertEqual(report["options"], {
            "council_models": '["a/b","c/d"]',
            "chairman_model": None,
            "checker_model": None,
            "checker_max_passes": None,
            "confidence_high_agreement": None,
            "confidence_medium_agreement": None,
            "confidence_ranking_consensus": None,
            "confidence_ranking_min_voters": None,
            "staleness_days": None,
            "per_run_limit_usd": "2.5",
            "monthly_limit_usd": None,
            "save_runs": "true",
            "runs_dir": "",
            "min_answers": None,
            "request_timeout_seconds": None,
            "max_output_tokens": None,
            "ledger_path": None,
            "estimate_answer_tokens": None,
            "estimate_reasoning_multiplier": None,
            "estimate_bytes_per_token": None,
            "details_max_chars": None,
            "run_deadline_seconds": None,
            "ticket_lifetime_seconds": None,
            "run_lifetime_seconds": None,
        })
        self.assertEqual(report["sys_executable"], sys.executable)
        self.assertIsInstance(report["sys_version"], str)
        self.assertEqual(os.path.realpath(report["cwd"]), os.path.realpath(data_dir))
        self.assertEqual(report["sys_path"][0], REPO_ROOT)
        self.assertNotIn(data_dir, report["sys_path"])
        self.assertEqual(report["plugin_root"], REPO_ROOT)
        self.assertEqual(report["plugin_data"], data_dir)
        self.assertEqual(report["project_dir"], "/some/project")
        self.assertEqual(sorted(report["extra_param_fields"]), ["_meta", "extraField"])
        self.assertEqual(sorted(report["meta_keys"]), ["claudecode/toolUseId", "progressToken"])
        self.assertEqual(server.close(), 0)

    def test_council_ping_absent_values_are_null(self):
        server = self.start()
        server.initialize()
        report = call_result_json(self, server.request(22, "tools/call", {"name": PING_TOOL}))
        self.assertNotIn("message", {k for k, v in report.items() if v is not None})
        self.assertIsNone(report["plugin_root"])
        self.assertIsNone(report["plugin_data"])
        self.assertIsNone(report["project_dir"])
        self.assertTrue(all(v is None for v in report["options"].values()))
        self.assertNotIn(API_KEY_OPTION, report["options"])
        self.assertEqual(report["extra_param_fields"], [])
        self.assertEqual(report["meta_keys"], [])
        self.assertEqual(server.close(), 0)

    def test_marked_tool_returns_fixed_text(self):
        server = self.start()
        server.initialize()
        for req_id in (31, 32):
            reply = server.request(req_id, "tools/call", {"name": MARKED_TOOL, "arguments": {}})
            self.assertEqual(reply["result"], {
                "content": [{"type": "text", "text": MARKED_TOOL_TEXT}],
                "isError": False,
            })
        self.assertEqual(server.close(), 0)

    def test_unknown_tool_is_a_protocol_error(self):
        server = self.start()
        server.initialize()
        reply = server.request(41, "tools/call", {"name": "no_such_tool", "arguments": {}})
        self.assertEqual(reply["error"]["code"], INVALID_PARAMS)
        self.assertEqual(server.close(), 0)

    def test_bad_arguments_are_tool_errors(self):
        server = self.start()
        server.initialize()
        bad = [
            {"sleep_seconds": -1},
            {"sleep_seconds": 1e9},
            {"sleep_seconds": "1"},
            {"sleep_seconds": True},
            {"progress_every_seconds": 0},
            {"message": 5},
            {"unexpected": 1},
        ]
        for n, args in enumerate(bad):
            reply = server.request(50 + n, "tools/call", {"name": PING_TOOL, "arguments": args})
            self.assertIs(reply["result"]["isError"], True, args)
            self.assertEqual(reply["result"]["content"][0]["type"], "text")
        reply = server.request(60, "tools/call", {"name": PING_TOOL, "arguments": [1]})
        self.assertEqual(reply["error"]["code"], INVALID_PARAMS)
        self.assertEqual(server.close(), 0)

    def test_numbers_out_of_range_take_the_documented_path(self):
        server = self.start()
        server.initialize()
        cases = {
            "sleep_seconds": ("600", [10 ** 400, -10 ** 400, float("nan"), float("inf"),
                                      float("-inf"), -1, -0.001, 600.0001, True, False,
                                      "1", None, [1]]),
            "progress_every_seconds": ("0.05", [10 ** 400, float("nan"), float("inf"),
                                                0.01, -1, True, "1"]),
        }
        req_id = 100
        for argument, (bound, values) in cases.items():
            texts = set()
            for value in values:
                req_id += 1
                reply = server.request(req_id, "tools/call", {
                    "name": PING_TOOL, "arguments": {argument: value}})
                self.assertIn("result", reply, (argument, value, reply))
                self.assertIs(reply["result"]["isError"], True, (argument, value))
                texts.add(reply["result"]["content"][0]["text"])
            self.assertEqual(len(texts), 1, texts)
            text = texts.pop()
            self.assertTrue(text.startswith("The %s argument " % argument), text)
            self.assertIn(bound, text)
            self.assertIn("send", text)
            self.assertTrue(text.endswith("."), text)
        self.assertEqual(server.close(), 0)


class TestSleepingCalls(ServerTestCase):
    def test_progress_only_with_token_and_reader_not_blocked(self):
        server = self.start()
        server.initialize()
        server.send({"jsonrpc": "2.0", "id": "with", "method": "tools/call", "params": {
            "name": PING_TOOL,
            "arguments": {"sleep_seconds": 0.3, "progress_every_seconds": 0.05},
            "_meta": {"progressToken": "tok-1"},
        }})
        server.send({"jsonrpc": "2.0", "id": "without", "method": "tools/call", "params": {
            "name": PING_TOOL,
            "arguments": {"sleep_seconds": 0.3, "progress_every_seconds": 0.05},
        }})
        progress, replies = [], {}
        while len(replies) < 2:
            msg = server.recv()
            if msg.get("method") == "notifications/progress":
                progress.append(msg)
            else:
                replies[msg["id"]] = msg
        self.assertGreaterEqual(len(progress), 2)
        values = []
        for note in progress:
            self.assertNotIn("id", note)
            self.assertEqual(note["params"]["progressToken"], "tok-1")
            values.append(note["params"]["progress"])
        self.assertEqual(values, sorted(set(values)), "progress must strictly increase")
        for req_id in ("with", "without"):
            self.assertIs(replies[req_id]["result"]["isError"], False)
        self.assertEqual(server.close(), 0)

    def test_reader_not_blocked_by_a_sleeping_call(self):
        server = self.start()
        server.initialize()
        server.send({"jsonrpc": "2.0", "id": "long", "method": "tools/call", "params": {
            "name": PING_TOOL, "arguments": {"sleep_seconds": 30}}})
        server.send({"jsonrpc": "2.0", "id": "mid", "method": "ping"})
        self.assertEqual(server.recv(), {"jsonrpc": "2.0", "id": "mid", "result": {}})
        self.assertEqual(server.close(), 0)

    def test_cancelled_call_sends_nothing_further(self):
        server = self.start()
        server.initialize()
        sleep = 0.4
        started = time.monotonic()
        server.send({"jsonrpc": "2.0", "id": 77, "method": "tools/call", "params": {
            "name": PING_TOOL,
            "arguments": {"sleep_seconds": sleep, "progress_every_seconds": 0.05},
            "_meta": {"progressToken": 770},
        }})
        first = server.recv()
        self.assertEqual(first.get("method"), "notifications/progress")
        server.send({"jsonrpc": "2.0", "method": "notifications/cancelled",
                     "params": {"requestId": 77, "reason": "test"}})
        server.send({"jsonrpc": "2.0", "id": "after-cancel", "method": "ping"})
        # Progress written before the cancel was read may still be queued;
        # anything after the ping reply was written after the cancel.
        while True:
            msg = server.recv()
            if msg.get("id") == "after-cancel":
                break
            self.assertEqual(msg.get("method"), "notifications/progress", msg)
        remaining = started + sleep + 0.2 - time.monotonic()
        later = server.drain(max(remaining, 0.05))
        self.assertEqual(later, [], "messages after cancellation")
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
                    os.path.join("backend", "mcp_server.py")):
            with open(os.path.join(decoy, rel), "w", encoding="utf-8") as handle:
                handle.write(trap)
        return decoy, marker

    def test_decoys_in_cwd_and_pythonpath_are_not_imported(self):
        decoy, marker = self.make_decoy()
        env = clean_env({"PYTHONPATH": decoy})
        server = self.start(cwd=decoy, env=env)
        server.initialize()
        report = call_result_json(self, server.request(1, "tools/call", {"name": PING_TOOL}))
        self.assertEqual(server.close(), 0)
        self.assertFalse(os.path.exists(marker), "a decoy module ran")
        self.assertEqual(report["server_file"], SERVER_PATH)
        self.assertEqual(report["backend_origin"],
                         os.path.join(REPO_ROOT, "backend", "__init__.py"))
        json_dir = os.path.dirname(os.path.realpath(report["json_file"]))
        self.assertEqual(json_dir, os.path.dirname(os.path.realpath(json.__file__)))
        self.assertFalse(os.path.realpath(report["json_file"]).startswith(
            os.path.realpath(decoy)))
        self.assertNotIn(decoy, report["sys_path"])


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


class TestKeyPresence(ServerTestCase):
    def key_report(self, value):
        env = clean_env({OPTION_ENV_PREFIX + API_KEY_OPTION.upper(): value})
        server = self.start(env=env)
        server.initialize()
        report = call_result_json(self, server.request(1, "tools/call", {"name": PING_TOOL}))
        self.assertEqual(server.close(), 0)
        return report["key_present"], report["key_placeholder_unsubstituted"]

    def test_empty_key_is_not_present(self):
        self.assertEqual(self.key_report(""), (False, False))

    def test_unsubstituted_placeholder_is_flagged(self):
        self.assertEqual(self.key_report("${user_config.%s}" % API_KEY_OPTION), (True, True))


class TestSecrecy(ServerTestCase):
    def test_key_never_appears_in_any_output(self):
        tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp)
        log_path = os.path.join(tmp, "protocol.log")
        env = clean_env({
            OPTION_ENV_PREFIX + API_KEY_OPTION.upper(): FAKE_KEY,
            OPTION_ENV_PREFIX + "CHAIRMAN_MODEL": "x/y",
            LOG_ENV: log_path,
        })
        server = self.start(env=env)
        server.initialize()
        server.send_raw(b"not json\n")
        report = call_result_json(self, server.request(
            1, "tools/call", {"name": PING_TOOL, "arguments": {"message": "m"},
                              "_meta": {"progressToken": 1}}))
        self.assertIs(report["key_present"], True)
        server.request(2, "tools/call", {"name": MARKED_TOOL})
        server.request(3, "tools/call", {"name": PING_TOOL, "arguments": {"sleep_seconds": "x"}})
        server.request(4, "no/such")
        server.send({"jsonrpc": "2.0", "id": 5, "method": "tools/call", "params": {
            "name": PING_TOOL, "arguments": {"sleep_seconds": 0.15, "progress_every_seconds": 0.05},
            "_meta": {"progressToken": "t5"}}})
        while server.recv().get("id") != 5:
            pass
        self.assertEqual(server.close(), 0)
        with open(log_path, encoding="utf-8") as handle:
            log_text = handle.read()
        tool_texts = []
        for line in server.raw_lines:
            result = json.loads(line.decode("utf-8")).get("result")
            if isinstance(result, dict) and isinstance(result.get("content"), list):
                tool_texts.extend(item["text"] for item in result["content"])
        self.assertEqual(len(tool_texts), 4)
        streams = [("stdout", server.stdout.decode("utf-8")),
                   ("stderr", server.stderr.decode("utf-8", "replace")),
                   ("protocol log", log_text)]
        streams += [("tool result %d" % n, text) for n, text in enumerate(tool_texts)]
        windows = [FAKE_KEY[i:i + 8] for i in range(len(FAKE_KEY) - 7)]
        for name, text in streams:
            for window in windows:
                self.assertNotIn(window, text, name)
        # Only presence is reported: no value anywhere carries the key's length.
        for text in tool_texts:
            try:
                parsed = json.loads(text)
            except ValueError:
                parsed = text
            for leaf in leaves(parsed):
                if isinstance(leaf, bool):
                    continue
                self.assertNotEqual(leaf, len(FAKE_KEY), text)
                self.assertNotEqual(leaf, str(len(FAKE_KEY)), text)


if __name__ == "__main__":
    unittest.main()
