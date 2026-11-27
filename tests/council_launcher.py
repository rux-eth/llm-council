"""Test launcher: serves the tool server with the fake OpenRouter.

Tests and test sessions only. The plugin's manifest never names this file;
the shipped entry point builds the real transport. Started as a script:

    python3 -I tests/council_launcher.py --script SCRIPT.json --request-log LOG.jsonl

With -I, sys.path holds neither the working directory nor this folder, so the
first lines below put the plugin root and tests/ on it. The launcher builds a
FakeOpenRouter from the script and calls the same serve function as the
shipped entry point, so the permission gate's ticket check stays in front of
every paid tool.

The script is a JSON object:

    {
      "models": ["lab-a/one", ...],            optional; default: the configured ids
      "prices": {"prompt": "0", "completion": "0.000001"},   optional
      "default_delay_seconds": 0,               optional
      "replies": {"pass": [...], "second_look": [...], "answer": [...],
                  "review": [...], "chairman": [...]}
    }

Each chat request is named by its prompt (a checker pass, the second look, a
stage 1 answer, a stage 2 review, the chairman), never by its model, since one
model id can serve several kinds. The n-th request of a kind takes the n-th
reply of that kind; once a kind's list is used up, its default reply is
given. A reply is one of {"preset": NAME}, {"content": TEXT}, {"json": VALUE}
(sent as the message text), {"error": {"status": N, "message": TEXT}} (an
OpenRouter error body) or {"timeout": true}, with an optional
"delay_seconds" and "usage". In a content text, {model} is replaced by the
model id and {ranking} by a ranking of the labels the review request shows.

The request log, one JSON line per request, holds only: seq, kind, model,
body_bytes, reply_index (null for a default reply) and the monotonic started
and ended seconds. It never holds a header or any body text.
"""

import os
import sys

TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
PLUGIN_ROOT = os.path.dirname(TESTS_DIR)
for _path in (TESTS_DIR, PLUGIN_ROOT):
    if _path in sys.path:
        sys.path.remove(_path)
    sys.path.insert(0, _path)

import argparse  # noqa: E402
import json  # noqa: E402
import re  # noqa: E402
import threading  # noqa: E402
import time  # noqa: E402

import fake_openrouter as fake_or  # noqa: E402  (also installs the network guard)
from backend import checker, config, council  # noqa: E402

LAUNCHER_PATH = os.path.abspath(__file__)
SCRIPT_ARGUMENT = "--script"
LOG_ARGUMENT = "--request-log"

TOOL_NAMES = ("council_start", "council_check", "council_run", "council_details")

KIND_PASS = "pass"
KIND_SECOND_LOOK = "second_look"
KIND_ANSWER = "answer"
KIND_REVIEW = "review"
KIND_CHAIRMAN = "chairman"
KIND_MODELS = "models"
KIND_UNKNOWN = "unknown"
CHAT_KINDS = (KIND_PASS, KIND_SECOND_LOOK, KIND_ANSWER, KIND_REVIEW, KIND_CHAIRMAN)

LOG_FIELDS = ("seq", "kind", "model", "body_bytes", "reply_index", "started", "ended")

DEFAULT_PRICES = {"prompt": "0", "completion": "0.000001"}
DEFAULT_USAGE = {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15, "cost": 0.001}

STAGE_STARTS = (
    (KIND_ANSWER, council.STAGE1_PROMPT.split("{", 1)[0]),
    (KIND_REVIEW, council.STAGE2_PROMPT.split("{", 1)[0]),
    (KIND_CHAIRMAN, council.STAGE3_PROMPT.split("{", 1)[0]),
)

PRESETS = {
    "pass_sufficient": {"json": {"verdict": checker.VERDICT_SUFFICIENT, "gaps": [],
                                 "leading_language": []}},
    "pass_with_gaps": {"json": {
        "verdict": checker.VERDICT_INSUFFICIENT,
        "gaps": [
            {"needed": "what was decided earlier in this session",
             "why": "if it was decided the answer follows it, if not it is open",
             "where": checker.WHERE_SESSION, "blocking": True},
            {"needed": "the current limits in the configuration file",
             "why": "if they are low the plan fails, if high it works",
             "where": checker.WHERE_FILE, "blocking": False},
            {"needed": "the team's budget for this quarter",
             "why": "if it is small the answer is no, if large it is yes",
             "where": checker.WHERE_USER, "blocking": True},
        ],
        "leading_language": ["obviously the better option"],
    }},
    "second_look_no_splits": {"json": {"splits": []}},
    "answer": {"content": "Answer from {model}.\nBottom line: yes.\nStrongest reason this "
                          "could be wrong: none known.\nWhat would change it: a new fact."},
    "review": {"content": "Each response is fine.\n\nFINAL RANKING:\n{ranking}"},
    "chairman_full": {"content": "The council's answer is yes.\n\nCOUNCIL FIELDS:\npositions: 1\n"
                                 "largest_group: 4\nobjection_stands: no\n"
                                 "grounded_in_supplied_material: yes\nlower_label: no"},
    "openrouter_error": {"error": {"status": 502, "message": "The upstream provider failed."}},
}

DEFAULT_PRESET = {
    KIND_PASS: "pass_sufficient",
    KIND_SECOND_LOOK: "second_look_no_splits",
    KIND_ANSWER: "answer",
    KIND_REVIEW: "review",
    KIND_CHAIRMAN: "chairman_full",
}

_REVIEW_LABEL = re.compile(r"^Response ([A-Z]):$", re.M)


def command(script_path, log_path, python="python3"):
    """The command that starts the launcher with this script and log."""
    return [python, "-I", LAUNCHER_PATH, SCRIPT_ARGUMENT, script_path, LOG_ARGUMENT, log_path]


def parse_arguments(argv):
    parser = argparse.ArgumentParser(description="Serve the tool server with a scripted fake.")
    parser.add_argument(SCRIPT_ARGUMENT, dest="script", required=True)
    parser.add_argument(LOG_ARGUMENT, dest="request_log", required=True)
    return parser.parse_args(argv)


def classify(request):
    """The kind of one chat request, read from its prompt."""
    messages = request.get("messages") if isinstance(request, dict) else None
    if not isinstance(messages, list) or not messages:
        return KIND_UNKNOWN
    first = messages[0]
    if first.get("role") == "system":
        if first.get("content") == checker.CHECKER_SYSTEM_PROMPT:
            return KIND_PASS
        if first.get("content") == checker.SECOND_LOOK_SYSTEM_PROMPT:
            return KIND_SECOND_LOOK
        return KIND_UNKNOWN
    text = messages[-1].get("content")
    if isinstance(text, str):
        for kind, start in STAGE_STARTS:
            if text.startswith(start):
                return kind
    return KIND_UNKNOWN


class ScriptedReplies(object):
    """The chat reply function given to the fake: by kind, then by order."""

    def __init__(self, script):
        self.replies = script.get("replies") or {}
        self.default_delay = script.get("default_delay_seconds", 0)
        self.lock = threading.Lock()
        self.counts = {}
        self.local = threading.local()

    def __call__(self, request):
        kind = classify(request)
        with self.lock:
            number = self.counts.get(kind, 0)
            self.counts[kind] = number + 1
        entries = self.replies.get(kind) or []
        if number < len(entries):
            entry, self.local.index = entries[number], number
        elif kind in DEFAULT_PRESET:
            entry, self.local.index = {"preset": DEFAULT_PRESET[kind]}, None
        else:
            raise AssertionError("the launcher cannot name this chat request")
        delay = entry.get("delay_seconds", self.default_delay)
        if delay:
            time.sleep(delay)
        return build_reply(entry, request)


def build_reply(entry, request):
    if "preset" in entry:
        base = dict(PRESETS[entry["preset"]])
        base.update({k: v for k, v in entry.items() if k != "preset"})
        entry = base
    usage = entry.get("usage", DEFAULT_USAGE)
    if entry.get("timeout"):
        return fake_or.timeout()
    if "error" in entry:
        return fake_or.error_reply(entry["error"]["status"], entry["error"]["message"])
    if "json" in entry:
        return fake_or.chat_reply(json.dumps(entry["json"]), usage=dict(usage))
    text = entry["content"].replace("{model}", str(request.get("model")))
    if "{ranking}" in text:
        labels = _REVIEW_LABEL.findall(request["messages"][-1]["content"])
        ranking = "\n".join("%d. Response %s" % (n, label) for n, label in enumerate(labels, 1))
        text = text.replace("{ranking}", ranking)
    return fake_or.chat_reply(text, usage=dict(usage))


class LoggedTransport(object):
    """The fake, with one log line per request that holds no header and no body text."""

    def __init__(self, fake, replies, log_path):
        self.fake = fake
        self.replies = replies
        self.log_path = log_path
        self._lock = threading.Lock()
        self._seq = 0
        with open(log_path, "a", encoding="utf-8"):
            pass

    def send(self, method, url, headers, body, timeout):
        parsed = None
        if body:
            try:
                parsed = json.loads(body.decode("utf-8"))
            except ValueError:
                parsed = None
        kind = KIND_MODELS if url == fake_or.MODELS_URL else classify(parsed)
        model = parsed.get("model") if isinstance(parsed, dict) else None
        with self._lock:
            self._seq += 1
            seq = self._seq
        self.replies.local.index = None
        started = time.monotonic()
        try:
            return self.fake.send(method, url, headers, body, timeout)
        finally:
            entry = {"seq": seq, "kind": kind, "model": model if isinstance(model, str) else None,
                     "body_bytes": len(body) if body else 0,
                     "reply_index": getattr(self.replies.local, "index", None),
                     "started": started, "ended": time.monotonic()}
            with self._lock:
                with open(self.log_path, "a", encoding="utf-8") as handle:
                    handle.write(json.dumps(entry, sort_keys=True) + "\n")


def build_transport(script, log_path, default_models=()):
    prices = script.get("prices") or DEFAULT_PRICES
    models = script.get("models")
    if models is None:
        models = list(default_models)
    fake = fake_or.FakeOpenRouter().serve_model_list(
        [{"id": model, "pricing": dict(prices)} for model in models])
    replies = ScriptedReplies(script)
    fake.respond_to_every_chat(replies)
    return LoggedTransport(fake, replies, log_path)


def configured_models():
    """The configured model ids, or none when the settings cannot be read."""
    try:
        return config.configured_model_ids(config.load_config(os.environ))
    except config.ConfigError:
        return ()


def main(argv=None):
    args = parse_arguments(sys.argv[1:] if argv is None else argv)
    with open(args.script, encoding="utf-8") as handle:
        script = json.load(handle)
    transport = build_transport(script, args.request_log, configured_models())
    # Imported here: importing the server moves this process's stdout to stderr.
    from backend import mcp_server
    return mcp_server.serve_with(transport)


if __name__ == "__main__":
    sys.exit(main())
