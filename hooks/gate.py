"""Entry point of the plugin's permission-gate hooks.

Started by hooks/hooks.json as a script, with the event as its argument:

    python3 -I ${CLAUDE_PLUGIN_ROOT}/hooks/gate.py pre-tool-use
    python3 -I ${CLAUDE_PLUGIN_ROOT}/hooks/gate.py prompt-expansion

With -I, sys.path holds neither the working directory nor the script's
folder, so the first lines below put the plugin root at the front of
sys.path, as the tool server does. The decisions are made in backend/gate.py.

The argument chooses the path before stdin is read. "prompt-expansion"
always exits 0 and prints nothing, whatever happens: a failure there can only
withhold a typed authorization. Any other argument, or none, takes the
PreToolUse path, which always ends in a printed decision or, when even that
cannot be printed, in exit code 2 with a sentence on stderr.
"""

import json
import os
import sys

PLUGIN_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if sys.path[:1] != [PLUGIN_ROOT]:
    sys.path.insert(0, PLUGIN_ROOT)

PROMPT_EXPANSION_ARGUMENT = "prompt-expansion"
# The only exit code Claude Code treats as blocking; used on the PreToolUse path only.
BLOCKING_EXIT_CODE = 2

# Kept here, not in backend/gate.py, because they must work when that module
# cannot be imported.
FALLBACK_DENY_REASON = (
    "The llm-council permission gate failed before it could check this call, so the call "
    "was refused. Try again; if this keeps happening, reinstall the llm-council plugin.")
UNDELIVERED_DECISION_REASON = (
    "The llm-council permission gate could not deliver its decision, so the call was "
    "refused. Try again; if this keeps happening, reinstall the llm-council plugin.")


def _fallback_decision():
    return json.dumps({"hookSpecificOutput": {
        "hookEventName": "PreToolUse",
        "permissionDecision": "deny",
        "permissionDecisionReason": FALLBACK_DENY_REASON,
    }}, ensure_ascii=True, separators=(",", ":"))


def run_prompt_expansion(clock):
    try:
        from backend import gate
        raw = sys.stdin.buffer.read()
        if clock is None:
            gate.prompt_expansion(raw, os.environ)
        else:
            gate.prompt_expansion(raw, os.environ, clock)
    except BaseException:  # nothing is printed and nothing is recorded on any failure
        pass
    return 0


def run_pre_tool_use(clock):
    text = None
    try:
        from backend import gate
        raw = sys.stdin.buffer.read()
        if clock is None:
            output = gate.pre_tool_use(raw, os.environ)
        else:
            output = gate.pre_tool_use(raw, os.environ, clock)
        text = gate.decision_text(output)
    except BaseException:  # any failure becomes the fallback deny below
        text = None
    if not text:
        text = _fallback_decision()
    try:
        sys.stdout.write(text)
        sys.stdout.flush()
        return 0
    except BaseException:  # the decision could not be printed: block with exit code 2
        sys.stdout = None  # so a failed flush at exit cannot replace the exit code
        try:
            sys.stderr.write(UNDELIVERED_DECISION_REASON + "\n")
            sys.stderr.flush()
        except BaseException:
            pass
        return BLOCKING_EXIT_CODE


def main(argv=None, clock=None):
    argv = sys.argv if argv is None else argv
    event = argv[1] if len(argv) > 1 else None
    if event == PROMPT_EXPANSION_ARGUMENT:
        return run_prompt_expansion(clock)
    return run_pre_tool_use(clock)


if __name__ == "__main__":
    sys.exit(main())
