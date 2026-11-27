"""The permission gate: what the hook decides and what the tool server checks.

The plugin's paid tools (council_start, council_check, council_run) run only
when the gate lets them. Two hook entries in hooks/hooks.json call this
module through hooks/gate.py, and the tool server calls it before any gated
handler:

- When the user types /llm-council:council, the UserPromptExpansion hook
  records one pending typed authorization for that session and prompt
  (prompt_expansion).
- Before each gated call, the PreToolUse hook decides allow, ask or deny
  (pre_tool_use). A start is allowed once for a typed command and asks
  otherwise; a check or a run is allowed only for a run record of the same
  session that is within its lifetime and its limits. Every call the hook
  lets through gets a one-time ticket bound to the call's tool_use_id.
- The tool server consumes that ticket before any handler runs
  (ServerGate.consume_ticket), and moves the run's pass and execution counts
  through three gate functions (create_run_record, record_pass,
  record_execution), each under one lock, on the stricter of memory and file.

Every record (pending authorization, run record, ticket) is a signed body
and an HMAC-SHA-256 tag. The tag key is derived in memory from the
OpenRouter API key by HKDF-SHA-256 (RFC 5869) and is never written anywhere;
neither is the API key. A key shorter than MIN_KEY_LENGTH is treated as
unset. Records live in the sub-folder "gate" of the plugin's data folder.

Everything fails closed: any doubt is a deny at the hook and a refusal at
the server. Gate functions return GATE_PASS (the value True) or a refusal
sentence, never None. Standard library only.
"""

import dataclasses
import errno
import hashlib
import hmac
import json
import math
import os
import re
import stat
import threading
import time
from typing import Optional

from .config import SETTINGS_BY_KEY, ConfigError, load_config
from .storage import is_run_id

# A gate function's answer when the step may go ahead. Callers test `is True`.
GATE_PASS = True

# -- Fixed values of the scheme --------------------------------------------

SCHEME_VERSION = 1
HKDF_SALT = "llm-council/gate/salt/v1".encode("utf-8")
HKDF_INFO = "llm-council/gate/key/v1".encode("utf-8")
GATE_KEY_LENGTH = 32
# A shorter API key is treated as unset by the gate.
MIN_KEY_LENGTH = 41

FILE_MODE = 0o600
FOLDER_MODE = 0o700
DATA_DIR_ENV = "CLAUDE_PLUGIN_DATA"
GATE_SUBFOLDER = "gate"

KIND_PENDING = "pending"
KIND_RUN = "run"
KIND_TICKET = "ticket"
RECORD_SUFFIX = ".json"
MARKER_SUFFIX = ".used"
TEMP_SUFFIX = ".tmp"
TEMP_HEX_CHARS = 8

# Field names of a record file and of a signed body.
BODY_FIELD = "body"
TAG_FIELD = "tag"
F_VERSION = "v"
F_KIND = "kind"
F_SESSION = "session_id"
F_ISSUED = "issued_at"
F_PROMPT = "prompt_id"
F_RUN = "run_id"
F_TOOL_USE = "tool_use_id"
F_TOOL = "tool"
F_CEILING = "pass_ceiling"
F_PASSES = "passes_used"
F_EXECUTED = "executed"

# The gated tools, by their server-side names and by the names Claude Code
# gives them from the plugin and server names.
TOOL_START = "council_start"
TOOL_CHECK = "council_check"
TOOL_RUN = "council_run"
GATED_TOOLS = (TOOL_START, TOOL_CHECK, TOOL_RUN)
FULL_NAME_PREFIX = "mcp__plugin_llm-council_council__"
FULL_TOOL_NAMES = {FULL_NAME_PREFIX + name: name for name in GATED_TOOLS}

# The call's own id, set by Claude Code in the tools/call request's _meta.
TOOL_USE_ID_META_KEY = "claudecode/toolUseId"

# Values Claude Code sends for the plugin's own typed command.
EXPANSION_EVENT = "UserPromptExpansion"
TYPED_COMMAND_NAME = "llm-council:council"
TYPED_EXPANSION_TYPE = "slash_command"
TYPED_COMMAND_SOURCE = "plugin"
PRE_TOOL_USE_EVENT = "PreToolUse"

# Permission modes with their own rules; any other string follows plan mode.
KNOWN_PERMISSION_MODES = frozenset(("default", "acceptEdits", "auto", "dontAsk", "bypassPermissions"))

DECISION_ALLOW = "allow"
DECISION_ASK = "ask"
DECISION_DENY = "deny"

TICKET_LIFETIME_SETTING = "ticket_lifetime_seconds"
RUN_LIFETIME_SETTING = "run_lifetime_seconds"
# The fewest passes a run may be created with: the lower bound of checker_max_passes.
MIN_PASS_CEILING = SETTINGS_BY_KEY["checker_max_passes"].minimum

STATUS_OK = "ok"
STATUS_ABSENT = "absent"
STATUS_INVALID = "invalid"
STATUS_EXPIRED = "expired"

# -- Reason texts shown by the hook ----------------------------------------

REASON_MODEL_STARTED = (
    "Claude wants to start an llm-council run that you did not type as a command. A run "
    "sends the question and its context to several models through OpenRouter and spends "
    "money from your OpenRouter account, up to the plugin's spending limits. Yes allows this "
    "one run; No refuses it and ends Claude's turn. You can also start a run yourself by "
    "typing /llm-council:council. If nobody answers, nothing runs.")
REASON_TYPED_PLAN = (
    "You typed /llm-council:council, and in plan mode Claude Code asks before every "
    "llm-council run. The run spends money from your OpenRouter account, up to the plugin's "
    "spending limits. Yes starts this one run; No refuses it and ends the command.")
_REASON_CONTINUE_PLAN = (
    "Claude wants to continue council run %s, which was already approved in this session. "
    "In plan mode Claude Code asks again before each further step of a run. Yes allows this "
    "one step; No refuses it and ends Claude's turn.")
REASON_TYPED_ALLOW = "You typed /llm-council:council, so this one run is approved."
REASON_RUN_ALLOW = "This step belongs to an llm-council run already approved in this session."
REASON_UNKNOWN_RUN = (
    "The llm-council run named in this call is not known, or its record could not be "
    "verified, so the call was refused. Start a new council run.")
REASON_OTHER_SESSION = (
    "The llm-council run named in this call belongs to another Claude Code session, so the "
    "call was refused. Start a new council run in this session.")
REASON_RUN_LIMITS = (
    "This llm-council run has used all of its checker passes or has already run the council, "
    "so the call was refused. Start a new council run if another answer is needed.")
REASON_RUN_EXPIRED = (
    "This llm-council run was approved too long ago and its approval has expired, so the call "
    "was refused. Start a new council run; the time allowed is the run_lifetime_seconds setting.")
REASON_MISSING_KEY = (
    "The OpenRouter API key for llm-council is missing or unusable, so the council tools are "
    "refused. Set the key in the plugin's settings for llm-council, then try again.")
REASON_MALFORMED = (
    "The llm-council permission gate could not read the details of this tool call, so the "
    "call was refused. Try again; if this keeps happening, update Claude Code and the plugin.")
REASON_SETTINGS = (
    "The llm-council permission gate could not read the plugin's settings, so the call was "
    "refused.")
INTERNAL_FAULT = (
    "The llm-council permission gate failed while checking this call, so nothing was run. "
    "Try again; if this keeps happening, reinstall the llm-council plugin.")

# -- Refusal sentences returned by the tool server -------------------------

REFUSE_NO_TICKET = (
    "This llm-council call was refused because the plugin's permission gate did not approve "
    "it: no approval ticket exists for this call. This happens when the plugin's hooks are "
    "switched off or failed, or when the gate refused the call and something overrode that. "
    "Nothing was run. Ask the user to start the council again with hooks enabled.")
REFUSE_NO_TOOL_USE_ID = (
    "This llm-council call was refused because it carries no call id from Claude Code, so "
    "the gate cannot match it to an approval. Nothing was run. Call the tool again from "
    "Claude Code.")
REFUSE_TICKET_USED = (
    "This llm-council call was refused because its approval was already used. Nothing was "
    "run. Each approval covers one call; start the council again.")
REFUSE_TICKET_INVALID = (
    "This llm-council call was refused because its approval ticket could not be verified. "
    "Nothing was run. Start the council again.")
REFUSE_TICKET_EXPIRED = (
    "This llm-council call was refused because its approval expired before the call arrived. "
    "Nothing was run. Start the council again; the time allowed is the "
    "ticket_lifetime_seconds setting.")
REFUSE_TICKET_OTHER_TOOL = (
    "This llm-council call was refused because its approval was given for a different "
    "council tool. Nothing was run. Start the council again.")
REFUSE_TICKET_OTHER_RUN = (
    "This llm-council call was refused because its approval was given for a different "
    "council run. Nothing was run. Call the tool again with the run id it was approved for.")
REFUSE_RUN_UNKNOWN = (
    "This llm-council call was refused because the council run it names is not known or has "
    "expired. Nothing was run. Start a new council run.")
REFUSE_RUN_OTHER_SESSION = (
    "This llm-council call was refused because the council run it names belongs to another "
    "Claude Code session. Nothing was run. Start a new council run in this session.")
REFUSE_MISSING_KEY = (
    "This llm-council call was refused because the OpenRouter API key is missing or unusable. "
    "Nothing was run. Ask the user to set the key in the plugin's settings for llm-council.")
REFUSE_SETTINGS = (
    "This llm-council call was refused because the plugin's settings could not be read. "
    "Nothing was run.")
REFUSE_MALFORMED_CALL = (
    "This llm-council call was refused because it is missing a required argument: a council "
    "check or run needs the run_id string that council_start returned. Nothing was run.")
REFUSE_NOT_AVAILABLE = (
    "This llm-council tool is not available in this version of the plugin. Nothing was run.")
REFUSE_RUN_EXISTS = (
    "The llm-council gate refused to create a council run because a run with this id "
    "already exists. Nothing was run. Start the council again for a new run id.")
REFUSE_BAD_ARGUMENT = (
    "The llm-council gate refused a step because it was called with an argument it cannot "
    "use. Nothing was run. This is a fault in the plugin; report it.")
REFUSE_PASS_CEILING = (
    "The llm-council gate refused another checker pass because this run has used all the "
    "passes the checker_max_passes setting allows. Nothing was run. Go ahead with the council "
    "run, or start a new run.")
REFUSE_PASS_AFTER_EXECUTION = (
    "The llm-council gate refused a checker pass because this run has already run the "
    "council. Nothing was run. Start a new council run.")
REFUSE_SECOND_EXECUTION = (
    "The llm-council gate refused to run the council again because this run has already "
    "run it once. Nothing was run. Start a new council run.")
REFUSE_STATE_WRITE = (
    "The llm-council gate could not write its records in the plugin's data folder, so this "
    "step was refused. Nothing was run. Check that the folder can be written, then start the "
    "council again.")
REFUSE_STATE_UNREADABLE = (
    "The llm-council gate could not read its records in the plugin's data folder, so this "
    "call was refused. Nothing was run. Check that the folder exists and can be read, then "
    "start the council again.")


class GateStateError(Exception):
    """The gate folder cannot be found or made."""


@dataclasses.dataclass(frozen=True)
class TicketAccepted:
    """The ticket check's answer when a call may go ahead. `session_id` comes
    from the ticket; for a start it is the server's only source of it."""

    tool: str
    session_id: str
    run_id: Optional[str]


def continuation_reason(run_id):
    """The plan-mode reason for a further step of an approved run. The run id
    is shown as a JSON string, so a control character in it is escaped."""
    return _REASON_CONTINUE_PLAN % json.dumps(run_id)


# -- Key derivation (RFC 5869 section 2, with SHA-256) ---------------------


def hkdf_extract(salt, ikm):
    if not salt:
        salt = bytes(hashlib.sha256().digest_size)
    return hmac.new(salt, ikm, hashlib.sha256).digest()


def hkdf_expand(prk, info, length):
    okm = b""
    block = b""
    counter = 1
    while len(okm) < length:
        block = hmac.new(prk, block + info + bytes([counter]), hashlib.sha256).digest()
        okm += block
        counter += 1
    return okm[:length]


def derive_gate_key(api_key):
    """The tag key, derived in memory from the API key; never stored."""
    return hkdf_expand(hkdf_extract(HKDF_SALT, api_key.encode("utf-8")), HKDF_INFO, GATE_KEY_LENGTH)


def key_is_usable(api_key):
    return isinstance(api_key, str) and len(api_key) >= MIN_KEY_LENGTH


# -- Records ---------------------------------------------------------------


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False).encode("utf-8")


def sign(gate_key, body):
    return hmac.new(gate_key, canonical(body), hashlib.sha256).hexdigest()


def record_name(kind, ids):
    """`<kind>-<sha256 of the canonical list of ids>.json`; never an id itself."""
    return "%s-%s%s" % (kind, hashlib.sha256(canonical(list(ids))).hexdigest(), RECORD_SUFFIX)


_NAME_FORM = re.compile(r"(%s)-[0-9a-f]{64}%s(%s|\.[0-9a-f]{%d}%s)?\Z" % (
    "|".join((KIND_PENDING, KIND_RUN, KIND_TICKET)), re.escape(RECORD_SUFFIX),
    re.escape(MARKER_SUFFIX), TEMP_HEX_CHARS, re.escape(TEMP_SUFFIX)))


def _is_whole(value):
    return type(value) is int


def _nonempty_str(value):
    return isinstance(value, str) and value != ""


def ensure_gate_folder(environ):
    data_dir = environ.get(DATA_DIR_ENV)
    if not _nonempty_str(data_dir) or not os.path.isabs(data_dir):
        raise GateStateError("the plugin's data folder is not set")
    folder = os.path.join(data_dir, GATE_SUBFOLDER)
    os.makedirs(folder, mode=FOLDER_MODE, exist_ok=True)
    # Opened without following a link, so a symbolic link at the folder's name
    # raises OSError instead of being followed, and the mode is set on the
    # folder that was opened, never on a link's target.
    fd = os.open(folder, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        os.fchmod(fd, FOLDER_MODE)
    finally:
        os.close(fd)
    return folder


def write_record(folder, kind, ids, body, gate_key):
    """Write under a temporary name in the same folder, then move into place."""
    final = os.path.join(folder, record_name(kind, ids))
    data = canonical({BODY_FIELD: body, TAG_FIELD: sign(gate_key, body)})
    temp = "%s.%s%s" % (final, os.urandom(TEMP_HEX_CHARS // 2).hex(), TEMP_SUFFIX)
    fd = os.open(temp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0),
                 FILE_MODE)
    try:
        with os.fdopen(fd, "wb") as handle:
            os.fchmod(handle.fileno(), FILE_MODE)
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp, final)
    except BaseException:
        try:
            os.unlink(temp)
        except OSError:
            pass
        raise
    return final


def _read_regular_file(path):
    """The bytes of the regular file at path. It is opened without blocking
    and without following a link, so anything else at the name (a FIFO, a
    directory, a symbolic link, a device) raises OSError at once, as an
    unreadable record. A missing name raises FileNotFoundError."""
    fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW)
    try:
        is_regular = stat.S_ISREG(os.fstat(fd).st_mode)
    except BaseException:
        os.close(fd)
        raise
    if not is_regular:
        os.close(fd)
        raise OSError(errno.EINVAL, "a gate record name holds something other than a regular file")
    with os.fdopen(fd, "rb") as handle:
        return handle.read()


def _verified_body(data, gate_key):
    """The body when the tag verifies and the scheme version is known, else None."""
    try:
        doc = json.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, ValueError, RecursionError):
        return None
    if not isinstance(doc, dict):
        return None
    body, tag = doc.get(BODY_FIELD), doc.get(TAG_FIELD)
    if not isinstance(body, dict) or not isinstance(tag, str):
        return None
    try:
        expected = sign(gate_key, body)
    except (TypeError, ValueError, RecursionError):
        return None
    if not hmac.compare_digest(expected.encode("ascii"), tag.encode("utf-8", "replace")):
        return None
    version = body.get(F_VERSION)
    if not _is_whole(version) or version != SCHEME_VERSION:
        return None
    return body


def read_record(folder, kind, ids, gate_key, identity, lifetime, now):
    """(status, body). STATUS_EXPIRED carries the body; ABSENT and INVALID carry
    None. An OSError other than a missing file is raised to the caller."""
    path = os.path.join(folder, record_name(kind, ids))
    try:
        data = _read_regular_file(path)
    except FileNotFoundError:
        return STATUS_ABSENT, None
    body = _verified_body(data, gate_key)
    if body is None or body.get(F_KIND) != kind:
        return STATUS_INVALID, None
    for field, value in identity.items():
        if not isinstance(body.get(field), str) or body.get(field) != value:
            return STATUS_INVALID, None
    issued = body.get(F_ISSUED)
    if not _is_whole(issued):
        return STATUS_INVALID, None
    if now - issued >= lifetime:
        return STATUS_EXPIRED, body
    return STATUS_OK, body


def _issue_time(now):
    return int(math.floor(now))


def _create_marker(record_path):
    """The exclusive create that consumes a record. True for the one winner."""
    try:
        fd = os.open(record_path + MARKER_SUFFIX, os.O_WRONLY | os.O_CREAT | os.O_EXCL, FILE_MODE)
    except FileExistsError:
        return False
    os.close(fd)
    return True


def _valid_run_body(body):
    return (isinstance(body, dict) and _nonempty_str(body.get(F_SESSION))
            and _is_whole(body.get(F_CEILING)) and body.get(F_CEILING) >= MIN_PASS_CEILING
            and _is_whole(body.get(F_PASSES)) and body.get(F_PASSES) >= 0
            and isinstance(body.get(F_EXECUTED), bool) and _is_whole(body.get(F_ISSUED)))


def _valid_ticket_body(body):
    if not isinstance(body, dict) or not _nonempty_str(body.get(F_SESSION)):
        return False
    tool = body.get(F_TOOL)
    if tool == TOOL_START:
        return F_RUN not in body
    return tool in GATED_TOOLS and _nonempty_str(body.get(F_RUN))


# -- Clean-up --------------------------------------------------------------


def _upper_bound(kind):
    """The highest value the lifetime setting of this kind can take."""
    key = TICKET_LIFETIME_SETTING if kind == KIND_TICKET else RUN_LIFETIME_SETTING
    return SETTINGS_BY_KEY[key].maximum


def clean_up(folder, gate_key, now):
    """Remove records older than the upper bound of their lifetime setting,
    with their markers. Only names of the gate's own forms are touched, and
    an error never changes a decision."""
    try:
        names = os.listdir(folder)
    except OSError:
        return
    for name in names:
        match = _NAME_FORM.match(name)
        if match is None:
            continue
        try:
            _clean_one(folder, name, match.group(1), match.group(2), gate_key, now)
        except (OSError, ValueError):
            continue


def _older_than(path, seconds, now):
    return now - os.lstat(path).st_mtime > seconds


def _clean_one(folder, name, kind, suffix, gate_key, now):
    path = os.path.join(folder, name)
    bound = _upper_bound(kind)
    if suffix == MARKER_SUFFIX:
        record = path[:-len(MARKER_SUFFIX)]
        if not os.path.lexists(record) and _older_than(path, bound, now):
            os.unlink(path)
        return
    if suffix:
        if _older_than(path, _upper_bound(KIND_RUN), now):
            os.unlink(path)
        return
    if not stat.S_ISREG(os.lstat(path).st_mode):
        # Not a regular file: unreadable, so it goes by its own modification time
        # (a directory cannot be unlinked, and a link goes without its target).
        if _older_than(path, bound, now):
            os.unlink(path)
        return
    body = _verified_body(_read_regular_file(path), gate_key)
    if body is not None and body.get(F_KIND) == kind and _is_whole(body.get(F_ISSUED)):
        if now - body[F_ISSUED] > bound:
            os.unlink(path)
            try:
                os.unlink(path + MARKER_SUFFIX)
            except FileNotFoundError:
                pass
    elif _older_than(path, bound, now):
        os.unlink(path)


# -- Shared loading --------------------------------------------------------


def _parse(raw):
    try:
        value = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError, RecursionError, AttributeError):
        return None
    return value if isinstance(value, dict) else None


# -- The UserPromptExpansion hook ------------------------------------------


def _is_typed_command(hook_input):
    return (isinstance(hook_input, dict)
            and hook_input.get("hook_event_name") == EXPANSION_EVENT
            and hook_input.get("command_name") == TYPED_COMMAND_NAME
            and hook_input.get("expansion_type") == TYPED_EXPANSION_TYPE
            and hook_input.get("command_source") == TYPED_COMMAND_SOURCE
            and _nonempty_str(hook_input.get(F_SESSION))
            and _nonempty_str(hook_input.get(F_PROMPT)))


def prompt_expansion(raw, environ, clock=time.time):
    """Record one pending typed authorization for the plugin's own typed
    command. True when recorded; False in every other case. It may raise on
    an unexpected fault; hooks/gate.py catches that and records nothing."""
    hook_input = _parse(raw)
    if not _is_typed_command(hook_input):
        return False
    try:
        config = load_config(environ)
    except ConfigError:
        return False
    if not key_is_usable(config.openrouter_api_key):
        return False
    gate_key = derive_gate_key(config.openrouter_api_key)
    try:
        folder = ensure_gate_folder(environ)
    except (OSError, GateStateError):
        return False
    now = clock()
    clean_up(folder, gate_key, now)
    session_id, prompt_id = hook_input[F_SESSION], hook_input[F_PROMPT]
    body = {F_VERSION: SCHEME_VERSION, F_KIND: KIND_PENDING, F_SESSION: session_id,
            F_ISSUED: _issue_time(now), F_PROMPT: prompt_id}
    try:
        write_record(folder, KIND_PENDING, [session_id, prompt_id], body, gate_key)
    except OSError:
        return False
    return True


# -- The PreToolUse hook ---------------------------------------------------


def hook_output(decision, reason):
    return {"hookSpecificOutput": {
        "hookEventName": PRE_TOOL_USE_EVENT,
        "permissionDecision": decision,
        "permissionDecisionReason": reason,
    }}


def decision_text(output):
    return json.dumps(output, ensure_ascii=True, separators=(",", ":"))


def _valid_pre_tool_use(hook_input):
    if hook_input is None or hook_input.get("hook_event_name") != PRE_TOOL_USE_EVENT:
        return False
    if not _nonempty_str(hook_input.get(F_SESSION)) or not _nonempty_str(hook_input.get(F_TOOL_USE)):
        return False
    if hook_input.get("tool_name") not in FULL_TOOL_NAMES:
        return False
    if not isinstance(hook_input.get("permission_mode"), str):
        return False
    if FULL_TOOL_NAMES[hook_input["tool_name"]] != TOOL_START:
        tool_input = hook_input.get("tool_input")
        # The run id's form is checked here, before any file is read.
        if not isinstance(tool_input, dict) or not is_run_id(tool_input.get(F_RUN)):
            return False
    return True


def _within_limits(tool, body):
    if body[F_EXECUTED]:
        return False
    if tool == TOOL_CHECK:
        return body[F_PASSES] < body[F_CEILING]
    return True


def pre_tool_use(raw, environ, clock=time.time):
    """The PreToolUse decision for one hook input, as the object to print.
    Any fault becomes a deny with a sentence; it never becomes an allow."""
    try:
        return _pre_tool_use(raw, environ, clock)
    except Exception:
        return hook_output(DECISION_DENY, INTERNAL_FAULT)


def _consume_pending(folder, gate_key, session_id, prompt_id, lifetime, now):
    if not _nonempty_str(prompt_id):
        return False
    ids = [session_id, prompt_id]
    status, _ = read_record(folder, KIND_PENDING, ids, gate_key,
                            {F_SESSION: session_id, F_PROMPT: prompt_id}, lifetime, now)
    if status != STATUS_OK:
        return False
    return _create_marker(os.path.join(folder, record_name(KIND_PENDING, ids)))


def _pre_tool_use(raw, environ, clock):
    hook_input = _parse(raw)
    if not _valid_pre_tool_use(hook_input):
        return hook_output(DECISION_DENY, REASON_MALFORMED)
    tool = FULL_TOOL_NAMES[hook_input["tool_name"]]
    try:
        config = load_config(environ)
    except ConfigError as exc:
        return hook_output(DECISION_DENY, "%s %s" % (REASON_SETTINGS, exc))
    if not key_is_usable(config.openrouter_api_key):
        return hook_output(DECISION_DENY, REASON_MISSING_KEY)
    gate_key = derive_gate_key(config.openrouter_api_key)
    folder = ensure_gate_folder(environ)
    now = clock()
    clean_up(folder, gate_key, now)
    session_id = hook_input[F_SESSION]
    plan_rules = hook_input["permission_mode"] not in KNOWN_PERMISSION_MODES

    run_id = None
    if tool == TOOL_START:
        typed = _consume_pending(folder, gate_key, session_id, hook_input.get(F_PROMPT),
                                 config.run_lifetime_seconds, now)
        if typed and not plan_rules:
            decision, reason = DECISION_ALLOW, REASON_TYPED_ALLOW
        elif typed:
            decision, reason = DECISION_ASK, REASON_TYPED_PLAN
        else:
            decision, reason = DECISION_ASK, REASON_MODEL_STARTED
    else:
        run_id = hook_input["tool_input"][F_RUN]
        status, body = read_record(folder, KIND_RUN, [run_id], gate_key, {F_RUN: run_id},
                                   config.run_lifetime_seconds, now)
        if status not in (STATUS_OK, STATUS_EXPIRED) or not _valid_run_body(body):
            return hook_output(DECISION_DENY, REASON_UNKNOWN_RUN)
        if body[F_SESSION] != session_id:
            return hook_output(DECISION_DENY, REASON_OTHER_SESSION)
        if status == STATUS_EXPIRED:
            return hook_output(DECISION_DENY, REASON_RUN_EXPIRED)
        if not _within_limits(tool, body):
            return hook_output(DECISION_DENY, REASON_RUN_LIMITS)
        if plan_rules:
            decision, reason = DECISION_ASK, continuation_reason(run_id)
        else:
            decision, reason = DECISION_ALLOW, REASON_RUN_ALLOW

    tool_use_id = hook_input[F_TOOL_USE]
    ticket = {F_VERSION: SCHEME_VERSION, F_KIND: KIND_TICKET, F_SESSION: session_id,
              F_ISSUED: _issue_time(now), F_TOOL_USE: tool_use_id, F_TOOL: tool}
    if run_id is not None:
        ticket[F_RUN] = run_id
    # The ticket is the last step before the decision is printed.
    write_record(folder, KIND_TICKET, [tool_use_id], ticket, gate_key)
    return hook_output(decision, reason)


# -- The tool server's side ------------------------------------------------


class ServerGate:
    """The server's ticket check and its three gate functions. One instance
    per server process; settings and key are loaded on every call."""

    def __init__(self, environ, clock=time.time):
        self._environ = environ
        self._clock = clock
        self._lock = threading.Lock()
        self._runs = {}

    def remembered(self, run_id):
        """A copy of what memory holds for the run, or None."""
        with self._lock:
            state = self._runs.get(run_id)
            return dict(state) if state is not None else None

    def _prepare(self):
        """(config, gate key, folder), or a refusal sentence."""
        try:
            config = load_config(self._environ)
        except ConfigError as exc:
            return "%s %s" % (REFUSE_SETTINGS, exc)
        if not key_is_usable(config.openrouter_api_key):
            return REFUSE_MISSING_KEY
        try:
            folder = ensure_gate_folder(self._environ)
        except (OSError, GateStateError):
            return REFUSE_STATE_UNREADABLE
        return config, derive_gate_key(config.openrouter_api_key), folder

    # ----- the ticket check -----

    def consume_ticket(self, tool_name, tool_use_id, run_id):
        """TicketAccepted, or a refusal sentence. Every check comes first; the
        marker that uses the ticket is made last. Moves no count."""
        if tool_name not in GATED_TOOLS:
            return REFUSE_MALFORMED_CALL
        # The run id's form is checked before any file is read.
        if tool_name != TOOL_START and not is_run_id(run_id):
            return REFUSE_MALFORMED_CALL
        prepared = self._prepare()
        if isinstance(prepared, str):
            return prepared
        config, gate_key, folder = prepared
        if not _nonempty_str(tool_use_id):
            return REFUSE_NO_TOOL_USE_ID
        now = self._clock()
        clean_up(folder, gate_key, now)
        try:
            status, ticket = read_record(folder, KIND_TICKET, [tool_use_id], gate_key,
                                         {F_TOOL_USE: tool_use_id},
                                         config.ticket_lifetime_seconds, now)
        except OSError:
            return REFUSE_STATE_UNREADABLE
        if status == STATUS_ABSENT:
            return REFUSE_NO_TICKET
        if status == STATUS_INVALID or not _valid_ticket_body(ticket):
            return REFUSE_TICKET_INVALID
        ticket_path = os.path.join(folder, record_name(KIND_TICKET, [tool_use_id]))
        if os.path.lexists(ticket_path + MARKER_SUFFIX):
            return REFUSE_TICKET_USED
        if status == STATUS_EXPIRED:
            return REFUSE_TICKET_EXPIRED
        if ticket[F_TOOL] != tool_name:
            return REFUSE_TICKET_OTHER_TOOL
        if ticket.get(F_RUN) != run_id:
            return REFUSE_TICKET_OTHER_RUN
        if tool_name != TOOL_START:
            try:
                run_status, run = read_record(folder, KIND_RUN, [run_id], gate_key, {F_RUN: run_id},
                                              config.run_lifetime_seconds, now)
            except OSError:
                return REFUSE_STATE_UNREADABLE
            if run_status != STATUS_OK or not _valid_run_body(run):
                return REFUSE_RUN_UNKNOWN
            remembered = self.remembered(run_id)
            if run[F_SESSION] != ticket[F_SESSION] or (
                    remembered is not None and remembered[F_SESSION] != ticket[F_SESSION]):
                return REFUSE_RUN_OTHER_SESSION
        try:
            won = _create_marker(ticket_path)
        except OSError:
            return REFUSE_STATE_WRITE
        if not won:
            return REFUSE_TICKET_USED
        return TicketAccepted(tool_name, ticket[F_SESSION], run_id)

    # ----- the three gate functions -----

    def create_run_record(self, run_id, session_id, pass_ceiling):
        """Record a new run with 0 passes used. GATE_PASS or a refusal."""
        if (not _nonempty_str(run_id) or not _nonempty_str(session_id)
                or not _is_whole(pass_ceiling) or pass_ceiling < MIN_PASS_CEILING):
            return REFUSE_BAD_ARGUMENT
        prepared = self._prepare()
        if isinstance(prepared, str):
            return prepared
        config, gate_key, folder = prepared
        with self._lock:
            if run_id in self._runs:
                return REFUSE_RUN_EXISTS
            now = self._clock()
            try:
                status, _ = read_record(folder, KIND_RUN, [run_id], gate_key, {F_RUN: run_id},
                                        config.run_lifetime_seconds, now)
            except OSError:
                return REFUSE_STATE_UNREADABLE
            if status == STATUS_OK:
                return REFUSE_RUN_EXISTS
            state = {F_VERSION: SCHEME_VERSION, F_KIND: KIND_RUN, F_SESSION: session_id,
                     F_ISSUED: _issue_time(now), F_RUN: run_id, F_CEILING: pass_ceiling,
                     F_PASSES: 0, F_EXECUTED: False}
            self._runs[run_id] = state
            return self._store(folder, gate_key, state)

    def record_pass(self, run_id):
        """Count one checker pass before it is paid for. GATE_PASS or a refusal."""
        return self._advance(run_id, _next_pass)

    def record_execution(self, run_id):
        """Mark the run's one council execution before it is paid for."""
        return self._advance(run_id, _next_execution)

    def _advance(self, run_id, step):
        if not _nonempty_str(run_id):
            return REFUSE_BAD_ARGUMENT
        prepared = self._prepare()
        if isinstance(prepared, str):
            return prepared
        config, gate_key, folder = prepared
        with self._lock:
            state = self._stricter(folder, gate_key, run_id, config.run_lifetime_seconds,
                                   self._clock())
            if isinstance(state, str):
                return state
            outcome = step(state)
            if isinstance(outcome, str):
                return outcome
            # Memory first, so a failed file write loses the step rather than grants it.
            self._runs[run_id] = outcome
            return self._store(folder, gate_key, outcome)

    def _stricter(self, folder, gate_key, run_id, lifetime, now):
        """The run's state from the stricter of memory and file, taken into
        memory; or a refusal. Call with the lock held."""
        remembered = self._runs.get(run_id)
        try:
            status, body = read_record(folder, KIND_RUN, [run_id], gate_key, {F_RUN: run_id},
                                       lifetime, now)
        except OSError:
            return REFUSE_STATE_UNREADABLE
        on_file = body if status == STATUS_OK and _valid_run_body(body) else None
        if remembered is None and on_file is None:
            return REFUSE_RUN_UNKNOWN
        if remembered is None:
            state = dict(on_file)
        elif on_file is None:
            state = dict(remembered)
        else:
            state = dict(remembered)
            state[F_PASSES] = max(remembered[F_PASSES], on_file[F_PASSES])
            state[F_EXECUTED] = bool(remembered[F_EXECUTED] or on_file[F_EXECUTED])
            state[F_CEILING] = min(remembered[F_CEILING], on_file[F_CEILING])
            state[F_ISSUED] = min(remembered[F_ISSUED], on_file[F_ISSUED])
        self._runs[run_id] = state
        if now - state[F_ISSUED] >= lifetime:
            return REFUSE_RUN_UNKNOWN
        return state

    @staticmethod
    def _store(folder, gate_key, state):
        try:
            write_record(folder, KIND_RUN, [state[F_RUN]], state, gate_key)
        except OSError:
            return REFUSE_STATE_WRITE
        return GATE_PASS


def _next_pass(state):
    if state[F_EXECUTED]:
        return REFUSE_PASS_AFTER_EXECUTION
    if state[F_PASSES] >= state[F_CEILING]:
        return REFUSE_PASS_CEILING
    return dict(state, **{F_PASSES: state[F_PASSES] + 1})


def _next_execution(state):
    if state[F_EXECUTED]:
        return REFUSE_SECOND_EXECUTION
    return dict(state, **{F_EXECUTED: True})
