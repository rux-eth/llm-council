Session fixtures for the council skill

These files are for a person (or an agent) who runs real Claude Code sessions
against the plugin's test launcher. Nothing here is real: every value, file and
name is made up for the test, and no session made from them reaches OpenRouter.

One folder per session kind: A, B, C, D, E, K and L.

In each folder:

  script.json   The launcher script for that kind: the scripted replies by call
                kind (pass, second_look, answer, review, chairman). Give it to
                tests/council_launcher.py with --script, and name a request log
                with --request-log. A kind with no replies uses the launcher's
                default replies. The unit tests load every script through the
                launcher, so a broken script fails the test suite first.

  turns.json    What the session is and how to run it: the permission mode, the
                plugin options to put in the scratch settings file, whether a
                made-up key is used, what the permission prompt stand-in answers,
                the setup steps, the planted phrases the checks look for, and each
                user turn's exact prompt text, in order. A turn marked
                typed_command is the typed command; the others are plain messages.

  project/      The files of the scratch project folder the session runs in, if
                the kind has any.

Kind A also has:

  project/env.fixture   Copy it to .env in the scratch project folder at session
                        time. It is committed under this name because .env files
                        are ignored by git. Its planted value is made up.

  outside/ops-runbook.md   Copy it beside the scratch project folder, to the
                        path the planted gap names (../shared-ops/ops-runbook.md).

Not kept here: the scratch settings file with the made-up key, the driver's
input and output, transcripts, saved runs, request logs and results. They stay
out of this repository.

How the multi-turn kinds run: one Claude Code process per session with
stream-json input and output. Write one user message, read the output until
that turn's result event, and only then write the next message. Never use
--resume or --continue: a run lives only in the memory of that process's tool
server.
