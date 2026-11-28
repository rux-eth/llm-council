# LLM Council

This fork is being turned into a Claude Code plugin. The plugin will run the three-stage LLM council through OpenRouter and return a short answer with a confidence level. It will have no web frontend.

This is a work in progress. It is not usable yet.

The council stages in `backend/council.py` now run as plain functions that validate every ranking and record every call.

Settings are read in `backend/config.py`, which holds every setting's default and limits and refuses a value it cannot use with a sentence that names the setting. The same file checks every configured model id against OpenRouter's public model list before a run, so a retired or misspelled id is caught before any paid call.

A context checker reads each question's context before the council runs, and it can pass context that is still missing something, so a clean check is weak evidence that the context is complete.

Cost controls are in `backend/costs.py`: it estimates a run's cost from the context's size and the listed prices, refuses a run above the per-run or monthly limit before any paid call, and records the date, cost, call kind and model id of every paid call in a spend ledger even when saving runs is off. The estimate is a guess and the actual cost can be higher, so also set a credit limit on your OpenRouter key itself, the only cap that holds if something bypasses the plugin.

Saved runs are written and read back in `backend/storage.py`. When saving is on, each run is one JSON file, readable only by you, in the runs folder, which is `~/.llm-council/runs` unless the `runs_dir` setting names another. A saved run holds the question, whatever context was attached, including excerpts of files and their absolute paths, and the record of your stance, and each paid call's record in it holds the byte count of the prompt it sent and the times the call started and finished. Runs accumulate, since nothing deletes them, so remove old files from that folder by hand when you no longer need them. With `save_runs` off no run file is written, but the spend ledger still records every paid call. The details tool reads a saved run back in seven sections, quotes all text taken from the file, and cuts a reply longer than the `details_max_chars` setting, default 40000.

A run is put together in `backend/orchestrator.py`, which checks the context, the model ids, the cost limits and the runs folder before any paid call, then runs the checker passes and the council, records every paid call in the spend ledger and saves the run. A council run stops starting new model calls once it has gone on longer than the `run_deadline_seconds` setting, default 600 seconds; a call already under way finishes or times out on its own.

The tool server, `backend/mcp_server.py`, offers four tools. `council_start` checks the context package, the model ids, the cost limits and the runs folder, then makes the first paid check of the context and returns the run id, the gaps it found and the cost estimate. `council_check` sends an improved package for one more paid check, if one is left. `council_run` runs the council and returns the answer with its confidence label. `council_details` reads one section of a saved run and costs nothing. The first three are paid and pass the permission gate; the server hands them to `backend/orchestrator.py`, words its result with every line the plugin wrote first and all model text quoted after them, and cuts a result longer than `details_max_chars`.

The tools have known limits. Only one run is in flight per session: a second paid call while one is running is refused at once, and its approval is used up by then. A run lives in the tool server's memory, so a server restart ends it, and a run can be run only once; start a new run after either. Closing the session while `council_run` is working leaves the saved run at the phase `council_running`. A long `council_run` can return its result in a later turn of an interactive session. If Claude Code's idle window for tool calls is set shorter than the longest model call, it can give up on the call while the run goes on and spends. The cost limit checks at `council_check` and `council_run` count the checker passes already made twice, once in the month's spend and once in the run's estimate, so they refuse on the cautious side. A start refused after the gate decided has used its approval, so a retry in the same turn asks again.

The confidence label is computed in `backend/confidence.py` as the lowest label any signal allows: the chairman's count of agreeing answers, the reviewers' rankings, the checker's result, the checker's second look and the labels of the supplied sources. The chairman may then lower it by one step but never raise it.

The four labels mean this. High means every configured council model answered, the share of answers with the same bottom line is at or above the high threshold, no substantive objection stands, the checker is satisfied, the second look found no split in assumptions, the reviewers' rankings agree on a best answer, the chairman says the key claims rest on supplied material, of which at least one source was quoted by the user or came from an outside source, and the chairman did not ask to lower the label. Medium means one of two things: every condition for High held and the chairman lowered the label by one step; or the chairman did not ask to lower the label, the share of answers with the same bottom line reaches the medium threshold and no objection stands, but another condition for High is missing. Low means an answer is given and one of two things holds: the label was Medium and the chairman lowered it by one step; or the chairman did not lower the label and too few answers share the same bottom line, a substantive objection still stands, or the chairman's counts could not be used. Inconclusive means no confidence can be given: a gap in the context was still unresolved when the council ran, so the answer is given only conditionally, or the run did not finish with an answer, or the label was Low and the chairman lowered it by one step. The chairman can lower the label once, and only after every other signal has set it. A request to lower an Inconclusive label changes nothing, and a request is ignored when the chairman's counts could not be used.

Four settings hold the thresholds, and each default is a best guess that no source has tested:

- `confidence_high_agreement`, default 1.0: the share of answers that must share the same bottom line for High. At 1.0 every answer must.
- `confidence_medium_agreement`, default 0.75: the same share for Medium. Three of four reaches it; two of three does not.
- `confidence_ranking_consensus`, default 0.6666: the share of an answer's reviewers that must rank it first for the rankings to agree. It is written just under two thirds so that two of three reviewers pass.
- `confidence_ranking_min_voters`, default 2: the fewest reviewers, other than the answer's author, that must have ranked an answer before the rankings can agree on it.

Each share must be above 0.5 and at most 1, the minimum number of reviewers must be at least 2, and the high share must not be below the medium share. A value outside these limits is refused by name, and the label never reaches High with such a value.

The label has known limits. Agreement between the reviewers' rankings has never been measured as a predictor of a correct answer. The code cannot tell which source an answer actually rests on: it relies on the chairman's statement and on the labels given to the supplied sources. The code also cannot tell whether the reviewers' first choice is the answer the chairman built on.

The permission gate is in `hooks/gate.py` and `backend/gate.py`. A council run you start by typing `/llm-council:council` goes ahead without a prompt. A run Claude starts on its own shows you a Yes/No prompt first, every run, and one Yes covers that one run. In plan mode, or in a permission mode the gate does not know, a typed run shows the prompt too, and so does every further step of a run. The tool server refuses any paid call that does not carry a one-time approval written by the gate's hook for that very call, so with the plugin's hooks switched off every paid call is refused. An OpenRouter API key shorter than 41 characters is treated as unset by the gate, and every paid tool is then refused.

Two settings set how long an approval lasts:

- `ticket_lifetime_seconds`, default 600, allowed 30 to 3600: how long the approval of one tool call stays usable.
- `run_lifetime_seconds`, default 3600, allowed 60 to 86400: how long one approved run, and the approval of a command you typed, stay usable.

Known limit: code you install can answer the council's Yes/No prompt for you. A PermissionRequest hook that approves requests, or a mod that approves tool calls (possible on an account without managed settings and outside a Team or Enterprise organization), lets a council run that Claude started go ahead with no prompt, and the run spends money. Such a mod can also let a paid call through after the gate refused it; the tool server then refuses that call, because the gate issued no ticket for it.

Calls made from Code Mode have not been tested; if Claude Code reports them differently, the council tools refuse them rather than run without your approval.

## Using it

Type `/llm-council:council <question>` to put a question to the council; a run you type goes ahead with no prompt. If you ask Claude in plain words instead, Claude starts the run itself, and Claude Code then asks you Yes or No first, every time. In plan mode each step of a run asks. A file older than the `staleness_days` setting that reaches the start is refused with the limit named; Claude then starts again, which asks you Yes or No even in a run you typed, and asks you whether the file is still valid. `council_details`, which reads a saved run for free, may show Claude Code's ordinary permission prompt, and "don't ask again" works for it; it does not silence the Yes or No prompt for a paid run.

## Credit

The original LLM Council was written by Andrej Karpathy: https://github.com/karpathy/llm-council

## License

The original repository carries no license file. This fork grants no license for the original code.
