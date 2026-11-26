# LLM Council

This fork is being turned into a Claude Code plugin. The plugin will run the three-stage LLM council through OpenRouter and return a short answer with a confidence level. It will have no web frontend.

This is a work in progress. It is not usable yet.

The council stages in `backend/council.py` now run as plain functions that validate every ranking and record every call, but nothing calls them yet.

Settings are read in `backend/config.py`, which holds every setting's default and limits and refuses a value it cannot use with a sentence that names the setting. The same file checks every configured model id against OpenRouter's public model list before a run, so a retired or misspelled id is caught before any paid call.

A context checker reads each question's context before the council runs, and it can pass context that is still missing something, so a clean check is weak evidence that the context is complete.

Cost controls are in `backend/costs.py`: it estimates a run's cost from the context's size and the listed prices, refuses a run above the per-run or monthly limit before any paid call, and records the date and cost of every paid call in a spend ledger even when saving runs is off, though nothing calls it yet. The estimate is a guess and the actual cost can be higher, so also set a credit limit on your OpenRouter key itself, the only cap that holds if something bypasses the plugin.

Saved runs are written and read back in `backend/storage.py`, though nothing calls it yet. When saving is on, each run is one JSON file, readable only by you, in the runs folder, which is `~/.llm-council/runs` unless the `runs_dir` setting names another. A saved run holds the question, whatever context was attached, including excerpts of files and their absolute paths, and the record of your stance. Runs accumulate, since nothing deletes them, so remove old files from that folder by hand when you no longer need them. With `save_runs` off no run file is written, but the spend ledger still records every paid call. The details tool reads a saved run back in seven sections, quotes all text taken from the file, and cuts a reply longer than the `details_max_chars` setting, default 40000.

A run is put together in `backend/orchestrator.py`, which checks the context, the model ids, the cost limits and the runs folder before any paid call, then runs the checker passes and the council, records every paid call in the spend ledger and saves the run, though nothing calls it yet. A council run stops starting new model calls once it has gone on longer than the `run_deadline_seconds` setting, default 600 seconds; a call already under way finishes or times out on its own.

The confidence label is computed in `backend/confidence.py` as the lowest label any signal allows: the chairman's count of agreeing answers, the reviewers' rankings, the checker's result, the checker's second look and the labels of the supplied sources. The chairman may then lower it by one step but never raise it.

The four labels mean this. High means every configured council model answered, the share of answers with the same bottom line is at or above the high threshold, no substantive objection stands, the checker is satisfied, the second look found no split in assumptions, the reviewers' rankings agree on a best answer, the chairman says the key claims rest on supplied material, of which at least one source was quoted by the user or came from an outside source, and the chairman did not ask to lower the label. Medium means one of two things: every condition for High held and the chairman lowered the label by one step; or the chairman did not ask to lower the label, the share of answers with the same bottom line reaches the medium threshold and no objection stands, but another condition for High is missing. Low means an answer is given and one of two things holds: the label was Medium and the chairman lowered it by one step; or the chairman did not lower the label and too few answers share the same bottom line, a substantive objection still stands, or the chairman's counts could not be used. Inconclusive means no confidence can be given: a gap in the context was still unresolved when the council ran, so the answer is given only conditionally, or the run did not finish with an answer, or the label was Low and the chairman lowered it by one step. The chairman can lower the label once, and only after every other signal has set it. A request to lower an Inconclusive label changes nothing, and a request is ignored when the chairman's counts could not be used.

Four settings hold the thresholds, and each default is a best guess that no source has tested:

- `confidence_high_agreement`, default 1.0: the share of answers that must share the same bottom line for High. At 1.0 every answer must.
- `confidence_medium_agreement`, default 0.75: the same share for Medium. Three of four reaches it; two of three does not.
- `confidence_ranking_consensus`, default 0.6666: the share of an answer's reviewers that must rank it first for the rankings to agree. It is written just under two thirds so that two of three reviewers pass.
- `confidence_ranking_min_voters`, default 2: the fewest reviewers, other than the answer's author, that must have ranked an answer before the rankings can agree on it.

Each share must be above 0.5 and at most 1, the minimum number of reviewers must be at least 2, and the high share must not be below the medium share. A value outside these limits is refused by name, and the label never reaches High with such a value.

The label has known limits. Agreement between the reviewers' rankings has never been measured as a predictor of a correct answer. The code cannot tell which source an answer actually rests on: it relies on the chairman's statement and on the labels given to the supplied sources. The code also cannot tell whether the reviewers' first choice is the answer the chairman built on.

## Credit

The original LLM Council was written by Andrej Karpathy: https://github.com/karpathy/llm-council

## License

The original repository carries no license file. This fork grants no license for the original code.
