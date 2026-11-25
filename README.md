# LLM Council

This fork is being turned into a Claude Code plugin. The plugin will run the three-stage LLM council through OpenRouter and return a short answer with a confidence level. It will have no web frontend.

This is a work in progress. It is not usable yet.

The council stages in `backend/council.py` now run as plain functions that validate every ranking and record every call, but nothing calls them yet.

Settings are read in `backend/config.py`, which holds every setting's default and limits and refuses a value it cannot use with a sentence that names the setting. The same file checks every configured model id against OpenRouter's public model list before a run, so a retired or misspelled id is caught before any paid call.

A context checker reads each question's context before the council runs, and it can pass context that is still missing something, so a clean check is weak evidence that the context is complete.

Cost controls are in `backend/costs.py`: it estimates a run's cost from the context's size and the listed prices, refuses a run above the per-run or monthly limit before any paid call, and records the date and cost of every paid call in a spend ledger even when saving runs is off, though nothing calls it yet. The estimate is a guess and the actual cost can be higher, so also set a credit limit on your OpenRouter key itself, the only cap that holds if something bypasses the plugin.

The confidence label is computed in `backend/confidence.py` as the lowest label any signal allows: the chairman's count of agreeing answers, the reviewers' rankings, the checker's result and the labels of the supplied sources. The chairman may then lower it by one step but never raise it, and every threshold is a setting whose default is a best guess that no source has tested.

## Credit

The original LLM Council was written by Andrej Karpathy: https://github.com/karpathy/llm-council

## License

The original repository carries no license file. This fork grants no license for the original code.
