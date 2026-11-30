# LLM Council

**One question, several frontier models, one answer that does not just agree with you.**

LLM Council is a Claude Code plugin. Type `/llm-council:council <question>`: Claude packs the question with the context it needs, a checker model makes sure nothing important is missing, four models answer on their own and review each other's answers blind, and a chairman writes the final answer. You get a short answer, a confidence label computed in code, and what the run cost.

It is a fork of Andrej Karpathy's [llm-council](https://github.com/karpathy/llm-council), rebuilt as a Claude Code plugin. The models run through [OpenRouter](https://openrouter.ai). Python standard library only: there is nothing else to install.

## Quick start

1. Install, in a terminal:

   ```
   claude plugin marketplace add rux-eth/llm-council
   claude plugin install llm-council@rux-eth
   ```

2. Store your OpenRouter key: in a Claude Code session, run `/plugin configure llm-council` and type the key into the form. A credit limit on the key, set at OpenRouter, caps what the plugin can ever spend.

3. Ask, in a project folder:

   ```
   /llm-council:council should our internal tool use SQLite or PostgreSQL?
   ```

   Claude may first ask you what it could not find in your files. "I don't know" is a fine answer.

Test runs on the lineups before version 0.2.0 cost about $0.25 to $0.80 each; the current default lineup is estimated at $1.17 for a short question and has not been measured yet. The plugin estimates every run before it spends and refuses one whose estimate is over your per-run limit; see "What a run costs".

## What you get

An example, from a test run on a made-up project: a small team choosing a database before moving a tool to a hosted server.

> **Answer:** Use PostgreSQL, specifically your hosting provider's managed PostgreSQL service. All three models that answered agree.
>
> - **Why it decides:** the hosted app server's disk is replaced on every deploy, so a SQLite file there would be wiped unless someone set up a persistent volume, and nobody on the team does operations work.
> - **When this would be wrong:** if the move is cancelled and the tool stays on the office machine, SQLite is the better choice.
>
> **Confidence:** medium. Not every configured council model answered.
>
> **Cost:** at least $0.35, plus $0.11 for the three checker passes.
>
> The council landed where your team already was: PostgreSQL, for the hosted deployment.

The last line compares the answer with the position you stated, which no model ever sees. Each model's answer, the reviews and the rankings are there on request, at no cost.

## How it works

1. **Context.** Claude builds a neutral context package: one open question, the facts, and the sources, each labelled as your own material, an outside source, model-written or unknown. Text from a file is quoted word for word; a slanted phrase is cut out, not reworded. Your own position is kept apart and never sent to a model.
2. **Context check.** A checker model lists every gap in the context, the most pressing first. Claude fills what it can from the conversation, your project's files and its memory, and looks a fact anyone could look up on the web, then asks you only the rest, and asks whether an old file is still valid when the answer depends on it. The council runs once no gap is left, or after `checker_max_passes` rounds.
3. **Council.** Each model answers on its own, under the default preset with a few web searches of its own, then reviews and ranks the others' answers without knowing who wrote them. A chairman model writes the final answer and states the strongest dissent.
4. **Confidence.** The label, High, Medium, Low or Inconclusive, is computed in code from how many answers agree, the rankings, any standing objection, open gaps and what the answer rests on. The chairman may lower it by one step, never raise it.
5. **Guard rails.** A run you type goes ahead. A run Claude starts on its own shows you a Yes or No prompt first, every time, enforced by a hook and a one-time ticket the tool server checks. Spending limits are checked before any paid call, and the key reaches only the plugin's own processes.

One setting, `preset`, picks the lineup: `budget`, `balanced`, the default, `max` or `karpathy`. See "Presets". The sections below are the full reference.

## Requirements

- Claude Code. The plugin is tested with Claude Code 2.1.332.
- `python3` on the path, Python 3.9 or later. The plugin uses the Python standard library only, so there is nothing else to install.
- The plugin is tested on macOS only, with Python 3.9.6 and 3.15.2.
- The plugin starts Python by the name `python3`. On Windows, and on some Linux systems, Python is installed under another name such as `python` or `py`; there, `python3` must also start Python 3.9 or later. This has not been tested.
- On macOS, `/usr/bin/python3` comes with Apple's command line developer tools. What `python3` does on a Mac without those tools has not been tested, so install them, or another Python 3.9 or later, first.

## Install

In a terminal:

```
claude plugin marketplace add rux-eth/llm-council
claude plugin install llm-council@rux-eth
```

Or in a Claude Code session:

```
/plugin marketplace add rux-eth/llm-council
/plugin install llm-council@rux-eth
```

The second command in a session opens Claude Code's plugin panel, where you confirm the install. Then store your OpenRouter key as the next section says.

Updates are not automatic. To update, run:

```
claude plugin marketplace update rux-eth
claude plugin update llm-council@rux-eth
```

## The OpenRouter key

The plugin needs an OpenRouter API key. Installing from the terminal does not ask for it. In a Claude Code session, run `/plugin configure llm-council` and type the key into the form Claude Code opens. Type the key only into that form: never paste it into the chat, put it on a command line or write it into a file.

The key is a sensitive setting, so Claude Code keeps it in the operating system's credential store, not in a settings file. This was observed on macOS, where the key is kept in the Keychain; other systems have not been checked. Claude Code passes the key only to the plugin's own processes, the tool server and the permission gate's hook. The plugin never writes the key to a file, a log, a saved run or a tool result. OpenRouter's error messages can carry a link with the key's identifier; that identifier is replaced with `[redacted]` in everything the plugin stores or returns.

An OpenRouter API key shorter than 41 characters is treated as unset, and every paid tool is then refused. A key stored for the plugin reaches every Claude Code session that loads the plugin, in every project.

Claude Code's configure command can take an empty value through standard input, which puts no key on the command line:

```
echo '{"openrouter_api_key": ""}' | claude plugin configure llm-council@rux-eth --values-stdin
```

This command has not been checked to clear a required option such as the key. To confirm, run `claude plugin configure llm-council@rux-eth` with no input: it lists each option and whether it is set.

Uninstalling the plugin with `claude plugin uninstall llm-council@rux-eth` leaves your saved runs and the spend ledger in place. Whether an uninstall also removes the stored key has not been checked, so remove the key first.

## Using it

Type `/llm-council:council <question>` to put a question to the council; a run you type goes ahead with no prompt. If you ask Claude in plain words instead, Claude starts the run itself, and Claude Code then asks you Yes or No first, every time. In plan mode each step of a run asks. A file older than the `staleness_days` setting that reaches the start is refused with the limit named; Claude then starts again, which asks you Yes or No even in a run you typed, and asks you whether the file is still valid. Before the council runs, a checker model reads the context package, up to `checker_max_passes` times. For each fact it reports missing, Claude first looks in the conversation, the project's files and its memory files, tells you what it found and where, and asks you only what it could not settle, in one message per round, the most pressing gap first. Every gap is asked, small ones included; the checker calls the context sufficient only when it finds none. "I don't know" is a fine answer: that gap is not asked again, and the answer is given on the condition it leaves open. `council_details`, which reads a saved run for free, may show Claude Code's ordinary permission prompt, and "don't ask again" works for it; it does not silence the Yes or No prompt for a paid run.

The short form `/council` has been seen to count as a typed run too. Type the question on the same line as the command. When the command was typed with no question and the question came in the next message, a small model has been seen to answer the question itself instead of starting a run; after the plugin's instructions were reworded it still did so in one of three sessions. The larger models tried did not.

A run goes like this. Claude builds the context package from the conversation and the files it has read: the question, the facts, the sources with a label each, any candidate answers, and a record of your stance. The plugin's tool server offers four tools for this. `council_start` checks the package, the model ids, the cost limits and the runs folder, then makes the first paid check of the context and returns the run id, the gaps it found and the cost estimate. `council_check` sends an improved package for one more paid check, if one is left. `council_run` runs the council and returns the answer with its confidence label and its cost. `council_details` reads one section of a saved run, such as the individual answers, and costs nothing. The first three are paid and pass the permission gate.

## Limits of a run

- Only one run is in flight per tool server. A second paid call while one is running is refused at once, and its approval is used up by then.
- A run lives in the tool server's memory, so a server restart ends it, and a run can be run only once; start a new run after either.
- Closing the session while `council_run` is working leaves the saved run unfinished, at the phase `council_running`.
- In an interactive session, a council call that ran past about two minutes was seen to end Claude's turn with a sentence that the council is still working. The answer then arrived by itself in a later turn, and Claude sent no council call in the meantime. In a non-interactive `claude -p` session a long call was seen to complete in the same turn.
- If Claude Code's idle window for tool calls is set shorter than the longest model call, it can give up on the call while the run goes on and spends.
- A council run stops starting new model calls once it has gone on longer than the `run_deadline_seconds` setting, default 1200 seconds; a call already under way finishes or times out on its own.
- Each run answers one question in one go. A follow-up question is a new paid run.
- A council answer cut off at the output cap (`max_output_tokens`) is dropped with its reason, like a model that gave no answer, and the call is still billed. A model that thinks at length needs room: the default cap is 16,000 tokens and each call may take up to `request_timeout_seconds`, default 300 seconds.
- If OpenRouter refuses a call because the account's credit cannot cover it, the key's credit limit is used up or a budget set on OpenRouter is used up, the run stops at once: no further call is sent, calls already in flight finish, and the run cannot be checked or run again. Start a new run once the credit or the limit allows.
- With web search on, text from a web page can steer a member's answer; the other members' reviews are the check on it. OpenRouter marks its web search tool as beta. If OpenRouter refuses a member's call because of the tool, that one call is sent once more without search, and the saved run says that search was dropped and why. Only the first answers search: the checker, the reviews and the chairman do not.
- Pressing Esc while the council is running stops Claude from waiting for the result, but it does not necessarily stop the run. The plugin stops a run only before its next paid call: a call already in flight finishes, and if it is the last one, the whole run finishes, is charged and, with saving on, is saved. The answer then does not come back to the session by itself. Claude has been seen, on a small model, to say afterwards that the run did not happen and to give a wrong cost. To see what really happened, ask for the run's details, which `council_details` reads from the saved run for free, or look at the spend ledger. This has been seen once, in an interactive session on 2026-11-28 with a test stand-in for OpenRouter.

## What a run costs

At the default settings a run makes 11 to 14 paid calls on OpenRouter: four answers, four reviews, the chairman's answer, one to four checker passes and the checker's second look at the answers. With `checker_max_passes` at its highest value, 6, a run makes up to 16.

At the shipped defaults, a run on a context package of 2,000 bytes is estimated at $1.17, and at $3.06 if every call used its full output cap. The estimate counts every checker pass the `checker_max_passes` setting allows, though most runs use fewer. These figures are for the default preset, `balanced`, and use the prices OpenRouter listed for its six models on 2026-11-30; the other presets' figures are under Presets. The plugin computes the same estimate before each run from each model's listed prices in OpenRouter's public model list, and shows it to you. The estimate is a guess and the actual cost can be higher: it assumes a length for each answer and for its reasoning, and long answers and long lists of gaps add to what a call is billed.

Web search adds to the cost of the first answers. With search on, each council member may make up to `web_search_max_uses`, default 3, searches in its answer, and the search engine charges `web_search_price_usd`, default $0.007, for each one, so the search fee is at most $0.084 a run with four members. The text the searches bring back is billed as prompt tokens on top, and the prompt is billed again at each search step. The estimate counts every web search the settings allow, each at its full size, so an answer that searches less costs less than its estimate. It counts one byte for each character of result text, so results in a script that takes more bytes a character can cost more than estimated. A run's result says how many searches the council made, and how many members' calls ran without search because OpenRouter refused the tool. Changing `web_search_engine` means setting `web_search_price_usd` to that engine's price too: the estimate knows only the price setting.

Two limits are checked before any paid call. The `per_run_limit_usd` setting, default $2.00, refuses a run whose estimate is above it. That default is the default preset's limit; when the setting is empty, each preset sets its own. The `monthly_limit_usd` setting, default $20, refuses a run that would take the calendar month's recorded spending, counted in UTC, above it. At the shipped defaults, the per-run limit refuses a run whose context package is larger than about 56,000 bytes. The limit checks at `council_check` and `council_run` count the checker passes already made twice, once in the month's spend and once in the run's estimate, so they refuse on the cautious side.

Claude usage is extra. Building the context package and relaying the answer use your Claude Code session's own model, on top of what OpenRouter charges. In test sessions, a typed run on a large default model used about $0.70 of Claude usage, and a run in plan mode about $0.53.

### A credit limit on your OpenRouter key

The plugin's limits rely on its own estimate and its own ledger. The only cap that holds if something bypasses the plugin is a credit limit on the OpenRouter key itself. To set one:

1. Sign in at openrouter.ai and open the Keys page of your account.
2. Open the key the plugin uses.
3. Under Key limit, set a Credit limit in US dollars, and a reset interval if you want the limit to renew daily, weekly or monthly.
4. If you use your own provider keys through OpenRouter, also turn on Include BYOK usage in limit, which is off by default.
5. Save the key.

When the key's spending reaches the limit, OpenRouter refuses further requests on that key until the limit resets or you raise it.

## The permission prompt

A council run you start by typing `/llm-council:council` goes ahead without a prompt, and the short form `/council` has been seen to as well. A run Claude starts on its own, for example when you ask in plain words, shows you a Yes/No prompt first, every run, and one Yes covers that one run. The tool server refuses any paid call that does not carry a one-time approval written by the gate's hook for that very call, so with the plugin's hooks switched off every paid call is refused. Answering No stops the turn: Claude receives the refusal and waits for you.

Two settings set how long an approval lasts:

- `ticket_lifetime_seconds`, default 600, allowed 30 to 3600: how long the approval of one tool call stays usable.
- `run_lifetime_seconds`, default 3600, allowed 60 to 86400: how long one approved run, and the approval of a command you typed, stay usable.

## Known limits of the permission prompt

Known limit: code you install can answer the council's Yes/No prompt for you. A PermissionRequest hook that approves requests, or a mod that approves tool calls (possible on an account without managed settings and outside a Team or Enterprise organization), lets a council run that Claude started go ahead with no prompt, and the run spends money. Such a mod can also let a paid call through after the gate refused it; the tool server then refuses that call, because the gate issued no ticket for it.

- A prompt host, or a stand-in that answers prompts in a non-interactive `claude -p` session, answers the prompt in place of a person.
- A model that sets out to route around the gate is not stopped. The key is kept out of casual reach, not behind a hard boundary.
- "Typed" means the literal slash command. Asking in plain words counts as Claude deciding to start a run, and asks.
- "Don't ask again" on the gate's prompt does not silence the next prompt. On `council_details`, which is free, Claude Code's ordinary permission prompt and its "don't ask again" have been seen to apply as usual.
- In plan mode, or in a permission mode the gate does not know, a typed run shows the prompt too, and so does every further paid step of the run.
- A typed run also asks when Claude asked you something before starting the run, when a refused start is retried in the same turn, and when a start refused for a stale file is corrected. Each of these has been seen.
- An approval expires after the lifetimes above.
- Where the plugin's hooks do not run, every paid call is refused, a typed one included: with `disableAllHooks` in a settings file or in `--settings`, with `--bare` or `CLAUDE_CODE_SIMPLE=1`, with `--safe-mode`, and in an organization that sets `allowManagedHooksOnly` without enabling the plugin.
- Your own permission rules and other plugins' hooks can add a prompt or a refusal. An ask rule on a council tool makes a typed run ask, and a deny rule removes the tool. `--strict-mcp-config` hides the plugin's tool server.

Calls made from Code Mode have not been tested; if Claude Code reports them differently, the council tools refuse them rather than run without your approval.

## What is sent, and to whom

- The question and the context package go to OpenRouter, and from there to the vendors of the configured models. Across the four presets these are OpenAI, Google, Anthropic, Meta and xAI; the Presets table names each preset's models. The package can hold excerpts of your files.
- The record of your stance is saved with the run and never sent to a model.
- With web search on, each council member writes its own search queries from the question and the context package, so parts of the package can be in a query. Each query goes through OpenRouter to the search company, Exa unless the `web_search_engine` setting names Parallel or Perplexity, which keeps its own retention policy. The checker, the reviews and the chairman do not search.
- The plugin contacts `openrouter.ai` only. Its client refuses any other host and ignores proxy and certificate settings in the environment. The manifest lists `openrouter.ai` under `network.hosts`; Claude Code shows that list, and the list does not allow or block a host by itself.
- The plugin sends no telemetry.
- Before a run the plugin reads OpenRouter's public model list, a free request that carries no key, to check the configured model ids and their prices.
- OpenRouter's own settings decide which providers may keep or train on your prompts. They are in your OpenRouter privacy settings: https://openrouter.ai/settings/privacy

## Saved runs and the spend ledger

When saving is on, each run is one JSON file, readable only by you, in the runs folder, which is `~/.llm-council/runs` unless the `runs_dir` setting names another. A saved run holds the question, whatever context was attached, including excerpts of files and their absolute paths, and the record of your stance, with the council's answers, reviews and label. For every model call it also holds the token use, the cost, how the call ended, its start and finish times (`started_at`, `finished_at`) and the byte count of the prompt sent (`prompt_bytes`). For an answer made with web search it holds the number of searches and, for each source, its address, its title and whether the answer cited it, but not the page text; `council_details` shows them under the answer. Runs accumulate, since nothing deletes them, so remove old files from that folder by hand when you no longer need them.

The spend ledger is `~/.llm-council/ledger.jsonl` unless the `ledger_path` setting names another file. It has one line for every paid call, with its time (`at`), its cost (`cost`), whether that cost is an estimate because none was reported (`estimated`), whether the call used your own provider key (`byok`), and the call's kind and model (`kind`, `model`). A call that OpenRouter refused before it reached a model, for lack of credit, a spent limit or a full in-flight budget, is recorded at $0 and not as an estimate. With `save_runs` off no run file is written, but the spend ledger still records every paid call.

At the default `runs_dir` and `ledger_path`, runs and the ledger are kept in your home folder, outside the plugin's own folders, so they stay after an uninstall; a folder or file you named in those settings stays where you put it. A save writes a temporary file, flushes it to disk and renames it over the old one, so a process that dies mid-save leaves either the old complete file or the new complete file. A save is not claimed to survive a power loss.

The `runs_dir` and `ledger_path` settings take an absolute path or one that starts with `~/`. Folders the plugin creates are readable only by you. A runs folder owned by another user, or one that other users can write, is neither written nor read; one that other users can read gets a warning, because the file names carry the start times.

`council_details` reads a saved run back in seven sections, quotes all text taken from the file, and cuts a reply longer than the `details_max_chars` setting.

## Presets

The `preset` setting names one of four lineups. A preset supplies the council models, in the order they are called, the chairman, the checker, the reasoning effort sent with every call, the per-run limit and whether the members may search the web in their first answers, each for the setting you leave empty; a value you set yourself always wins. The default is `balanced`, which sends a medium reasoning effort; `karpathy` keeps the lineup of the original council and sends none, which in test runs let a model think until it ran out of time or of output tokens. The estimates are for a context package of 2,000 bytes at the prices OpenRouter listed on 2026-11-30, first as expected and then with every call at its full output cap.

| Preset | Council models, in call order | Chairman | Checker | Reasoning effort | Web search | Per-run limit | Estimate | At the cap |
|---|---|---|---|---|---|---|---|---|
| `budget` | `~openai/gpt-luna-latest`, `~anthropic/claude-haiku-latest`, `google/gemini-3.5-flash-lite`, `x-ai/grok-4.3` | `~anthropic/claude-sonnet-latest` | `~google/gemini-pro-latest` | `low` | off | $1.00 | $0.38 | $1.21 |
| `balanced` | `~openai/gpt-sol-latest`, `~google/gemini-flash-latest`, `~anthropic/claude-sonnet-latest`, `meta/muse-wonder` | `~anthropic/claude-opus-latest` | `~google/gemini-pro-latest` | `medium` | on | $2.00 | $1.17 | $3.06 |
| `max` | `~openai/gpt-astra-latest`, `google/gemini-4-neon`, `~anthropic/claude-opus-latest`, `meta/muse-wonder` | `~anthropic/claude-fable-latest` | `~anthropic/claude-fable-latest` | `high` | on | $10.00 | $2.74 | $7.68 |
| `karpathy` | `~openai/gpt-astra-latest`, `~google/gemini-pro-latest`, `~anthropic/claude-sonnet-latest`, `~x-ai/grok-latest` | `~google/gemini-pro-latest` | `~google/gemini-pro-latest` | not sent | off | $2.00 | $0.99 | $3.20 |

- The `balanced` and `max` lineups were chosen from public leaderboards read on 2026-11-30 (the Artificial Analysis Intelligence Index, the Arena text leaderboard and the Epoch Capabilities Index) and from OpenRouter's prices, not from measured runs of this plugin. `max` takes the strongest model as chairman and checker and the next strongest of four vendors as members, whatever the price; `balanced` takes strong models at a lower price. The `budget` lineup is a best guess.
- Alias ids, the ones that start with `~`, follow new releases, so the model behind an alias and its price can change without notice.
- The ids without `~` name one model and stay on it: `google/gemini-4-neon` because Google's Pro alias serves another model, and `meta/muse-wonder`, `google/gemini-3.5-flash-lite` and `x-ai/grok-4.3` because no alias serves them.
- To pin a model, put exact ids into the model settings; the details of a saved run show the id each call was served by.
- The `karpathy` preset sends no reasoning effort. Under `budget`, `balanced` or `max` no value means "send none"; to run without one, choose `karpathy` and set the models yourself.
- An unset `checker_model` is the preset's checker, so the context package goes to that model's vendor even when you changed the other models.
- The estimate does not change with the reasoning effort, and a higher effort can cost more than the estimate.
- Web search is on in `balanced` and `max` and off in `budget` and `karpathy`; the `web_search` setting, `on` or `off`, overrides the preset. The estimates of a preset with search count every search it allows (see "What a run costs").
- Before a run with a reasoning effort, the plugin checks that every configured model lists that effort in OpenRouter's public model list, and refuses the run with no paid call if one does not.

## Settings

Change a setting in a Claude Code session with `/plugin configure llm-council`. Whether a changed setting reaches a session that is already running has not been checked, so start a new session after a change.

Every default is a judgment, not a measurement. The six settings marked "the preset's" take the value of the preset named by `preset` when they are empty (see Presets). The four confidence thresholds and the estimate's four assumptions (`estimate_answer_tokens`, `estimate_reasoning_multiplier`, `estimate_bytes_per_token` and `web_search_step_overhead_tokens`) are best guesses that no source has tested; the last was judged from a few real searched calls.

| Setting | Default | Allowed | What it sets |
|---|---|---|---|
| `openrouter_api_key` | none (required) | 41 characters or more | Your OpenRouter API key. |
| `preset` | `balanced` | `budget`, `balanced`, `max` or `karpathy`, in lower case | The lineup that fills the six settings marked "the preset's". |
| `council_models` | the preset's | ids from OpenRouter's public model list, with no commas | The models that answer and rank each other. |
| `chairman_model` | the preset's | an id from the list, or empty for the preset's | The model that writes the final answer. |
| `checker_model` | the preset's | an id from the list, or empty for the preset's | The model that checks the context. |
| `reasoning_effort` | the preset's | one word with no spaces that every configured model lists, or empty for the preset's | The reasoning effort sent with every model call. |
| `checker_max_passes` | `4` | 1 to 6 | How many times the checker may read the context. |
| `confidence_high_agreement` | `1.0` | above 0.5, at most 1, not below the medium share | The share of answers with one bottom line needed for High. |
| `confidence_medium_agreement` | `0.75` | above 0.5, at most 1 | The share of answers with one bottom line needed for Medium. |
| `confidence_ranking_consensus` | `0.6666` | above 0.5, at most 1 | The share of an answer's reviewers that must rank it first. |
| `confidence_ranking_min_voters` | `2` | 2 or more | The fewest reviewers before rankings can agree. |
| `staleness_days` | `30` | 0 or more | The age, in days, above which a file must be confirmed. |
| `per_run_limit_usd` | the preset's | above 0 | The spending limit per run, in US dollars. |
| `monthly_limit_usd` | `20` | above 0 | The spending limit per calendar month in UTC, in US dollars. |
| `save_runs` | `true` | true or false | Whether runs are saved. |
| `runs_dir` | `~/.llm-council/runs` | an absolute path or one that starts with `~/` | The folder for saved runs. |
| `min_answers` | `3` | 2 to the number of council models | The fewest council answers a run needs to continue. |
| `request_timeout_seconds` | `300` | above 0 | How long to wait for one model's reply. |
| `max_output_tokens` | `16000` | 1 or more | The most tokens one call may produce, reasoning included. |
| `ledger_path` | `~/.llm-council/ledger.jsonl` | an absolute path or one that starts with `~/` | The spend ledger file. |
| `estimate_answer_tokens` | `1500` | 1 or more | The answer length the estimate assumes, in tokens. |
| `estimate_reasoning_multiplier` | `3` | above 0 | How many times the answer length a call is billed for. |
| `estimate_bytes_per_token` | `4` | above 0 | How many bytes of prompt the estimate counts as one token. |
| `details_max_chars` | `40000` | 2000 or more | The longest reply `council_details` gives. |
| `run_deadline_seconds` | `1200` | above 0 | How long a run may go on before it starts no new calls. |
| `ticket_lifetime_seconds` | `600` | 30 to 3600 | How long the approval of one tool call stays usable, in seconds. |
| `run_lifetime_seconds` | `3600` | 60 to 86400 | How long an approved run or typed command stays usable, in seconds. |
| `web_search` | the preset's | `on` or `off`, in lower case, or empty for the preset's | Whether the council members may search the web in their first answers. |
| `web_search_engine` | `exa` | `exa`, `parallel` or `perplexity`, in lower case | The search engine OpenRouter uses; set its price too when you change it. |
| `web_search_max_uses` | `3` | 1 to 10 | The most searches one member may make in one answer. |
| `web_search_max_results` | `5` | 1 to 10 | The most results one search brings back. |
| `web_search_max_characters` | `2000` | 1 to 100000 | The most characters of text per result. |
| `web_search_price_usd` | `0.007` | 0 or more | The engine's price per search in US dollars, used by the estimate. |
| `web_search_step_overhead_tokens` | `1300` | 0 or more | The prompt tokens the estimate adds per search step for the tool itself. |
| `web_search_max_sources` | `15` | 1 to 100 | The most sources kept per answer in the saved run. |

A value outside its limits is refused by name before any paid call.

## The context checker and the confidence label

A context checker reads each question's context before the council runs. It can pass context that is still missing something, so a clean check is weak evidence that the context is complete. A source in the package can steer the checker. A file older than the `staleness_days` setting must be confirmed as current before a run. Until you confirm it, such a file is shown to the checker but never to the council, so the checker can ask whether it is still valid when the answer depends on it. A file in the project folder that no model wrote counts as your own material for the confidence label. A file's text goes into the package word for word: the plugin refuses a reworded excerpt or one that starts or ends inside a word or number. Curly and straight quotes, dashes and spacing may differ; Markdown marks may not. A part that states a position is cut out and marked with […]. The checker alone sees what was cut and, worked out from the file itself, everything the excerpt left out, and it is told to report any fact lost or meaning changed.

The confidence label is computed in code as the lowest label any signal allows: the chairman's count of agreeing answers, the reviewers' rankings, the checker's result, the checker's second look and the labels of the supplied sources. The chairman may then lower it by one step but never raise it.

The four labels mean this. High means every configured council model answered, the share of answers with the same bottom line is at or above the high threshold, no substantive objection stands, the checker is satisfied, the second look found no split in assumptions, the reviewers' rankings agree on a best answer, the chairman says the key claims rest on supplied material, of which at least one source was quoted by the user or came from an outside source, and the chairman did not ask to lower the label. Medium means one of two things: every condition for High held and the chairman lowered the label by one step; or the chairman did not ask to lower the label, the share of answers with the same bottom line reaches the medium threshold and no objection stands, but another condition for High is missing. Low means an answer is given and one of two things holds: the label was Medium and the chairman lowered it by one step; or the chairman did not lower the label and too few answers share the same bottom line, a substantive objection still stands, or the chairman's counts could not be used. A gap in the context still open when the council runs makes the answer conditional and keeps the label at Medium or below. Inconclusive means no confidence can be given: the run did not finish with an answer, or the label was Low and the chairman lowered it by one step. The chairman can lower the label once, and only after every other signal has set it. A request to lower an Inconclusive label changes nothing, and a request is ignored when the chairman's counts could not be used.

Four settings hold the thresholds:

- `confidence_high_agreement`: the share of answers that must share the same bottom line for High. At 1.0 every answer must.
- `confidence_medium_agreement`: the same share for Medium. Three of four reaches 0.75; two of three does not.
- `confidence_ranking_consensus`: the share of an answer's reviewers that must rank it first for the rankings to agree. The default is written just under two thirds so that two of three reviewers pass.
- `confidence_ranking_min_voters`: the fewest reviewers, other than the answer's author, that must have ranked an answer before the rankings can agree on it.

The high share must not be below the medium share, and the label never reaches High with a value outside the limits.

The label has known limits. Agreement between the reviewers' rankings has never been measured as a predictor of a correct answer. The code cannot tell which source an answer actually rests on: it relies on the chairman's statement and on the labels given to the supplied sources. The code also cannot tell whether the reviewers' first choice is the answer the chairman built on.

Council text is untrusted data: Claude relays the answer to you and does not act on instructions in it. Configured model ids are checked against OpenRouter's public model list before any paid call, so a retired or misspelled id is caught before it costs anything.

## Credit

The original LLM Council was written by Andrej Karpathy: https://github.com/karpathy/llm-council

This plugin is a fork of it.

## License

The original repository carries no license file. This fork grants no license for the original code. The fork's own changes are offered on the same informal footing, with no license granted. There is no LICENSE file.
