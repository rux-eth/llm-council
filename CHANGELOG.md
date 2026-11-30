# Changelog

All notable changes to this plugin. The format follows [Keep a Changelog 1.1.0](https://keepachangelog.com/en/1.1.0/), and the plugin uses [semantic versioning](https://semver.org/) before 1.0: a minor version for a change you can see, a patch for a fix.

## [0.2.0] - 2026-11-30

### Changed

- The `max` preset now uses the strongest model as chairman and as checker (`~anthropic/claude-fable-latest`) and the next strongest of four vendors as members: `~openai/gpt-astra-latest`, `google/gemini-4-neon`, `~anthropic/claude-opus-latest` and `meta/muse-wonder`. Its per-run limit is $10.00, up from $3.00, and its estimate for a short question is $2.23, up from $1.51.
- The `balanced` preset, the default, now has `~google/gemini-flash-latest` and `meta/muse-wonder` as members in place of `~google/gemini-pro-latest` and `~x-ai/grok-latest`. Its estimate for a short question is $0.87, up from $0.76; its chairman, checker, reasoning effort and per-run limit are unchanged.
- A value you set yourself for `council_models`, `chairman_model`, `checker_model` or `per_run_limit_usd` still wins. A setting you left empty takes the preset's new value: under `max`, your own council models now run with the new checker and the new limit unless you set those too.
- Under `balanced` and `max` the question and the context package now also go to Meta, and no longer to xAI. `budget` and `karpathy` are unchanged.

## [0.1.0] - 2026-11-29

The first public release.

### Added

- The `/llm-council:council` command. Claude builds a neutral context package, a checker model lists what is missing, Claude fills what it can from the conversation, the project's files and its memory and asks you the rest, the most pressing first. Then four models answer on their own, review and rank each other's answers without knowing who wrote them, and a chairman writes the answer.
- A confidence label, High, Medium, Low or Inconclusive, computed in code. The chairman may lower it by one step, never raise it. A gap left open keeps it at Medium or below.
- Presets: `budget`, `balanced` (the default), `max` and `karpathy` set the lineup, the reasoning effort and the per-run limit in one setting.
- A permission gate: a run you type goes ahead; a run Claude starts on its own asks you Yes or No first, every time, enforced by a hook and a one-time ticket the tool server checks.
- Spending controls: an estimate before any paid call, a per-run and a monthly limit, and a spend ledger. A run stops at the first refusal from OpenRouter for credit, the key's limit or a budget.
- Saved runs, with each model's answer, the reviews, the rankings, the costs and the confidence inputs available on request at no cost.
- Sources kept word for word: a reworded excerpt from a file is refused, and a slanted part is cut out and shown only to the checker, together with what the excerpt left out of the file.

### Changed

- Compared with the original LLM Council: no web frontend and no server. The plugin runs inside Claude Code, calls OpenRouter directly and uses the Python standard library only.

[0.2.0]: https://github.com/rux-eth/llm-council/releases/tag/v0.2.0
[0.1.0]: https://github.com/rux-eth/llm-council/releases/tag/v0.1.0
