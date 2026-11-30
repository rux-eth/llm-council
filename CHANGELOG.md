# Changelog

All notable changes to this plugin. The format follows [Keep a Changelog 1.1.0](https://keepachangelog.com/en/1.1.0/), and the plugin uses [semantic versioning](https://semver.org/) before 1.0: a minor version for a change you can see, a patch for a fix.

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

[0.1.0]: https://github.com/rux-eth/llm-council/releases/tag/v0.1.0
