# LLM Council

This fork is being turned into a Claude Code plugin. The plugin will run the three-stage LLM council through OpenRouter and return a short answer with a confidence level. It will have no web frontend.

This is a work in progress. It is not usable yet.

The council stages in `backend/council.py` now run as plain functions that validate every ranking and record every call, but nothing calls them yet.

## Credit

The original LLM Council was written by Andrej Karpathy: https://github.com/karpathy/llm-council

## License

The original repository carries no license file. This fork grants no license for the original code.
