# Changelog

## 0.1.0

Initial release.

- `ContextBudget` class with priority-based slot allocation
- Token counting for OpenAI and Anthropic models via tiktoken
- Scoring strategies: `keyword` (BM25), `embedding` (OpenAI), `llm-judge` (Anthropic/OpenAI), `custom`
- Compression strategies: `none`, `truncate`, `summarize`, `drop`
- `pack()`, `simulate()`, `rankAndTrim()`, `explain()` API
- CLI: `analyze`, `simulate`, `count`, `plan`
- Decision log with per-item rationale and utilization stats
- Lazy peer-dependency imports for `openai` and `@anthropic-ai/sdk`
