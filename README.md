# context-budget

**Intelligent context window management for LLM applications.**

Most RAG systems and agents do one of two things with context:

1. **Stuff everything in** and hope it fits.
2. **Hard truncate** at a token limit with no intelligence about what gets cut.

Both fail silently in production — the wrong chunk gets dropped, the system prompt is severed mid-sentence, 80% of the context is boilerplate burning tokens on every call.

`context-budget` treats the context window as what it actually is: **a budget, not a bucket.** You define slots (`system`, `query`, `retrieved`, `history`), set priorities and scoring rules, and `context-budget` handles allocation, compression, and dropping — then returns a full decision log explaining every choice it made.

## Install

```bash
npm install context-budget
```

Peer dependencies are optional — you only need them for specific strategies:

- `openai` for `embedding` scoring
- `@anthropic-ai/sdk` for `llm-judge` scoring or `summarize` compression with Claude

Keyword scoring, truncation, and drop compression run with zero external deps.

## Quick start — RAG in 20 lines

```typescript
import { ContextBudget } from 'context-budget';

const budget = new ContextBudget({
  model: 'gpt-4o',
  totalTokens: 8000,
  reserveTokens: 1000,
  slots: [
    { name: 'system',    priority: 1, maxTokens: 2000, compression: 'none' },
    { name: 'query',     priority: 2, maxTokens: 500,  compression: 'truncate' },
    { name: 'retrieved', priority: 3, maxTokens: 4000, compression: 'drop', scoring: 'keyword' },
    { name: 'history',   priority: 4, maxTokens: 1500, compression: 'drop' },
  ],
});

const { context, log } = await budget.pack({
  system: SYSTEM_PROMPT,
  query: userMessage,
  retrieved: retrievedChunks,   // [{ id, content }]
  history: conversationHistory, // [{ role, content }]
});

// context is ready to send to the LLM — fits exactly within the budget
// log explains every allocation decision
console.log(budget.explain());
```

## Core concept: slots

A **slot** is a named section of the context window with its own budget, priority, and compression rules.

| Slot | Typical use | Priority |
|------|-------------|----------|
| `system` | System prompt, persona, rules | 1 (protected) |
| `query` | Current user message | 2 (protected) |
| `retrieved` | RAG chunks, tool outputs | Scored + ranked |
| `history` | Conversation history | Compressed by age |
| `scratch` | Intermediate reasoning | Lowest priority |

Slots are processed in priority order (lowest number first). When a slot overflows its allocation, the compression strategy kicks in.

## Scoring strategies

| Strategy | API calls | Cost | Quality | When to use |
|----------|-----------|------|---------|-------------|
| `keyword` | 0 | Free | Good | Development, simulation, cost-sensitive prod |
| `embedding` | 1 batch | ~$0.00002 | Very good | Production default |
| `llm-judge` | 1 structured | ~$0.001 | Best | Quality-critical |
| `custom` | You decide | You decide | You decide | Bring your own reranker |

Embedding is `text-embedding-3-small` by default. All chunks + query are embedded in one batch API call — regardless of chunk count.

## Compression strategies

| Strategy | Description | LLM call |
|----------|-------------|----------|
| `none` | Never compress. Overflow throws. | No |
| `truncate` | Cut at sentence boundaries, append `[truncated]` | No |
| `drop` | Drop lowest-scoring (retrieved) or oldest (history) items | No |
| `summarize` | LLM call compresses to `compressionTarget` tokens | Yes |

## Decision log

Every `pack()` call returns a structured log:

```typescript
{
  totalTokensUsed: 7840,
  decisions: [
    {
      slot: 'system',
      action: 'included',
      reason: 'Protected slot (priority 1). Used 1847 tokens.',
      tokensAfter: 1847
    },
    {
      slot: 'retrieved',
      itemId: 'chunk_3',
      action: 'dropped',
      reason: 'Relevance score 0.08. Budget exhausted (3891/4000 tokens used).',
      tokensBefore: 98,
      tokensAfter: 0,
      relevanceScore: 0.08
    },
    {
      slot: 'history',
      action: 'compressed',
      reason: 'History exceeded slot budget (1500 tokens). Summarized 18 turns into 380 tokens.',
      tokensBefore: 2240,
      tokensAfter: 380
    }
  ]
}
```

`budget.explain()` renders this as a human-readable table:

```
context-budget allocation — last pack()
────────────────────────────────────────────
Total budget:    8,000 tokens
Used:            7,840 tokens (98%)

Slot breakdown:
  system    ████████░░   1,847 / 2,000   included as-is
  query     █░░░░░░░░░     156 / 500     included as-is
  retrieved ████████░░   3,891 / 4,000   3 of 4 included
                                         chunk_3 dropped (score: 0.08)
  history   ███░░░░░░░     380 / 1,500   compressed
```

## Dry-run simulation

```typescript
const { log } = await budget.simulate(input);
console.log(budget.explain());
```

`simulate()` runs the full allocation pipeline but forces keyword scoring and falls back to truncate when it would otherwise call out to an LLM. Use it in tests, CI, or just to check your slot sizes.

## CLI

```bash
# Token breakdown of a prompt file
npx context-budget analyze --file prompt.txt --model gpt-4o

# Dry-run pack() from a JSON context file
npx context-budget simulate --file context.json --budget 8000

# Token count of a string
npx context-budget count "Hello world" --model gpt-4o

# Interactive budget planner
npx context-budget plan
```

## Integration recipes

### LangChain document transformer

```typescript
const trimmedDocs = await budget.rankAndTrim(docs, query, { maxTokens: 4000 });
```

### Express middleware

```typescript
app.post('/chat', async (req, res) => {
  const { context, log } = await budget.pack({
    system: SYSTEM_PROMPT,
    query: req.body.message,
    retrieved: await vectorDB.search(req.body.message),
    history: await getHistory(req.body.sessionId),
  });
  telemetry.track('context_budget', log.stats);
  const response = await llm.complete(context);
  res.json({ response, budgetUsed: log.stats.utilizationPercent });
});
```

## The meta-problem

Relevance scoring requires an LLM call. So we're spending tokens to save tokens. The trade-off is always exposed in the decision log:

| Scenario | Strategy | LLM calls per pack() |
|----------|----------|----------------------|
| Development | `keyword` | 0 |
| Production, cost-sensitive | `embedding` | 1 batch |
| Production, quality-critical | `llm-judge` | 1 structured |

One embedding call costs ~$0.00002 and saves potentially thousands of wasted tokens. The decision log shows both sides so you can see exactly what budget management is costing and saving.

## License

MIT
