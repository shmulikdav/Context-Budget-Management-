/**
 * context-budget demo — multi-turn coding agent
 * ════════════════════════════════════════════════
 *
 * The scenario:
 *
 *   A senior engineer is on turn 42 of a pair-programming session with a
 *   coding assistant. Earlier in the session (around turn 8) the assistant
 *   pointed out a bug in a React `useState` hook. They moved on, discussed
 *   tailwind, built out a router, and now on turn 42 the user asks:
 *
 *     "The bug you pointed out earlier in the useState hook — how do I fix it?"
 *
 *   The critical context is 34 turns back. Recent turns are about unrelated
 *   work. A naive approach either:
 *     - stuffs everything in and overflows the token budget, OR
 *     - hard-truncates and drops the very turn the user is referencing.
 *
 *   The realistic production answer combines two things:
 *     1. Retrieval over the conversation itself surfaces the turn-8 exchange
 *        as a "memory chunk" for the current query.
 *     2. context-budget scores the memory chunks, keeps the relevant ones,
 *        drops the noise, and preserves recent verbatim history with room
 *        to spare — logging every decision.
 *
 * Run:
 *
 *   npx ts-node examples/demo-multi-turn-agent.ts
 *
 * No API keys required — uses keyword (BM25) scoring throughout.
 */

import {
  ContextBudget,
  countTokens,
  type HistoryMessage,
  type Message,
  type RetrievedItem,
} from '../src';

// ───────────────────────────────────────────────────────────────────────────
// Configuration
// ───────────────────────────────────────────────────────────────────────────

const MODEL = 'gpt-4o';
const TOTAL_TOKENS = 4000;
const RESERVE_TOKENS = 800;
const AVAILABLE = TOTAL_TOKENS - RESERVE_TOKENS; // 3200 for input

// ───────────────────────────────────────────────────────────────────────────
// Fixture
// ───────────────────────────────────────────────────────────────────────────

const SYSTEM_PROMPT = `You are a senior TypeScript engineer pair-programming with the user on a React + Vite application. You care about correctness, idiomatic hooks, and avoiding common React pitfalls. When you spot a bug, you explain it concisely with a concrete fix. When asked to recall something from earlier in the conversation, you cite the specific turn and quote the relevant code. Never fabricate prior discussion — if you cannot find it in the context, say so. Always prefer functional updater form for useState when the next value depends on the previous one. Keep responses short and code-focused.`;

const USER_QUERY =
  'What was the useState hook bug you identified earlier? Show the corrected code using the functional updater pattern.';

/**
 * Simulated retrieval output — a semantic index over the conversation and
 * the project docs. Six chunks: two gold (directly about the useState bug),
 * one decent (React hooks general), three noise (unrelated topics from
 * elsewhere in the session).
 */
function buildMemories(): RetrievedItem[] {
  return [
    {
      id: 'memory_turn_8',
      content:
        'Turn 8 (assistant): I see a bug in your useState hook. You wrote `setCount(count + 1)` inside a setTimeout, which reads a stale `count` closure. When the timer fires after other state updates, it applies the wrong value. You should use the functional updater form: `setCount(prev => prev + 1)`. That reads the latest state when the update runs, not when the closure was captured.',
    },
    {
      id: 'memory_docs_usestate_functional',
      content:
        'React docs on the useState functional updater pattern: when the next state depends on the previous state, pass a function to the setter. Example: setCount(prev => prev + 1). This ensures the update uses the latest committed state. It avoids the stale closure bug in event handlers, timers, and useEffect callbacks where the useState reference was captured at render time.',
    },
    {
      id: 'memory_react_hooks_tip',
      content:
        'General React hooks tip: Always list every reactive value referenced inside useEffect in the dependency array. Missing dependencies cause stale closures and missed updates. Enable the exhaustive-deps ESLint rule to catch these automatically.',
    },
    {
      id: 'memory_tailwind_colors',
      content:
        'Turn 17 (assistant): For the button hover state, use `hover:bg-indigo-600` instead of a custom class. Tailwind ships with a full indigo palette from 50 to 950. The active state can use `active:bg-indigo-700` for visual feedback.',
    },
    {
      id: 'memory_router_config',
      content:
        'Turn 29 (assistant): Your router configuration should wrap the app in a BrowserRouter and use nested Routes for the dashboard shell. Lazy-load the heavy routes with React.lazy and Suspense to keep the initial bundle small.',
    },
    {
      id: 'memory_package_json',
      content:
        "Turn 3 (user): Here's my package.json dependencies. react 18.3.1, react-dom 18.3.1, vite 5.4.0, typescript 5.5.0, tailwindcss 3.4.0, react-router-dom 6.26.0, zod 3.23.0. Dev deps include eslint, prettier, and vitest.",
    },
  ];
}

/**
 * Build a plausible 42-turn conversation. The turns are templated to be long
 * enough to force real budget pressure (~40–70 tokens each) but deliberately
 * boring so the demo isn't buried in fixture text.
 */
function buildHistory(): HistoryMessage[] {
  const turns: HistoryMessage[] = [];
  const topics = [
    'project setup and initial vite configuration with typescript strict mode enabled',
    'directory layout choices for components hooks utilities and integration tests',
    'installing tailwind and postcss and wiring up the base theme variables',
    'creating a layout shell with header sidebar and content area using flexbox',
    'building the counter component that renders a number with increment and decrement buttons',
    'running the counter with a setInterval timer and seeing unexpected values after several ticks',
    'adding a console log inside the timer callback to debug the stale value issue',
    // Turn 8 — the useState bug discussion. Handled specially below.
    '__USESTATE_BUG__',
    'moving on to styling the header with hover states and focus rings',
    'refactoring the sidebar into a collapsible panel with smooth transitions',
    'adding a theme toggle that stores the preference in local storage',
    'wiring up the dashboard skeleton with placeholder content blocks',
    'building a reusable form input component with error state and helper text',
    'adding zod validation for the form inputs and handling submission errors',
    'writing a small use-form hook that wraps the validation and submit flow',
    'testing the form with various invalid inputs and edge cases',
    'connecting the form to a mock api endpoint and handling loading states',
    'adding toast notifications for form submission success and failure',
    'refactoring the button component to accept variant and size props',
    'building an icon button variant that uses the same button primitive',
    'adding hover and active tailwind classes to the indigo button variant',
    'discussing the router architecture and whether to use data loaders',
    'installing react-router-dom and creating the top-level route config',
    'wrapping the app in the browser router and mounting the dashboard shell',
    'adding nested routes for the settings and profile pages inside the dashboard',
    'lazy loading the heavy profile route with react lazy and suspense',
    'adding a loading spinner fallback for the suspended route boundaries',
    'testing the navigation flow between the dashboard and profile routes',
    'fixing a subtle navigation issue where going back to the dashboard lost scroll position',
    'adding a use-scroll-restore helper that snapshots scroll on route change',
    'hooking up the settings page to the user preferences api endpoint',
    'handling the api error case and showing a retry button on the settings page',
    'adding a debounced search input to the dashboard filter bar',
    'implementing the debounce helper using a ref and useeffect cleanup',
    'fixing a typescript type error in the debounce helper generic parameter',
    'reviewing the final router structure and confirming all routes work end to end',
    'running lint and prettier across the whole project and fixing style violations',
    'adding a github actions workflow for running the test suite on every push',
    'configuring the workflow to cache the pnpm store for faster builds',
    'tagging a release candidate and drafting the changelog entries',
    'reviewing the changelog draft and catching a few missing entries to add',
    'final walkthrough of the app confirming everything works before shipping',
  ];

  topics.forEach((topic, i) => {
    const turnNumber = i + 1;
    if (topic === '__USESTATE_BUG__') {
      // Turn 8: the critical useState bug exchange — verbatim in history.
      turns.push({
        role: 'user',
        content: `Turn ${turnNumber} user: look at my counter component. I call setCount(count + 1) inside a setTimeout and the final value is wrong after several timer ticks. What is going on?`,
      });
      turns.push({
        role: 'assistant',
        content: `Turn ${turnNumber} assistant: your useState hook has a stale closure bug. setCount(count + 1) reads the count variable captured when the closure was created, not the latest state. Use the functional updater pattern: setCount(prev => prev + 1). That reads the latest committed state when the update runs, which fixes the stale value issue in your counter timer.`,
      });
      return;
    }
    turns.push({
      role: 'user',
      content: `Turn ${turnNumber} user: can we talk about ${topic}. I want to make sure we handle this correctly and do not introduce any regressions in the parts we already built.`,
    });
    turns.push({
      role: 'assistant',
      content: `Turn ${turnNumber} assistant: sure, let me walk through it. We should focus on ${topic}. Here is what I recommend based on the current state of the project and the patterns we have already established in the codebase.`,
    });
  });
  return turns;
}

const history = buildHistory();
const memories = buildMemories();

// ───────────────────────────────────────────────────────────────────────────
// BEFORE: naive context handling
// ───────────────────────────────────────────────────────────────────────────

function section(title: string): void {
  console.log('');
  console.log('═'.repeat(72));
  console.log(`  ${title}`);
  console.log('═'.repeat(72));
}

function mentionsUseStateBug(content: string): boolean {
  const lower = content.toLowerCase();
  return (
    lower.includes('usestate') &&
    (lower.includes('stale closure') ||
      lower.includes('functional updater') ||
      lower.includes('prev => prev'))
  );
}

function demoBefore(): void {
  section('BEFORE — naive "stuff everything in" approach');

  // A naive multi-turn pipeline doesn't have retrieval over the conversation.
  // It just concatenates: system + all history turns + current query.
  const allMessages: Message[] = [
    { role: 'system', content: SYSTEM_PROMPT },
    ...history.map((m) => ({ role: m.role, content: m.content }) as Message),
    { role: 'user', content: USER_QUERY },
  ];

  const totalTokens = allMessages.reduce(
    (sum, m) => sum + countTokens(m.content, MODEL),
    0,
  );
  const overflow = totalTokens - AVAILABLE;

  console.log(
    `Naive payload: ${allMessages.length} messages (system + ${history.length} history + query), ${totalTokens} tokens`,
  );
  console.log(`Available budget: ${AVAILABLE} tokens`);
  if (overflow > 0) {
    console.log(
      `❌ OVERFLOW by ${overflow} tokens. Sending as-is would cost extra or throw.`,
    );
  } else {
    console.log('(Fits — demo fixture is not tight enough; increase history.)');
  }

  // Standard naive fallback: hard-truncate from the START, keeping the system
  // prompt plus the N most recent messages until it fits. This is what
  // LangChain's ConversationBufferWindowMemory, basic OpenAI chat wrappers,
  // and most hand-rolled pipelines do.
  console.log('');
  console.log('Fallback: hard-truncate oldest history messages until it fits.');
  const systemMsg = allMessages[0]!;
  const queryMsg = allMessages[allMessages.length - 1]!;
  const historyMsgs = allMessages.slice(1, -1);
  const systemTokens = countTokens(systemMsg.content, MODEL);
  const queryTokens = countTokens(queryMsg.content, MODEL);
  const historyBudget = AVAILABLE - systemTokens - queryTokens;

  // Keep history from the END (most recent) until we blow historyBudget.
  const keptHistoryReversed: Message[] = [];
  let historyUsed = 0;
  for (const m of [...historyMsgs].reverse()) {
    const t = countTokens(m.content, MODEL);
    if (historyUsed + t > historyBudget) break;
    keptHistoryReversed.push(m);
    historyUsed += t;
  }
  const keptHistory = keptHistoryReversed.reverse();
  const finalNaive = [systemMsg, ...keptHistory, queryMsg];
  const finalTokens = systemTokens + historyUsed + queryTokens;

  // The critical question: did any surviving history message still contain
  // the useState bug explanation?
  const hasBugContext = keptHistory.some((m) => mentionsUseStateBug(m.content));
  const oldestKeptTurn = keptHistory[0]?.content.match(/Turn (\d+)/)?.[1];
  const newestKeptTurn = keptHistory[keptHistory.length - 1]?.content.match(/Turn (\d+)/)?.[1];

  console.log(
    `Truncate-oldest kept ${finalNaive.length}/${allMessages.length} messages, ${finalTokens}/${AVAILABLE} tokens.`,
  );
  if (oldestKeptTurn && newestKeptTurn) {
    console.log(
      `   Oldest surviving turn: ${oldestKeptTurn}. Newest: ${newestKeptTurn}.`,
    );
  }
  console.log(
    `   ${hasBugContext ? '✅' : '❌'} useState bug explanation still in context? ${hasBugContext ? 'YES' : 'NO — turn 8 was dropped.'}`,
  );
  if (!hasBugContext) {
    console.log(
      '   → The model has no record of the bug discussion. It will either',
    );
    console.log(
      '     answer "I don\'t see any prior useState bug" or fabricate a fix.',
    );
    console.log(
      '   → Silent quality failure. No log, no signal that something was lost.',
    );
  }
}

// ───────────────────────────────────────────────────────────────────────────
// AFTER: context-budget
// ───────────────────────────────────────────────────────────────────────────

async function demoAfter(): Promise<void> {
  section('AFTER — context-budget pack()');

  const budget = new ContextBudget({
    model: MODEL,
    totalTokens: TOTAL_TOKENS,
    reserveTokens: RESERVE_TOKENS,
    slots: [
      { name: 'system', priority: 1, maxTokens: 400, compression: 'none' },
      { name: 'query', priority: 2, maxTokens: 200, compression: 'truncate' },
      {
        name: 'retrieved',
        priority: 3,
        maxTokens: 250, // tight — only the top-scoring chunks fit
        compression: 'drop',
        scoring: 'keyword',
        dropThreshold: 0.2, // drop anything below 20% relevance regardless
      },
      { name: 'history', priority: 4, maxTokens: 1600, compression: 'drop' },
    ],
  });

  const { context, log, stats } = await budget.pack({
    system: SYSTEM_PROMPT,
    query: USER_QUERY,
    retrieved: memories.map((m) => ({ ...m })), // clone so we don't mutate
    history,
  });

  console.log(budget.explain());
  console.log('');
  console.log(
    `Packed context: ${context.messages.length} messages, ${stats.totalTokensUsed}/${AVAILABLE} tokens.`,
  );

  // Which memory chunks survived?
  const retrievedDecisions = log.decisions.filter(
    (d) => d.slot === 'retrieved',
  );
  const keptMemoryIds = retrievedDecisions
    .filter((d) => d.action === 'included')
    .map((d) => ({
      id: d.itemId ?? '',
      score: d.relevanceScore ?? 0,
    }));
  const droppedMemoryIds = retrievedDecisions
    .filter((d) => d.action === 'dropped')
    .map((d) => ({
      id: d.itemId ?? '',
      score: d.relevanceScore ?? 0,
    }));

  console.log('');
  console.log('Memory chunks kept (ranked by keyword score):');
  for (const m of keptMemoryIds.sort((a, b) => b.score - a.score)) {
    console.log(`   ✅ ${m.id.padEnd(34)} score=${m.score.toFixed(2)}`);
  }
  console.log('Memory chunks dropped (below score / no budget):');
  for (const m of droppedMemoryIds.sort((a, b) => b.score - a.score)) {
    console.log(`   ❌ ${m.id.padEnd(34)} score=${m.score.toFixed(2)}`);
  }

  console.log('');
  const historyKept = stats.slotBreakdown.history?.itemsIncluded ?? 0;
  const historyDropped = stats.slotBreakdown.history?.itemsDropped ?? 0;
  console.log(
    `History: kept ${historyKept} most-recent messages, dropped ${historyDropped} older ones.`,
  );
  console.log(
    '(Drop strategy = FIFO: oldest turns go first so recent context is preserved verbatim.)',
  );

  // Assertion: the turn-8 memory MUST have survived, otherwise the demo
  // silently misleads the viewer.
  const gold = keptMemoryIds.find((m) => m.id === 'memory_turn_8');
  if (!gold) {
    throw new Error(
      'Demo fixture broken: memory_turn_8 should have been kept by keyword scoring. Tune the fixture.',
    );
  }
  if (stats.totalTokensUsed > AVAILABLE) {
    throw new Error(
      `Budget invariant violated: used ${stats.totalTokensUsed} > ${AVAILABLE}.`,
    );
  }

  console.log('');
  console.log(
    `✅ Gold memory_turn_8 survived with score ${gold.score.toFixed(2)} — the user's question is answerable.`,
  );
  console.log(`✅ Total tokens ${stats.totalTokensUsed} ≤ ${AVAILABLE} budget — no overflow.`);
  console.log(
    `✅ Every decision is in log.decisions — ${log.decisions.length} entries.`,
  );
}

// ───────────────────────────────────────────────────────────────────────────
// Takeaway
// ───────────────────────────────────────────────────────────────────────────

function printTakeaway(): void {
  section('TAKEAWAY');
  console.log(
    `
NAIVE:   Overflowed the budget. Truncated to fit. Dropped the exact turn
         the user is asking about. Model will say "what useState bug?"
         or invent a fix. Silent quality failure.

BUDGET:  Scored all memory chunks by keyword relevance to the query.
         Kept the gold turn-8 exchange + functional-updater docs chunk.
         Dropped the tailwind, router, and package.json noise chunks.
         Kept the most recent history turns within the 1600-token cap.
         Every decision is in the log — debuggable, auditable, measurable.

The shift: stop thinking "how much fits" → start thinking "what belongs here".
`.trim(),
  );
  console.log('');
}

// ───────────────────────────────────────────────────────────────────────────
// Main
// ───────────────────────────────────────────────────────────────────────────

async function main(): Promise<void> {
  console.log(
    `\ncontext-budget demo — multi-turn coding agent (${history.length / 2} turns, ${memories.length} memory chunks)`,
  );

  demoBefore();
  await demoAfter();
  printTakeaway();
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
