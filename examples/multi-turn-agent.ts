/**
 * Multi-turn agent example.
 *
 * Shows how a growing conversation history triggers compression as the
 * budget fills up. This example uses drop-based history compression (no
 * LLM calls) so it runs without API keys.
 *
 * Run with: npx ts-node examples/multi-turn-agent.ts
 */

import { ContextBudget, type HistoryMessage } from '../src';

function generateHistory(n: number): HistoryMessage[] {
  const topics = [
    'weather',
    'schedule',
    'email',
    'reminders',
    'travel',
    'meetings',
    'tasks',
  ];
  const result: HistoryMessage[] = [];
  for (let i = 0; i < n; i++) {
    const topic = topics[i % topics.length];
    result.push({
      role: 'user',
      content: `Turn ${i + 1}: Can you help me with ${topic}? I've been thinking about this for a while and it would be great if you could provide some detailed advice based on best practices.`,
    });
    result.push({
      role: 'assistant',
      content: `Turn ${i + 1} response: Sure! Here's some helpful advice about ${topic}. The key things to consider are planning, consistency, and regular review. Let me know if you want me to expand on any of these points.`,
    });
  }
  return result;
}

async function main() {
  const budget = new ContextBudget({
    model: 'gpt-4o',
    totalTokens: 2000,
    reserveTokens: 200,
    slots: [
      { name: 'system', priority: 1, maxTokens: 300, compression: 'none' },
      { name: 'query', priority: 2, maxTokens: 200, compression: 'truncate' },
      {
        name: 'history',
        priority: 3,
        maxTokens: 1200,
        compression: 'drop',
      },
    ],
  });

  // Start with a small history — should all fit
  let history = generateHistory(3);
  let result = await budget.pack({
    system: 'You are a personal assistant.',
    query: 'What should I focus on today?',
    history,
  });

  console.log('=== After 3 turns ===');
  console.log(budget.explain());

  // Add more turns — should start dropping oldest
  history = generateHistory(25);
  result = await budget.pack({
    system: 'You are a personal assistant.',
    query: 'What should I focus on today?',
    history,
  });

  console.log('');
  console.log('=== After 25 turns ===');
  console.log(budget.explain());
  console.log('');
  console.log(
    `Kept ${result.log.stats.slotBreakdown.history?.itemsIncluded ?? 0} of ${history.length} turns.`,
  );
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
