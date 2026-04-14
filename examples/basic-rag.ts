/**
 * Basic RAG example.
 *
 * Shows how to set up a ContextBudget for a RAG pipeline: the retrieved
 * chunks are scored by keyword relevance, and any that don't fit the
 * budget get dropped in order of lowest score first.
 *
 * Run with: npx ts-node examples/basic-rag.ts
 */

import { ContextBudget } from '../src';

async function main() {
  const budget = new ContextBudget({
    model: 'gpt-4o',
    totalTokens: 2000,
    reserveTokens: 200,
    slots: [
      {
        name: 'system',
        priority: 1,
        maxTokens: 500,
        compression: 'none',
      },
      {
        name: 'query',
        priority: 2,
        maxTokens: 200,
        compression: 'truncate',
      },
      {
        name: 'retrieved',
        priority: 3,
        maxTokens: 900,
        compression: 'drop',
        scoring: 'keyword',
      },
      {
        name: 'history',
        priority: 4,
        maxTokens: 200,
        compression: 'drop',
      },
    ],
  });

  const result = await budget.pack({
    system:
      'You are a helpful assistant for a medical records system. Always cite your sources. Never speculate.',

    query: "What were the patient's lab results from last month?",

    retrieved: [
      {
        id: 'chunk_1',
        content:
          'Lab results from March 2025: HbA1c 6.2%, glucose 94 mg/dL, cholesterol 192 mg/dL, LDL 118, HDL 52, triglycerides 110. Patient is managing diabetes well.',
      },
      {
        id: 'chunk_2',
        content:
          'Appointment notes from January 2025: Patient reports mild fatigue in the mornings. Sleep quality has been poor due to stress at work. Recommended 30 minutes of cardio three times per week.',
      },
      {
        id: 'chunk_3',
        content:
          'Insurance policy renewal due April 2026. Current plan is Blue Cross PPO. Monthly premium: $420. Deductible met for 2025.',
      },
      {
        id: 'chunk_4',
        content:
          'Lab results from February 2025: total cholesterol 188 mg/dL, LDL 115, HDL 50, triglycerides 105. Vitamin D: 32 ng/mL. B12: 510 pg/mL.',
      },
      {
        id: 'chunk_5',
        content:
          'Family history: mother had hypertension, father had type 2 diabetes. Patient has no reported allergies to common medications.',
      },
    ],

    history: [
      {
        role: 'user',
        content: 'When was the last appointment?',
      },
      {
        role: 'assistant',
        content:
          'The last appointment was January 15th, 2025. The patient came in for a routine check-up and lab work.',
      },
      {
        role: 'user',
        content: 'Did they have any concerning symptoms?',
      },
      {
        role: 'assistant',
        content:
          'The patient mentioned mild fatigue and some stress-related sleep issues, but nothing acutely concerning.',
      },
    ],
  });

  console.log('=== Optimized context ===');
  console.log('system:', result.context.system);
  console.log('');
  for (const msg of result.context.messages) {
    console.log(`[${msg.role}]`, msg.content.slice(0, 120), '...');
  }

  console.log('');
  console.log('=== Explanation ===');
  console.log(budget.explain());

  console.log('');
  console.log('=== Decision log ===');
  console.log(
    JSON.stringify(
      result.log.decisions.map((d) => ({
        slot: d.slot,
        action: d.action,
        itemId: d.itemId,
        reason: d.reason,
        score: d.relevanceScore?.toFixed(2),
      })),
      null,
      2,
    ),
  );
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
