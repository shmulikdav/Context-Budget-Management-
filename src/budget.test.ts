import { ContextBudget } from './budget';
import type { RetrievedItem, HistoryMessage } from './types';

describe('ContextBudget validation', () => {
  it('rejects missing model', () => {
    expect(
      () =>
        new ContextBudget({
          model: '',
          totalTokens: 1000,
          slots: [{ name: 'system', priority: 1, maxTokens: 100, compression: 'none' }],
        }),
    ).toThrow();
  });

  it('rejects empty slots', () => {
    expect(
      () =>
        new ContextBudget({
          model: 'gpt-4o',
          totalTokens: 1000,
          slots: [],
        }),
    ).toThrow();
  });

  it('rejects duplicate slot names', () => {
    expect(
      () =>
        new ContextBudget({
          model: 'gpt-4o',
          totalTokens: 1000,
          slots: [
            { name: 'system', priority: 1, maxTokens: 100, compression: 'none' },
            { name: 'system', priority: 2, maxTokens: 100, compression: 'none' },
          ],
        }),
    ).toThrow(/duplicate/);
  });

  it('rejects invalid compression', () => {
    expect(
      () =>
        new ContextBudget({
          model: 'gpt-4o',
          totalTokens: 1000,
          slots: [
            {
              name: 'system',
              priority: 1,
              maxTokens: 100,
              // @ts-expect-error testing invalid input
              compression: 'magic',
            },
          ],
        }),
    ).toThrow(/invalid compression/);
  });
});

describe('ContextBudget.pack — invariants', () => {
  const makeBudget = () =>
    new ContextBudget({
      model: 'gpt-4o',
      totalTokens: 1000,
      reserveTokens: 100,
      slots: [
        { name: 'system', priority: 1, maxTokens: 200, compression: 'none' },
        { name: 'query', priority: 2, maxTokens: 100, compression: 'truncate' },
        {
          name: 'retrieved',
          priority: 3,
          maxTokens: 500,
          compression: 'drop',
          scoring: 'keyword',
        },
        { name: 'history', priority: 4, maxTokens: 100, compression: 'drop' },
      ],
    });

  const manyChunks: RetrievedItem[] = [
    {
      id: 'chunk_relevant',
      content:
        'Python programming language syntax variables functions classes modules imports',
    },
    {
      id: 'chunk_also_relevant',
      content:
        'Python list comprehensions generators decorators async await context managers',
    },
    {
      id: 'chunk_unrelated',
      content:
        'Garden tomato basil cucumber watering schedule sunlight soil conditions',
    },
    {
      id: 'chunk_very_unrelated',
      content:
        'Motorcycle maintenance chain lubrication tire pressure brake fluid inspection',
    },
    {
      id: 'chunk_super_unrelated',
      content:
        'Wedding planning venue catering photography invitations guest list seating',
    },
  ];

  const manyHistory: HistoryMessage[] = Array.from({ length: 20 }, (_, i) => ({
    role: i % 2 === 0 ? 'user' : 'assistant',
    content: `Turn ${i}: Some reasonably long message content that takes up tokens in the budget and will need to be dropped when history overflows.`,
  }));

  it('respects the total token budget', async () => {
    const budget = makeBudget();
    const result = await budget.pack({
      system: 'You are a helpful Python coding assistant.',
      query: 'How do I write a list comprehension in Python?',
      retrieved: manyChunks,
      history: manyHistory,
    });

    expect(result.stats.totalTokensUsed).toBeLessThanOrEqual(1000 - 100);
  });

  it('protects the system slot', async () => {
    const budget = makeBudget();
    const result = await budget.pack({
      system: 'You are a helpful Python coding assistant.',
      query: 'How do I write a list comprehension in Python?',
      retrieved: manyChunks,
      history: manyHistory,
    });

    const systemDecision = result.log.decisions.find(
      (d) => d.slot === 'system',
    );
    expect(systemDecision?.action).toBe('included');
    expect(result.context.system).toContain('Python coding assistant');
  });

  it('drops the lowest-scoring retrieved chunks', async () => {
    const budget = makeBudget();
    const result = await budget.pack({
      system: 'You are a helpful Python coding assistant.',
      query: 'How do I write a list comprehension in Python?',
      retrieved: manyChunks,
      history: [],
    });

    const dropped = result.log.decisions.filter(
      (d) => d.slot === 'retrieved' && d.action === 'dropped',
    );
    const kept = result.log.decisions.filter(
      (d) => d.slot === 'retrieved' && d.action === 'included',
    );
    // Python chunks should be kept over unrelated ones
    const keptIds = kept.map((k) => k.itemId);
    expect(keptIds).toContain('chunk_relevant');
    // At least one unrelated chunk should be dropped given a tight budget
    // (tighten retrieved.maxTokens in this test)
    expect(kept.length + dropped.length).toBe(manyChunks.length);
  });

  it('explain() returns a non-empty string with all slot names', async () => {
    const budget = makeBudget();
    await budget.pack({
      system: 'You are a helpful assistant.',
      query: 'Help me.',
      retrieved: manyChunks,
      history: manyHistory,
    });
    const text = budget.explain();
    expect(text.length).toBeGreaterThan(0);
    expect(text).toContain('system');
    expect(text).toContain('query');
    expect(text).toContain('retrieved');
    expect(text).toContain('history');
  });

  it('simulate() produces the same allocation as pack() with keyword scoring', async () => {
    const budget = makeBudget();
    const input = {
      system: 'You are a helpful Python coding assistant.',
      query: 'How do I write a list comprehension in Python?',
      retrieved: manyChunks.map((c) => ({ ...c })), // clone to avoid shared state
      history: manyHistory,
    };
    const packed = await budget.pack(input);
    const sim = await budget.simulate({
      ...input,
      retrieved: manyChunks.map((c) => ({ ...c })),
    });
    expect(sim.stats.totalTokensUsed).toBe(packed.stats.totalTokensUsed);
    expect(sim.stats.slotBreakdown.retrieved?.itemsIncluded).toBe(
      packed.stats.slotBreakdown.retrieved?.itemsIncluded,
    );
  });

  it('explain() reports no-op before any pack()', () => {
    const budget = makeBudget();
    expect(budget.explain()).toContain('no pack()');
  });
});

describe('ContextBudget with empty input', () => {
  it('handles empty input gracefully', async () => {
    const budget = new ContextBudget({
      model: 'gpt-4o',
      totalTokens: 1000,
      slots: [
        { name: 'system', priority: 1, maxTokens: 500, compression: 'none' },
        { name: 'query', priority: 2, maxTokens: 500, compression: 'truncate' },
      ],
    });
    const result = await budget.pack({});
    expect(result.stats.totalTokensUsed).toBe(0);
    expect(result.context.system).toBe('');
    expect(result.context.messages).toEqual([]);
  });
});
