import { dropToTokens, dropHistoryToTokens } from './drop';
import type { RetrievedItem, HistoryMessage } from '../types';

describe('dropToTokens', () => {
  const model = 'gpt-4o';

  it('keeps highest-scoring items first', () => {
    const items: RetrievedItem[] = [
      { id: 'a', content: 'short one', score: 0.2 },
      { id: 'b', content: 'another short one here', score: 0.9 },
      { id: 'c', content: 'yet more content here', score: 0.5 },
    ];
    const result = dropToTokens(items, 100, model);
    // With a generous cap, all three fit
    expect(result.kept).toHaveLength(3);
    expect(result.dropped).toHaveLength(0);
  });

  it('drops lowest-scoring items when budget is tight', () => {
    const items: RetrievedItem[] = Array.from({ length: 10 }, (_, i) => ({
      id: `chunk_${i}`,
      content:
        'This is a longer piece of content that uses more tokens to make the budget binding when we try to include everything at once.',
      score: i / 10,
    }));
    const result = dropToTokens(items, 30, model);
    // Some items kept, some dropped
    expect(result.kept.length).toBeGreaterThan(0);
    expect(result.dropped.length).toBeGreaterThan(0);
    // Kept + dropped = input
    expect(result.kept.length + result.dropped.length).toBe(items.length);
    // Final tokens fit the cap
    expect(result.finalTokens).toBeLessThanOrEqual(30);
    // The highest-scoring item (chunk_9) should be kept
    expect(result.kept.find((k) => k.id === 'chunk_9')).toBeDefined();
    // The lowest-scoring (chunk_0) should be dropped
    expect(result.dropped.find((d) => d.item.id === 'chunk_0')).toBeDefined();
  });

  it('drops items below dropThreshold regardless of budget', () => {
    const items: RetrievedItem[] = [
      { id: 'a', content: 'hi', score: 0.9 },
      { id: 'b', content: 'hi', score: 0.1 },
      { id: 'c', content: 'hi', score: 0.5 },
    ];
    const result = dropToTokens(items, 1000, model, 0.3);
    expect(result.kept.map((k) => k.id).sort()).toEqual(['a', 'c']);
    expect(result.dropped.map((d) => d.item.id)).toEqual(['b']);
  });

  it('returns empty result for empty input', () => {
    const result = dropToTokens([], 100, model);
    expect(result).toEqual({ kept: [], dropped: [], finalTokens: 0 });
  });
});

describe('dropHistoryToTokens', () => {
  const model = 'gpt-4o';

  it('keeps most recent messages when overflowing', () => {
    const messages: HistoryMessage[] = Array.from({ length: 20 }, (_, i) => ({
      role: i % 2 === 0 ? 'user' : 'assistant',
      content: `Message number ${i} has some content in it that adds up to roughly ten tokens or so.`,
    }));

    const result = dropHistoryToTokens(messages, 50, model);
    // Final tokens fit the cap
    expect(result.finalTokens).toBeLessThanOrEqual(50);
    // Kept messages are the most recent ones (highest indices)
    const keptIndices = result.kept.map((m) =>
      parseInt(m.content.match(/number (\d+)/)![1]!, 10),
    );
    const droppedIndices = result.dropped.map((m) =>
      parseInt(m.content.match(/number (\d+)/)![1]!, 10),
    );
    if (keptIndices.length > 0 && droppedIndices.length > 0) {
      expect(Math.min(...keptIndices)).toBeGreaterThan(
        Math.max(...droppedIndices),
      );
    }
  });
});
