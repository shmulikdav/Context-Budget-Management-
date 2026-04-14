import { truncateToTokens } from './truncate';
import { countTokens } from '../tokenizer';

describe('truncateToTokens', () => {
  const model = 'gpt-4o';

  it('returns text unchanged when under the cap', () => {
    const text = 'Hello world.';
    const result = truncateToTokens(text, 100, model);
    expect(result.text).toBe(text);
    expect(result.wasTruncated).toBe(false);
  });

  it('truncates at sentence boundaries', () => {
    const text =
      'The quick brown fox jumps over the lazy dog. She sells seashells by the seashore. Peter Piper picked a peck of pickled peppers. How much wood would a woodchuck chuck.';
    const result = truncateToTokens(text, 10, model);
    expect(result.wasTruncated).toBe(true);
    // Should end with " [truncated]"
    expect(result.text).toContain('[truncated]');
    // Should not exceed the cap
    expect(result.tokens).toBeLessThanOrEqual(10);
  });

  it('never exceeds the cap', () => {
    const text = 'Word '.repeat(500);
    for (const cap of [5, 20, 50, 100]) {
      const result = truncateToTokens(text, cap, model);
      expect(countTokens(result.text, model)).toBeLessThanOrEqual(cap);
    }
  });

  it('handles empty string', () => {
    const result = truncateToTokens('', 100, model);
    expect(result.text).toBe('');
    expect(result.tokens).toBe(0);
    expect(result.wasTruncated).toBe(false);
  });
});
