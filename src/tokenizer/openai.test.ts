import { countOpenAI } from './openai';
import { countTokens } from './index';

describe('countOpenAI', () => {
  it('returns 0 for empty string', () => {
    expect(countOpenAI('', 'gpt-4o')).toBe(0);
  });

  it('counts a short phrase', () => {
    const n = countOpenAI('Hello world', 'gpt-4o');
    expect(n).toBeGreaterThan(0);
    expect(n).toBeLessThan(5);
  });

  it('counts more tokens for longer text', () => {
    const short = countOpenAI('one two three', 'gpt-4o');
    const long = countOpenAI(
      'one two three four five six seven eight nine ten',
      'gpt-4o',
    );
    expect(long).toBeGreaterThan(short);
  });

  it('handles different encodings for different models', () => {
    const o200k = countOpenAI('Hello world this is a test', 'gpt-4o');
    const cl100k = countOpenAI('Hello world this is a test', 'gpt-4');
    // Both should be positive; values may differ but shouldn't be wildly off
    expect(o200k).toBeGreaterThan(0);
    expect(cl100k).toBeGreaterThan(0);
  });
});

describe('countTokens router', () => {
  it('routes gpt models to openai counter', () => {
    expect(countTokens('Hello', 'gpt-4o')).toBeGreaterThan(0);
  });

  it('routes claude models to anthropic counter', () => {
    expect(countTokens('Hello', 'claude-sonnet-4-20250514')).toBeGreaterThan(
      0,
    );
  });

  it('returns 0 for empty strings', () => {
    expect(countTokens('', 'gpt-4o')).toBe(0);
    expect(countTokens('', 'claude-sonnet-4-20250514')).toBe(0);
  });
});
