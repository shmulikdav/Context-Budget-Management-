import { keywordScoreBatch, tokenize } from './keyword';

describe('tokenize', () => {
  it('lowercases and strips stopwords', () => {
    const tokens = tokenize('The quick brown Fox jumps over a Lazy dog');
    expect(tokens).toContain('quick');
    expect(tokens).toContain('brown');
    expect(tokens).toContain('fox');
    // `the` and `a` are stopwords — should be dropped
    expect(tokens).not.toContain('the');
    expect(tokens).not.toContain('a');
  });

  it('returns empty array for empty input', () => {
    expect(tokenize('')).toEqual([]);
  });
});

describe('keywordScoreBatch', () => {
  it('ranks relevant chunks higher than irrelevant ones', () => {
    const chunks = [
      'Chocolate chip cookie recipe with butter sugar flour baking powder',
      'Car engine maintenance oil change filter replacement schedule',
      'Apple pie baking instructions crust filling oven temperature',
    ];
    const scores = keywordScoreBatch(chunks, 'baking dessert recipe');
    expect(scores[0]).toBeGreaterThan(scores[1]!); // cookie > car
    expect(scores[2]).toBeGreaterThan(scores[1]!); // pie > car
  });

  it('returns normalized scores in [0, 1]', () => {
    const scores = keywordScoreBatch(
      ['apple pie recipe', 'banana bread recipe', 'car engine'],
      'recipe',
    );
    for (const s of scores) {
      expect(s).toBeGreaterThanOrEqual(0);
      expect(s).toBeLessThanOrEqual(1);
    }
    expect(Math.max(...scores)).toBe(1);
  });

  it('returns empty array for empty input', () => {
    expect(keywordScoreBatch([], 'query')).toEqual([]);
  });

  it('returns zeros for empty query', () => {
    const scores = keywordScoreBatch(['one', 'two'], '');
    expect(scores).toEqual([0, 0]);
  });
});
