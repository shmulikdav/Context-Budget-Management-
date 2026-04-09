/**
 * Custom scoring: user provides a function, we call it for every chunk.
 */

import type { CustomScoringConfig } from '../types';

export async function customScoreBatch(
  chunks: string[],
  query: string,
  config: CustomScoringConfig,
): Promise<number[]> {
  const scores: number[] = [];
  for (const chunk of chunks) {
    const result = await Promise.resolve(config.fn(chunk, query));
    scores.push(Math.max(0, Math.min(1, result)));
  }
  return scores;
}
