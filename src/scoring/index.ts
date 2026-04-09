/**
 * Scoring dispatch. Picks the right strategy and attaches scores to items.
 *
 * Returns the number of LLM/embedding calls used (0 for keyword/custom,
 * 1 for embedding, 1 for llm-judge) so the decision log can account for
 * the cost of budget management.
 */

import type {
  CustomScoringConfig,
  ProviderConfig,
  RetrievedItem,
  ScoringStrategy,
} from '../types';
import { customScoreBatch } from './custom';
import { embeddingScoreBatch } from './embedding';
import { keywordScoreBatch } from './keyword';
import { llmJudgeScoreBatch } from './llm-judge';

export interface ScoreResult {
  llmCallsUsed: number;
}

function isCustom(
  s: ScoringStrategy | undefined,
): s is CustomScoringConfig {
  return !!s && typeof s === 'object' && s.type === 'custom';
}

export async function scoreItems(
  items: RetrievedItem[],
  query: string,
  strategy: ScoringStrategy | undefined,
  providers?: ProviderConfig,
): Promise<ScoreResult> {
  if (items.length === 0 || !strategy) return { llmCallsUsed: 0 };

  // Items that already have a score keep it. We only score items with
  // score === null or undefined.
  const needScoring = items.filter(
    (it) => it.score === null || it.score === undefined,
  );
  if (needScoring.length === 0) return { llmCallsUsed: 0 };

  const contents = needScoring.map((it) => it.content);
  let scores: number[] = [];
  let calls = 0;

  if (isCustom(strategy)) {
    scores = await customScoreBatch(contents, query, strategy);
  } else {
    switch (strategy) {
      case 'keyword':
        scores = keywordScoreBatch(contents, query);
        break;
      case 'embedding':
        scores = await embeddingScoreBatch(contents, query, providers);
        calls = 1;
        break;
      case 'llm-judge':
        scores = await llmJudgeScoreBatch(
          needScoring.map((it) => ({ id: it.id, content: it.content })),
          query,
          providers,
        );
        calls = 1;
        break;
      case 'custom':
        // `custom` as a string without a fn is a misconfiguration
        throw new Error(
          "context-budget: scoring: 'custom' requires a CustomScoringConfig object, not the string 'custom'.",
        );
      default:
        throw new Error(
          `context-budget: unknown scoring strategy: ${String(strategy)}`,
        );
    }
  }

  needScoring.forEach((it, i) => {
    it.score = scores[i] ?? 0;
  });

  return { llmCallsUsed: calls };
}

export { keywordScoreBatch, keywordScore } from './keyword';
