/**
 * context-budget — Intelligent context window management for LLM apps.
 *
 * @see README.md
 */

export { ContextBudget } from './budget';
export { countTokens, countBatch } from './tokenizer';
export { keywordScore, keywordScoreBatch } from './scoring';
export { formatExplanation } from './explainer';
export type {
  BudgetStats,
  CompressionType,
  ContextBudgetConfig,
  CustomScoringConfig,
  Decision,
  DecisionAction,
  DecisionLog,
  HistoryMessage,
  Message,
  MessageRole,
  PackContext,
  PackInput,
  PackResult,
  ProviderConfig,
  RetrievedItem,
  ScoringStrategy,
  ScoringType,
  SimulateOptions,
  SlotConfig,
  SlotStats,
} from './types';
