/**
 * Shared type definitions for context-budget.
 *
 * The public API surface lives here. Change carefully — callers depend on
 * these shapes.
 */

// ---------------------------------------------------------------------------
// Strategies
// ---------------------------------------------------------------------------

export type CompressionType = 'none' | 'truncate' | 'summarize' | 'drop';

export type ScoringType = 'keyword' | 'embedding' | 'llm-judge' | 'custom';

export interface CustomScoringConfig {
  type: 'custom';
  fn: (chunk: string, query: string) => Promise<number> | number;
}

export type ScoringStrategy = ScoringType | CustomScoringConfig;

// ---------------------------------------------------------------------------
// Slot + budget config
// ---------------------------------------------------------------------------

export interface SlotConfig {
  /** Unique slot identifier. Conventional names: system, query, retrieved, history, scratch. */
  name: string;
  /** 1 = highest priority. Lower numbers are allocated first. */
  priority: number;
  /** Max tokens this slot may consume. */
  maxTokens: number;
  /** What to do when the slot's content overflows maxTokens. */
  compression: CompressionType;
  /** Target token count when compression runs (defaults to maxTokens). */
  compressionTarget?: number;
  /** Relevance scoring strategy (only meaningful for slots with multiple items like `retrieved`). */
  scoring?: ScoringStrategy;
  /** Drop items whose relevance score falls below this threshold. */
  dropThreshold?: number;
}

export interface ProviderConfig {
  /** LLM provider used for summarization + llm-judge scoring. */
  llm?: 'anthropic' | 'openai';
  /** Embedding provider used for embedding-based relevance scoring. */
  embedding?: 'openai';
  /** Override the model used for LLM-backed operations. */
  llmModel?: string;
  /** Override the embedding model. */
  embeddingModel?: string;
}

export interface ContextBudgetConfig {
  /** Model id used for token counting (e.g. 'gpt-4o', 'claude-sonnet-4-20250514'). */
  model: string;
  /** Hard total token budget. */
  totalTokens: number;
  /** Tokens held back for the model's output. Never used for input. */
  reserveTokens?: number;
  /** Slot definitions. */
  slots: SlotConfig[];
  /** Provider configuration for LLM/embedding-backed operations. */
  providers?: ProviderConfig;
}

// ---------------------------------------------------------------------------
// Pack input/output
// ---------------------------------------------------------------------------

export interface RetrievedItem {
  id: string;
  content: string;
  /** Pre-computed score. If null/undefined, context-budget will compute one. */
  score?: number | null;
  /** Pre-computed token count. If undefined, context-budget counts it. */
  tokens?: number;
}

export type MessageRole = 'user' | 'assistant' | 'system';

export interface HistoryMessage {
  role: MessageRole;
  content: string;
  tokens?: number;
}

export interface PackInput {
  system?: string;
  query?: string;
  retrieved?: RetrievedItem[];
  history?: HistoryMessage[];
  scratch?: string;
}

export interface Message {
  role: MessageRole;
  content: string;
}

export interface PackContext {
  system: string;
  messages: Message[];
}

// ---------------------------------------------------------------------------
// Decision log + stats
// ---------------------------------------------------------------------------

export type DecisionAction =
  | 'included'
  | 'dropped'
  | 'compressed'
  | 'truncated';

export interface Decision {
  slot: string;
  action: DecisionAction;
  itemId?: string;
  reason: string;
  tokensBefore?: number;
  tokensAfter: number;
  relevanceScore?: number;
}

export interface SlotStats {
  allocated: number;
  used: number;
  itemsIncluded: number;
  itemsDropped: number;
  wasCompressed: boolean;
}

export interface BudgetStats {
  totalTokensUsed: number;
  totalBudget: number;
  utilizationPercent: number;
  slotBreakdown: Record<string, SlotStats>;
}

export interface DecisionLog {
  timestamp: string;
  model: string;
  totalTokensUsed: number;
  decisions: Decision[];
  stats: BudgetStats;
  /** Number of LLM/embedding calls used for scoring + compression. */
  llmCallsUsed: number;
}

export interface PackResult {
  context: PackContext;
  log: DecisionLog;
  stats: BudgetStats;
}

// ---------------------------------------------------------------------------
// Internal types (exported for tests)
// ---------------------------------------------------------------------------

export interface SimulateOptions {
  /** Force keyword scoring and skip all LLM-backed compression. */
  fastMode?: boolean;
}
