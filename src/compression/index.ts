/**
 * Compression dispatch — re-exports the individual strategies so the
 * budget engine can import them directly, and nothing else.
 */

export { truncateToTokens } from './truncate';
export { dropToTokens, dropHistoryToTokens } from './drop';
export { summarizeToTokens } from './summarize';
export type { DropResult } from './drop';
export type { SummarizeResult } from './summarize';
