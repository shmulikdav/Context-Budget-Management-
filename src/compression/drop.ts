/**
 * Drop compression: remove the lowest-scoring items until the slot fits
 * its budget. Items are assumed to already have scores attached (by the
 * scoring layer). Items without scores are treated as score 0.
 *
 * Returns the kept items (in original input order), the dropped items
 * (with reasons), and the total tokens used.
 */

import { countTokens } from '../tokenizer';
import type { RetrievedItem } from '../types';

export interface DropResult {
  kept: RetrievedItem[];
  dropped: Array<{ item: RetrievedItem; reason: string; tokens: number }>;
  finalTokens: number;
}

export function dropToTokens(
  items: RetrievedItem[],
  maxTokens: number,
  model: string,
  dropThreshold?: number,
): DropResult {
  if (items.length === 0) {
    return { kept: [], dropped: [], finalTokens: 0 };
  }

  // Ensure every item has a token count (compute once, cache on item).
  const withTokens = items.map((it) => ({
    item: it,
    tokens: it.tokens ?? countTokens(it.content, model),
    score: it.score ?? 0,
    originalIndex: items.indexOf(it),
  }));

  // Rank by score descending. Ties broken by original order (stable sort).
  const ranked = [...withTokens].sort((a, b) => {
    if (b.score !== a.score) return b.score - a.score;
    return a.originalIndex - b.originalIndex;
  });

  const keptIndices = new Set<number>();
  const dropped: DropResult['dropped'] = [];
  let used = 0;

  for (const entry of ranked) {
    // Drop items below the threshold regardless of budget
    if (
      dropThreshold !== undefined &&
      entry.score < dropThreshold
    ) {
      dropped.push({
        item: entry.item,
        tokens: entry.tokens,
        reason: `Relevance score ${entry.score.toFixed(2)} below threshold ${dropThreshold.toFixed(2)}.`,
      });
      continue;
    }
    if (used + entry.tokens <= maxTokens) {
      keptIndices.add(entry.originalIndex);
      used += entry.tokens;
      // Cache the token count back onto the item for downstream use
      entry.item.tokens = entry.tokens;
    } else {
      dropped.push({
        item: entry.item,
        tokens: entry.tokens,
        reason: `Relevance score ${entry.score.toFixed(2)}. Budget exhausted (${used}/${maxTokens} tokens used).`,
      });
    }
  }

  const kept = withTokens
    .filter((e) => keptIndices.has(e.originalIndex))
    .map((e) => e.item);

  return { kept, dropped, finalTokens: used };
}

/**
 * Drop oldest history messages first (FIFO) until the slot fits its budget.
 */
export function dropHistoryToTokens<
  T extends { content: string; tokens?: number },
>(messages: T[], maxTokens: number, model: string): {
  kept: T[];
  dropped: T[];
  finalTokens: number;
} {
  if (messages.length === 0) {
    return { kept: [], dropped: [], finalTokens: 0 };
  }

  const withTokens = messages.map((m) => ({
    ...m,
    tokens: m.tokens ?? countTokens(m.content, model),
  }));

  // Walk from newest to oldest, keeping as many as fit
  const reversed = [...withTokens].reverse();
  const keptRev: typeof withTokens = [];
  const droppedList: T[] = [];
  let used = 0;

  for (const m of reversed) {
    if (used + m.tokens <= maxTokens) {
      keptRev.push(m);
      used += m.tokens;
    } else {
      droppedList.push(m as unknown as T);
    }
  }

  return {
    kept: keptRev.reverse() as unknown as T[],
    dropped: droppedList,
    finalTokens: used,
  };
}
