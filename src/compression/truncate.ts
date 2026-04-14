/**
 * Smart truncation: cut at sentence boundaries, never mid-sentence.
 *
 * If the whole text already fits, return it unchanged. Otherwise accumulate
 * sentences until adding the next one would exceed the cap. If no full
 * sentence fits, fall back to word-level truncation.
 */

import { countTokens } from '../tokenizer';

const SUFFIX = ' [truncated]';

function splitSentences(text: string): string[] {
  // Keep the terminator with each sentence by using a lookbehind split.
  const parts = text.split(/(?<=[.!?])\s+/);
  return parts.filter((p) => p.length > 0);
}

export function truncateToTokens(
  text: string,
  maxTokens: number,
  model: string,
): { text: string; tokens: number; wasTruncated: boolean } {
  if (!text) return { text: '', tokens: 0, wasTruncated: false };

  const currentTokens = countTokens(text, model);
  if (currentTokens <= maxTokens) {
    return { text, tokens: currentTokens, wasTruncated: false };
  }

  const suffixTokens = countTokens(SUFFIX, model);
  const targetTokens = Math.max(0, maxTokens - suffixTokens);

  // Try sentence-level first
  const sentences = splitSentences(text);
  const kept: string[] = [];
  let usedTokens = 0;
  for (const sentence of sentences) {
    const sepTokens = kept.length > 0 ? 1 : 0; // approximate space between sentences
    const sTokens = countTokens(sentence, model) + sepTokens;
    if (usedTokens + sTokens > targetTokens) break;
    kept.push(sentence);
    usedTokens += sTokens;
  }

  if (kept.length > 0) {
    const result = kept.join(' ') + SUFFIX;
    return {
      text: result,
      tokens: countTokens(result, model),
      wasTruncated: true,
    };
  }

  // Fall back to word-level truncation — no sentence fits
  const words = text.split(/\s+/);
  const keptWords: string[] = [];
  let wordTokens = 0;
  for (const word of words) {
    const wTokens = countTokens(word + ' ', model);
    if (wordTokens + wTokens > targetTokens) break;
    keptWords.push(word);
    wordTokens += wTokens;
  }

  const result = keptWords.join(' ') + SUFFIX;
  return {
    text: result,
    tokens: countTokens(result, model),
    wasTruncated: true,
  };
}
