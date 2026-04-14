/**
 * Tokenizer router. Dispatches to provider-specific implementations based
 * on model id.
 */

import { countAnthropic } from './anthropic';
import { countOpenAI } from './openai';

export function countTokens(text: string, model: string): number {
  if (!text) return 0;
  const m = model.toLowerCase();
  if (m.startsWith('claude')) {
    return countAnthropic(text, model);
  }
  if (
    m.startsWith('gpt') ||
    m.startsWith('o1') ||
    m.startsWith('o3') ||
    m.startsWith('o4')
  ) {
    return countOpenAI(text, model);
  }
  // Unknown model — fall back to tiktoken o200k_base via anthropic counter
  // (which is also tiktoken-based). This is documented as a best-effort path.
  return countAnthropic(text, model);
}

export function countBatch(texts: string[], model: string): number[] {
  return texts.map((t) => countTokens(t, model));
}

export { countOpenAI } from './openai';
export { countAnthropic } from './anthropic';
