/**
 * Anthropic token counting.
 *
 * NOTE: Claude's true tokenizer is only available via a network API call
 * (client.messages.countTokens), which would mean one round-trip per item
 * being counted — unworkable for a pack() that counts dozens of chunks.
 *
 * We approximate using tiktoken's o200k_base encoding, which empirically
 * falls within ~5-10% of Claude's real count. Most libraries (LangChain,
 * LlamaIndex) do the same thing.
 */

import { get_encoding, type Tiktoken } from 'tiktoken';

let encoder: Tiktoken | null = null;

function getEncoder(): Tiktoken {
  if (!encoder) {
    encoder = get_encoding('o200k_base');
  }
  return encoder;
}

export function countAnthropic(text: string, _model: string): number {
  if (!text) return 0;
  return getEncoder().encode(text).length;
}
