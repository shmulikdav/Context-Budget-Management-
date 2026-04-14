/**
 * OpenAI token counting via tiktoken.
 *
 * Picks an encoding based on the model id. Encoders are cached per process —
 * initialization is relatively expensive, so we want to do it once.
 */

import { get_encoding, type Tiktoken, type TiktokenEncoding } from 'tiktoken';

const encoderCache = new Map<TiktokenEncoding, Tiktoken>();

function encodingForModel(model: string): TiktokenEncoding {
  const m = model.toLowerCase();
  // gpt-4o, gpt-4o-mini, o1, o3 families use o200k_base
  if (
    m.startsWith('gpt-4o') ||
    m.startsWith('o1') ||
    m.startsWith('o3') ||
    m.startsWith('o4') ||
    m.startsWith('gpt-4.1') ||
    m.startsWith('gpt-5')
  ) {
    return 'o200k_base';
  }
  // gpt-4, gpt-3.5 families use cl100k_base
  if (m.startsWith('gpt-4') || m.startsWith('gpt-3.5')) {
    return 'cl100k_base';
  }
  // Default for unknown OpenAI models
  return 'o200k_base';
}

function getEncoder(encoding: TiktokenEncoding): Tiktoken {
  let enc = encoderCache.get(encoding);
  if (!enc) {
    enc = get_encoding(encoding);
    encoderCache.set(encoding, enc);
  }
  return enc;
}

export function countOpenAI(text: string, model: string): number {
  if (!text) return 0;
  const enc = getEncoder(encodingForModel(model));
  return enc.encode(text).length;
}
