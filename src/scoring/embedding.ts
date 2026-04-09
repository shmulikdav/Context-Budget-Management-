/**
 * Embedding-based relevance scoring.
 *
 * Strategy: one batched API call for the query + all chunks, then compute
 * cosine similarity of each chunk against the query. This is the key
 * property — no matter how many chunks, we make exactly one embedding call.
 *
 * The `openai` SDK is loaded lazily to keep it as a peer dep.
 */

import type { ProviderConfig } from '../types';

function cosineSimilarity(a: number[], b: number[]): number {
  if (a.length !== b.length) return 0;
  let dot = 0;
  let na = 0;
  let nb = 0;
  for (let i = 0; i < a.length; i++) {
    const av = a[i] as number;
    const bv = b[i] as number;
    dot += av * bv;
    na += av * av;
    nb += bv * bv;
  }
  const denom = Math.sqrt(na) * Math.sqrt(nb);
  return denom === 0 ? 0 : dot / denom;
}

async function loadOpenAI(): Promise<any> {
  try {
    // eslint-disable-next-line @typescript-eslint/no-var-requires
    const mod = require('openai');
    return mod.default ?? mod.OpenAI ?? mod;
  } catch {
    throw new Error(
      "context-budget: to use embedding scoring, install 'openai' as a dependency (npm install openai).",
    );
  }
}

export async function embeddingScoreBatch(
  chunks: string[],
  query: string,
  providers?: ProviderConfig,
): Promise<number[]> {
  if (chunks.length === 0) return [];

  const OpenAI = await loadOpenAI();
  const client = new OpenAI();
  const model = providers?.embeddingModel ?? 'text-embedding-3-small';

  const response = await client.embeddings.create({
    model,
    input: [query, ...chunks],
  });

  const vectors: number[][] = response.data.map((d: any) => d.embedding);
  const [queryVec, ...chunkVecs] = vectors;
  if (!queryVec) return chunks.map(() => 0);

  const raw = chunkVecs.map((v) => cosineSimilarity(queryVec, v));
  // Cosine similarity is already in [-1, 1]. Clamp to [0, 1] by mapping
  // negative values to 0 (treat anti-correlated as "not relevant").
  return raw.map((s) => (s < 0 ? 0 : s));
}
