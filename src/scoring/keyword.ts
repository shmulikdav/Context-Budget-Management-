/**
 * BM25-style keyword relevance scoring.
 *
 * No API calls — pure local. Used as the default for dev, simulate mode,
 * and any pipeline that doesn't want to spend tokens on scoring.
 *
 * Scores are normalized to [0, 1] by dividing by the top raw BM25 score
 * in the corpus. This keeps them comparable to embedding/LLM-judge scores.
 */

const STOPWORDS = new Set([
  'a', 'an', 'and', 'are', 'as', 'at', 'be', 'by', 'for', 'from', 'has',
  'have', 'he', 'i', 'in', 'is', 'it', 'its', 'of', 'on', 'or', 'that',
  'the', 'this', 'to', 'was', 'were', 'will', 'with', 'you', 'your', 'my',
  'we', 'they', 'them', 'their', 'what', 'which', 'who', 'when', 'where',
  'why', 'how', 'not', 'no', 'but', 'if', 'so', 'do', 'does', 'did',
]);

export function tokenize(text: string): string[] {
  return text
    .toLowerCase()
    .split(/[^a-z0-9]+/)
    .filter((t) => t.length > 1 && !STOPWORDS.has(t));
}

interface BM25State {
  docTerms: string[][];
  docLengths: number[];
  avgDocLength: number;
  idf: Map<string, number>;
}

function buildBM25State(corpus: string[]): BM25State {
  const docTerms = corpus.map(tokenize);
  const docLengths = docTerms.map((d) => d.length);
  const avgDocLength =
    docLengths.length > 0
      ? docLengths.reduce((a, b) => a + b, 0) / docLengths.length
      : 0;

  // Compute IDF for every unique term in the corpus
  const docFreq = new Map<string, number>();
  for (const terms of docTerms) {
    const seen = new Set(terms);
    for (const term of seen) {
      docFreq.set(term, (docFreq.get(term) ?? 0) + 1);
    }
  }

  const N = corpus.length;
  const idf = new Map<string, number>();
  for (const [term, df] of docFreq) {
    // Okapi BM25 IDF with +1 smoothing to keep it non-negative
    const value = Math.log(1 + (N - df + 0.5) / (df + 0.5));
    idf.set(term, value);
  }

  return { docTerms, docLengths, avgDocLength, idf };
}

function bm25Score(
  queryTerms: string[],
  docIndex: number,
  state: BM25State,
  k1 = 1.5,
  b = 0.75,
): number {
  const doc = state.docTerms[docIndex];
  if (!doc || doc.length === 0) return 0;
  const docLen = state.docLengths[docIndex];
  if (docLen === undefined) return 0;

  // Term frequency in this doc
  const tf = new Map<string, number>();
  for (const term of doc) {
    tf.set(term, (tf.get(term) ?? 0) + 1);
  }

  let score = 0;
  for (const q of queryTerms) {
    const idf = state.idf.get(q);
    if (idf === undefined) continue;
    const f = tf.get(q) ?? 0;
    if (f === 0) continue;
    const numerator = f * (k1 + 1);
    const denominator =
      f + k1 * (1 - b + (b * docLen) / (state.avgDocLength || 1));
    score += idf * (numerator / denominator);
  }
  return score;
}

/**
 * Score a batch of chunks against a single query. Returns scores in the
 * same order as the input chunks. Values are normalized to [0, 1].
 */
export function keywordScoreBatch(chunks: string[], query: string): number[] {
  if (chunks.length === 0) return [];
  const state = buildBM25State(chunks);
  const queryTerms = tokenize(query);
  if (queryTerms.length === 0) {
    return chunks.map(() => 0);
  }

  const raw = chunks.map((_, i) => bm25Score(queryTerms, i, state));
  const max = Math.max(...raw, 1e-9);
  return raw.map((s) => (s > 0 ? s / max : 0));
}

/**
 * Convenience for scoring a single chunk. Note: BM25 requires a corpus
 * to compute IDF meaningfully — scoring one chunk in isolation gives
 * degenerate results. Prefer the batch API.
 */
export function keywordScore(chunk: string, query: string): number {
  const scores = keywordScoreBatch([chunk], query);
  return scores[0] ?? 0;
}
