/**
 * LLM-as-judge relevance scoring.
 *
 * One structured-output call scores every chunk at once. The prompt asks
 * for a JSON array of { id, score, reason }.
 *
 * Supports either Anthropic or OpenAI as the judge. Picks whichever is
 * configured in providers.llm, defaulting to anthropic.
 */

import type { ProviderConfig } from '../types';

interface JudgeScore {
  id: string;
  score: number;
  reason?: string;
}

async function loadAnthropic(): Promise<any> {
  try {
    // eslint-disable-next-line @typescript-eslint/no-var-requires
    const mod = require('@anthropic-ai/sdk');
    return mod.default ?? mod.Anthropic ?? mod;
  } catch {
    throw new Error(
      "context-budget: to use llm-judge scoring with Anthropic, install '@anthropic-ai/sdk' (npm install @anthropic-ai/sdk).",
    );
  }
}

async function loadOpenAI(): Promise<any> {
  try {
    // eslint-disable-next-line @typescript-eslint/no-var-requires
    const mod = require('openai');
    return mod.default ?? mod.OpenAI ?? mod;
  } catch {
    throw new Error(
      "context-budget: to use llm-judge scoring with OpenAI, install 'openai' (npm install openai).",
    );
  }
}

function buildPrompt(chunks: { id: string; content: string }[], query: string): string {
  const list = chunks
    .map(
      (c, i) =>
        `[${i}] id=${c.id}\n${c.content.slice(0, 1500)}${c.content.length > 1500 ? '...' : ''}`,
    )
    .join('\n\n---\n\n');
  return `You are a relevance scorer. Score each chunk from 0.0 (irrelevant) to 1.0 (highly relevant) for how well it answers the query.

Query: ${query}

Chunks:
${list}

Respond with ONLY a JSON object of this shape (no prose, no markdown fences):
{"scores":[{"id":"<chunk id>","score":<0.0-1.0>,"reason":"<brief>"}, ...]}`;
}

function parseJudgeResponse(text: string, ids: string[]): Map<string, number> {
  const result = new Map<string, number>();
  // Strip possible markdown fences
  const cleaned = text.replace(/```json|```/g, '').trim();
  try {
    const parsed = JSON.parse(cleaned);
    const scores: JudgeScore[] = parsed.scores ?? [];
    for (const s of scores) {
      if (typeof s.id === 'string' && typeof s.score === 'number') {
        result.set(s.id, Math.max(0, Math.min(1, s.score)));
      }
    }
  } catch {
    // Fall through — every chunk gets 0 if parsing fails
  }
  // Fill missing ids with 0
  for (const id of ids) {
    if (!result.has(id)) result.set(id, 0);
  }
  return result;
}

export async function llmJudgeScoreBatch(
  chunks: { id: string; content: string }[],
  query: string,
  providers?: ProviderConfig,
): Promise<number[]> {
  if (chunks.length === 0) return [];

  const prompt = buildPrompt(chunks, query);
  const provider = providers?.llm ?? 'anthropic';
  let text = '';

  if (provider === 'anthropic') {
    const Anthropic = await loadAnthropic();
    const client = new Anthropic();
    const model = providers?.llmModel ?? 'claude-sonnet-4-20250514';
    const response = await client.messages.create({
      model,
      max_tokens: 1024,
      messages: [{ role: 'user', content: prompt }],
    });
    const firstBlock = response.content?.[0];
    text = firstBlock?.text ?? '';
  } else {
    const OpenAI = await loadOpenAI();
    const client = new OpenAI();
    const model = providers?.llmModel ?? 'gpt-4o-mini';
    const response = await client.chat.completions.create({
      model,
      messages: [{ role: 'user', content: prompt }],
      response_format: { type: 'json_object' },
    });
    text = response.choices?.[0]?.message?.content ?? '';
  }

  const scoreMap = parseJudgeResponse(
    text,
    chunks.map((c) => c.id),
  );
  return chunks.map((c) => scoreMap.get(c.id) ?? 0);
}
