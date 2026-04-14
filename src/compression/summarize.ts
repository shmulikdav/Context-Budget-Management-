/**
 * LLM-based summarization. One call compresses the input text down to
 * a target token count.
 *
 * If the LLM returns something longer than the target, we fall back to
 * truncate-after-summarize to enforce the cap.
 */

import { countTokens } from '../tokenizer';
import type { ProviderConfig } from '../types';
import { truncateToTokens } from './truncate';

async function loadAnthropic(): Promise<any> {
  try {
    // eslint-disable-next-line @typescript-eslint/no-var-requires
    const mod = require('@anthropic-ai/sdk');
    return mod.default ?? mod.Anthropic ?? mod;
  } catch {
    throw new Error(
      "context-budget: to use summarize compression with Anthropic, install '@anthropic-ai/sdk' (npm install @anthropic-ai/sdk).",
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
      "context-budget: to use summarize compression with OpenAI, install 'openai' (npm install openai).",
    );
  }
}

export interface SummarizeResult {
  text: string;
  tokens: number;
  llmCallsUsed: number;
}

export async function summarizeToTokens(
  text: string,
  targetTokens: number,
  model: string,
  providers?: ProviderConfig,
): Promise<SummarizeResult> {
  if (!text) {
    return { text: '', tokens: 0, llmCallsUsed: 0 };
  }

  const prompt = `Summarize the following in under ${targetTokens} tokens. Preserve key facts, decisions, names, dates, and any information the user may reference later. Output the summary directly without preamble.

---
${text}
---`;

  const provider = providers?.llm ?? 'anthropic';
  let summary = '';

  if (provider === 'anthropic') {
    const Anthropic = await loadAnthropic();
    const client = new Anthropic();
    const llmModel = providers?.llmModel ?? 'claude-sonnet-4-20250514';
    const response = await client.messages.create({
      model: llmModel,
      max_tokens: Math.max(targetTokens * 2, 256),
      messages: [{ role: 'user', content: prompt }],
    });
    const firstBlock = response.content?.[0];
    summary = firstBlock?.text ?? '';
  } else {
    const OpenAI = await loadOpenAI();
    const client = new OpenAI();
    const llmModel = providers?.llmModel ?? 'gpt-4o-mini';
    const response = await client.chat.completions.create({
      model: llmModel,
      messages: [{ role: 'user', content: prompt }],
      max_tokens: Math.max(targetTokens * 2, 256),
    });
    summary = response.choices?.[0]?.message?.content ?? '';
  }

  let tokens = countTokens(summary, model);
  if (tokens > targetTokens) {
    // Enforce the cap even if the LLM over-produced
    const truncated = truncateToTokens(summary, targetTokens, model);
    return {
      text: truncated.text,
      tokens: truncated.tokens,
      llmCallsUsed: 1,
    };
  }
  return { text: summary, tokens, llmCallsUsed: 1 };
}
