/**
 * Core budget allocation engine.
 *
 * The ContextBudget class is the main public API. Call pack() with your raw
 * context and get back an optimized context + a decision log explaining
 * every allocation choice.
 *
 * See /root/.claude/plans/concurrent-hatching-firefly.md for the
 * allocation algorithm.
 */

import {
  dropHistoryToTokens,
  dropToTokens,
  summarizeToTokens,
  truncateToTokens,
} from './compression';
import { formatExplanation } from './explainer';
import { scoreItems } from './scoring';
import { countTokens } from './tokenizer';
import type {
  BudgetStats,
  ContextBudgetConfig,
  Decision,
  DecisionLog,
  HistoryMessage,
  Message,
  PackContext,
  PackInput,
  PackResult,
  RetrievedItem,
  SimulateOptions,
  SlotConfig,
  SlotStats,
} from './types';

interface SlotWorkingState {
  config: SlotConfig;
  // What we resolved for this slot after compression/scoring
  resolvedText?: string;
  resolvedRetrieved?: RetrievedItem[];
  resolvedHistory?: HistoryMessage[];
  tokens: number;
  stats: SlotStats;
  decisions: Decision[];
}

export class ContextBudget {
  private readonly config: ContextBudgetConfig;
  private lastLog?: DecisionLog;

  constructor(config: ContextBudgetConfig) {
    this.validate(config);
    this.config = {
      reserveTokens: 0,
      ...config,
    };
  }

  private validate(config: ContextBudgetConfig): void {
    if (!config.model) {
      throw new Error('context-budget: config.model is required.');
    }
    if (!config.totalTokens || config.totalTokens <= 0) {
      throw new Error('context-budget: config.totalTokens must be > 0.');
    }
    if (!Array.isArray(config.slots) || config.slots.length === 0) {
      throw new Error('context-budget: config.slots must be a non-empty array.');
    }

    const names = new Set<string>();
    for (const slot of config.slots) {
      if (!slot.name) {
        throw new Error('context-budget: every slot must have a name.');
      }
      if (names.has(slot.name)) {
        throw new Error(
          `context-budget: duplicate slot name '${slot.name}'.`,
        );
      }
      names.add(slot.name);
      if (typeof slot.priority !== 'number') {
        throw new Error(
          `context-budget: slot '${slot.name}' is missing a numeric priority.`,
        );
      }
      if (!slot.maxTokens || slot.maxTokens <= 0) {
        throw new Error(
          `context-budget: slot '${slot.name}' must have maxTokens > 0.`,
        );
      }
      const validCompression = ['none', 'truncate', 'summarize', 'drop'];
      if (!validCompression.includes(slot.compression)) {
        throw new Error(
          `context-budget: slot '${slot.name}' has invalid compression '${slot.compression}'. Must be one of ${validCompression.join(', ')}.`,
        );
      }
    }
  }

  /**
   * Pack raw context into the budget. Returns an optimized context ready
   * to send to the LLM plus a full decision log.
   */
  async pack(input: PackInput): Promise<PackResult> {
    return this.runAllocation(input, { dryRun: false });
  }

  /**
   * Dry-run simulation — no LLM calls. Forces keyword scoring and
   * falls back to truncate/drop (never summarize).
   */
  async simulate(
    input: PackInput,
    _opts: SimulateOptions = {},
  ): Promise<PackResult> {
    return this.runAllocation(input, { dryRun: true });
  }

  /**
   * Re-rank and trim a raw array of RetrievedItems to fit within maxTokens.
   * Useful as a drop-in LangChain document transformer.
   */
  async rankAndTrim(
    docs: RetrievedItem[],
    query: string,
    opts: { maxTokens: number; scoring?: SlotConfig['scoring'] },
  ): Promise<RetrievedItem[]> {
    const scoring = opts.scoring ?? 'keyword';
    await scoreItems(docs, query, scoring, this.config.providers);
    const result = dropToTokens(docs, opts.maxTokens, this.config.model);
    return result.kept;
  }

  /**
   * Human-readable explanation of the most recent pack()/simulate() call.
   */
  explain(): string {
    if (!this.lastLog) {
      return 'context-budget: no pack() or simulate() call yet.';
    }
    return formatExplanation(this.lastLog);
  }

  // -------------------------------------------------------------------------
  // Core allocation
  // -------------------------------------------------------------------------

  private async runAllocation(
    input: PackInput,
    ctx: { dryRun: boolean },
  ): Promise<PackResult> {
    const { model, totalTokens, reserveTokens = 0, slots, providers } =
      this.config;
    const available = totalTokens - reserveTokens;
    if (available <= 0) {
      throw new Error(
        `context-budget: reserveTokens (${reserveTokens}) >= totalTokens (${totalTokens}).`,
      );
    }

    // Process slots in priority order
    const orderedSlots = [...slots].sort((a, b) => a.priority - b.priority);

    const workingMap = new Map<string, SlotWorkingState>();
    for (const s of slots) {
      workingMap.set(s.name, {
        config: s,
        tokens: 0,
        stats: {
          allocated: 0,
          used: 0,
          itemsIncluded: 0,
          itemsDropped: 0,
          wasCompressed: false,
        },
        decisions: [],
      });
    }

    let remainingTotal = available;
    let llmCallsUsed = 0;

    // First pass: score any slot with retrieved items before allocation
    // runs. We have to do this up front because the `drop` compression
    // strategy needs scores to pick which items to keep.
    if (input.retrieved && input.retrieved.length > 0 && input.query) {
      for (const slot of orderedSlots) {
        if (slot.name === 'retrieved' && slot.scoring) {
          const strategy = ctx.dryRun
            ? 'keyword'
            : slot.scoring;
          const result = await scoreItems(
            input.retrieved,
            input.query,
            strategy,
            providers,
          );
          llmCallsUsed += result.llmCallsUsed;
          break;
        }
      }
    }

    // Second pass: allocate each slot in priority order
    for (const slot of orderedSlots) {
      const working = workingMap.get(slot.name);
      if (!working) continue;
      const slotCap = Math.max(0, Math.min(slot.maxTokens, remainingTotal));
      working.stats.allocated = slotCap;

      const result = await this.allocateSlot(
        slot,
        slotCap,
        input,
        ctx,
        working,
      );
      llmCallsUsed += result.llmCallsUsed;

      remainingTotal -= working.tokens;
      if (remainingTotal < 0) remainingTotal = 0;
    }

    // Assemble final context
    const context = this.assemble(workingMap);

    // Collect decisions and stats
    const allDecisions: Decision[] = [];
    const slotBreakdown: Record<string, SlotStats> = {};
    let totalUsed = 0;
    // Preserve declaration order in the stats output
    for (const slot of slots) {
      const working = workingMap.get(slot.name);
      if (!working) continue;
      allDecisions.push(...working.decisions);
      slotBreakdown[slot.name] = working.stats;
      totalUsed += working.tokens;
    }

    const stats: BudgetStats = {
      totalTokensUsed: totalUsed,
      totalBudget: available,
      utilizationPercent: Math.round((totalUsed / available) * 100),
      slotBreakdown,
    };

    const log: DecisionLog = {
      timestamp: new Date().toISOString(),
      model,
      totalTokensUsed: totalUsed,
      decisions: allDecisions,
      stats,
      llmCallsUsed,
    };

    this.lastLog = log;
    return { context, log, stats };
  }

  private async allocateSlot(
    slot: SlotConfig,
    cap: number,
    input: PackInput,
    ctx: { dryRun: boolean },
    working: SlotWorkingState,
  ): Promise<{ llmCallsUsed: number }> {
    // Identify the slot's input payload by convention
    if (slot.name === 'retrieved') {
      return this.allocateRetrievedSlot(
        slot,
        cap,
        input.retrieved ?? [],
        working,
      );
    }
    if (slot.name === 'history') {
      return this.allocateHistorySlot(
        slot,
        cap,
        input.history ?? [],
        working,
        ctx,
      );
    }

    // Everything else is a text slot.
    let text = '';
    if (slot.name === 'system') text = input.system ?? '';
    else if (slot.name === 'query') text = input.query ?? '';
    else if (slot.name === 'scratch') text = input.scratch ?? '';
    else {
      const maybe = (input as Record<string, unknown>)[slot.name];
      text = typeof maybe === 'string' ? maybe : '';
    }
    return this.allocateTextSlot(slot, cap, text, working, ctx);
  }

  private async allocateTextSlot(
    slot: SlotConfig,
    cap: number,
    text: string,
    working: SlotWorkingState,
    ctx: { dryRun: boolean },
  ): Promise<{ llmCallsUsed: number }> {
    const { model, providers } = this.config;
    if (!text) {
      working.tokens = 0;
      working.stats.used = 0;
      working.stats.itemsIncluded = 0;
      working.resolvedText = '';
      return { llmCallsUsed: 0 };
    }

    const tokens = countTokens(text, model);
    if (tokens <= cap) {
      working.tokens = tokens;
      working.stats.used = tokens;
      working.stats.itemsIncluded = 1;
      working.decisions.push({
        slot: slot.name,
        action: 'included',
        reason:
          slot.priority === 1
            ? `Protected slot (priority 1). Used ${tokens} tokens.`
            : `Fits within slot budget. Used ${tokens} tokens.`,
        tokensAfter: tokens,
      });
      working.resolvedText = text;
      return { llmCallsUsed: 0 };
    }

    // Overflow — apply compression
    if (slot.compression === 'none') {
      throw new Error(
        `context-budget: slot '${slot.name}' overflowed (${tokens} > ${cap} tokens) and compression is 'none'. Either increase the slot budget or allow compression.`,
      );
    }

    if (slot.compression === 'truncate' || slot.compression === 'drop') {
      // `drop` on a plain text slot is degenerate — fall back to truncate.
      const result = truncateToTokens(text, cap, model);
      working.tokens = result.tokens;
      working.stats.used = result.tokens;
      working.stats.itemsIncluded = 1;
      working.stats.wasCompressed = result.wasTruncated;
      working.decisions.push({
        slot: slot.name,
        action: 'truncated',
        reason: `Slot overflowed (${tokens} > ${cap} tokens). Truncated at sentence boundary.`,
        tokensBefore: tokens,
        tokensAfter: result.tokens,
      });
      working.resolvedText = result.text;
      return { llmCallsUsed: 0 };
    }

    // summarize
    const target = slot.compressionTarget ?? cap;
    if (ctx.dryRun) {
      const result = truncateToTokens(text, target, model);
      working.tokens = result.tokens;
      working.stats.used = result.tokens;
      working.stats.itemsIncluded = 1;
      working.stats.wasCompressed = true;
      working.decisions.push({
        slot: slot.name,
        action: 'compressed',
        reason: `[simulated] Would summarize from ${tokens} to ~${target} tokens. Used truncate as dry-run stand-in.`,
        tokensBefore: tokens,
        tokensAfter: result.tokens,
      });
      working.resolvedText = result.text;
      return { llmCallsUsed: 0 };
    }
    const result = await summarizeToTokens(text, target, model, providers);
    working.tokens = result.tokens;
    working.stats.used = result.tokens;
    working.stats.itemsIncluded = 1;
    working.stats.wasCompressed = true;
    working.decisions.push({
      slot: slot.name,
      action: 'compressed',
      reason: `Slot overflowed (${tokens} tokens). Summarized to ${result.tokens} tokens.`,
      tokensBefore: tokens,
      tokensAfter: result.tokens,
    });
    working.resolvedText = result.text;
    return { llmCallsUsed: result.llmCallsUsed };
  }

  private async allocateRetrievedSlot(
    slot: SlotConfig,
    cap: number,
    items: RetrievedItem[],
    working: SlotWorkingState,
  ): Promise<{ llmCallsUsed: number }> {
    const { model } = this.config;
    if (items.length === 0) {
      working.tokens = 0;
      working.stats.used = 0;
      working.resolvedRetrieved = [];
      return { llmCallsUsed: 0 };
    }

    // Scoring was already done in runAllocation's first pass.
    // Apply the drop strategy (the only strategy that makes sense for a
    // multi-item slot).
    if (slot.compression === 'drop' || slot.compression === 'truncate') {
      const result = dropToTokens(items, cap, model, slot.dropThreshold);
      working.tokens = result.finalTokens;
      working.stats.used = result.finalTokens;
      working.stats.itemsIncluded = result.kept.length;
      working.stats.itemsDropped = result.dropped.length;

      for (const k of result.kept) {
        working.decisions.push({
          slot: slot.name,
          action: 'included',
          itemId: k.id,
          reason: `Included. Relevance score ${(k.score ?? 0).toFixed(2)}.`,
          tokensAfter: k.tokens ?? 0,
          relevanceScore: k.score ?? undefined,
        });
      }
      for (const d of result.dropped) {
        working.decisions.push({
          slot: slot.name,
          action: 'dropped',
          itemId: d.item.id,
          reason: d.reason,
          tokensBefore: d.tokens,
          tokensAfter: 0,
          relevanceScore: d.item.score ?? undefined,
        });
      }
      working.resolvedRetrieved = result.kept;
      return { llmCallsUsed: 0 };
    }

    if (slot.compression === 'none') {
      // Include everything or throw
      const total = items.reduce(
        (acc, it) => acc + (it.tokens ?? countTokens(it.content, model)),
        0,
      );
      if (total > cap) {
        throw new Error(
          `context-budget: 'retrieved' slot overflowed (${total} > ${cap} tokens) and compression is 'none'.`,
        );
      }
      for (const it of items) {
        it.tokens = it.tokens ?? countTokens(it.content, model);
        working.decisions.push({
          slot: slot.name,
          action: 'included',
          itemId: it.id,
          reason: 'Included as-is (compression: none).',
          tokensAfter: it.tokens,
          relevanceScore: it.score ?? undefined,
        });
      }
      working.tokens = total;
      working.stats.used = total;
      working.stats.itemsIncluded = items.length;
      working.resolvedRetrieved = items;
      return { llmCallsUsed: 0 };
    }

    // summarize on retrieved: join + summarize as one blob
    // (leaving this path simple for V1 — most people use drop for retrieved)
    const joined = items.map((it) => it.content).join('\n\n');
    const joinedTokens = countTokens(joined, model);
    if (joinedTokens <= cap) {
      working.tokens = joinedTokens;
      working.stats.used = joinedTokens;
      working.stats.itemsIncluded = items.length;
      for (const it of items) {
        working.decisions.push({
          slot: slot.name,
          action: 'included',
          itemId: it.id,
          reason: 'Joined and included.',
          tokensAfter: it.tokens ?? countTokens(it.content, model),
          relevanceScore: it.score ?? undefined,
        });
      }
      working.resolvedRetrieved = items;
      return { llmCallsUsed: 0 };
    }

    const target = slot.compressionTarget ?? cap;
    const summary = await summarizeToTokens(
      joined,
      target,
      model,
      this.config.providers,
    );
    working.tokens = summary.tokens;
    working.stats.used = summary.tokens;
    working.stats.itemsIncluded = 1;
    working.stats.wasCompressed = true;
    working.decisions.push({
      slot: slot.name,
      action: 'compressed',
      reason: `Retrieved slot summarized from ${joinedTokens} to ${summary.tokens} tokens across ${items.length} items.`,
      tokensBefore: joinedTokens,
      tokensAfter: summary.tokens,
    });
    // Synthesize a single "summary" item
    working.resolvedRetrieved = [
      {
        id: 'summary',
        content: summary.text,
        tokens: summary.tokens,
      },
    ];
    return { llmCallsUsed: summary.llmCallsUsed };
  }

  private async allocateHistorySlot(
    slot: SlotConfig,
    cap: number,
    messages: HistoryMessage[],
    working: SlotWorkingState,
    ctx: { dryRun: boolean },
  ): Promise<{ llmCallsUsed: number }> {
    const { model, providers } = this.config;
    if (messages.length === 0) {
      working.tokens = 0;
      working.stats.used = 0;
      working.resolvedHistory = [];
      return { llmCallsUsed: 0 };
    }

    const totalTokens = messages.reduce(
      (acc, m) => acc + (m.tokens ?? countTokens(m.content, model)),
      0,
    );

    if (totalTokens <= cap) {
      working.tokens = totalTokens;
      working.stats.used = totalTokens;
      working.stats.itemsIncluded = messages.length;
      working.decisions.push({
        slot: slot.name,
        action: 'included',
        reason: `All ${messages.length} history turns fit. Used ${totalTokens} tokens.`,
        tokensAfter: totalTokens,
      });
      working.resolvedHistory = messages;
      return { llmCallsUsed: 0 };
    }

    if (slot.compression === 'summarize') {
      const target = slot.compressionTarget ?? cap;
      const joined = messages
        .map((m) => `${m.role}: ${m.content}`)
        .join('\n');
      if (ctx.dryRun) {
        const result = truncateToTokens(joined, target, model);
        working.tokens = result.tokens;
        working.stats.used = result.tokens;
        working.stats.itemsIncluded = 1;
        working.stats.itemsDropped = messages.length - 1;
        working.stats.wasCompressed = true;
        working.decisions.push({
          slot: slot.name,
          action: 'compressed',
          reason: `[simulated] Would summarize ${messages.length} turns from ${totalTokens} to ~${target} tokens.`,
          tokensBefore: totalTokens,
          tokensAfter: result.tokens,
        });
        working.resolvedHistory = [
          { role: 'system', content: `[History summary] ${result.text}` },
        ];
        return { llmCallsUsed: 0 };
      }
      const summary = await summarizeToTokens(
        joined,
        target,
        model,
        providers,
      );
      working.tokens = summary.tokens;
      working.stats.used = summary.tokens;
      working.stats.itemsIncluded = 1;
      working.stats.itemsDropped = messages.length - 1;
      working.stats.wasCompressed = true;
      working.decisions.push({
        slot: slot.name,
        action: 'compressed',
        reason: `History exceeded slot budget (${cap} tokens). Summarized ${messages.length} turns into ${summary.tokens} tokens.`,
        tokensBefore: totalTokens,
        tokensAfter: summary.tokens,
      });
      working.resolvedHistory = [
        { role: 'system', content: `[History summary] ${summary.text}` },
      ];
      return { llmCallsUsed: summary.llmCallsUsed };
    }

    if (slot.compression === 'drop' || slot.compression === 'truncate') {
      const result = dropHistoryToTokens(messages, cap, model);
      working.tokens = result.finalTokens;
      working.stats.used = result.finalTokens;
      working.stats.itemsIncluded = result.kept.length;
      working.stats.itemsDropped = result.dropped.length;
      working.decisions.push({
        slot: slot.name,
        action: 'dropped',
        reason: `History exceeded slot budget. Dropped ${result.dropped.length} oldest turns, kept ${result.kept.length} most recent.`,
        tokensBefore: totalTokens,
        tokensAfter: result.finalTokens,
      });
      working.resolvedHistory = result.kept;
      return { llmCallsUsed: 0 };
    }

    throw new Error(
      `context-budget: history slot overflowed and compression is 'none'.`,
    );
  }

  private assemble(
    workingMap: Map<string, SlotWorkingState>,
  ): PackContext {
    const messages: Message[] = [];

    const systemSlot = workingMap.get('system');
    const querySlot = workingMap.get('query');
    const retrievedSlot = workingMap.get('retrieved');
    const historySlot = workingMap.get('history');
    const scratchSlot = workingMap.get('scratch');

    // system text
    let systemText = systemSlot?.resolvedText ?? '';
    if (scratchSlot && scratchSlot.tokens > 0 && scratchSlot.resolvedText) {
      systemText = systemText
        ? `${systemText}\n\n[Scratchpad]\n${scratchSlot.resolvedText}`
        : `[Scratchpad]\n${scratchSlot.resolvedText}`;
    }

    // history turns (already in role-tagged format)
    if (historySlot?.resolvedHistory && historySlot.resolvedHistory.length > 0) {
      for (const h of historySlot.resolvedHistory) {
        messages.push({ role: h.role, content: h.content });
      }
    }

    // retrieved context as a single tagged user message
    if (
      retrievedSlot?.resolvedRetrieved &&
      retrievedSlot.resolvedRetrieved.length > 0
    ) {
      const body = retrievedSlot.resolvedRetrieved
        .map((it) => it.content)
        .join('\n\n---\n\n');
      messages.push({
        role: 'user',
        content: `[Retrieved context]\n${body}`,
      });
    }

    // current query as the final user message
    if (querySlot?.resolvedText) {
      messages.push({ role: 'user', content: querySlot.resolvedText });
    }

    return {
      system: systemText,
      messages,
    };
  }
}
