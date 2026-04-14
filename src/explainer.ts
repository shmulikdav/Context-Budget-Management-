/**
 * Human-readable explanation of a pack() result.
 *
 * Renders the ASCII table from PRD §7.5. Deliberately avoids cli-table3
 * here so the output is importable from the library without pulling in
 * CLI-only deps at runtime.
 */

import type { DecisionLog, SlotStats } from './types';

const BAR_WIDTH = 10;

function bar(used: number, allocated: number): string {
  if (allocated <= 0) return '░'.repeat(BAR_WIDTH);
  const filled = Math.min(
    BAR_WIDTH,
    Math.round((used / allocated) * BAR_WIDTH),
  );
  return '█'.repeat(filled) + '░'.repeat(BAR_WIDTH - filled);
}

function formatNumber(n: number): string {
  return n.toLocaleString('en-US');
}

function slotLine(name: string, stats: SlotStats, extra: string): string {
  const paddedName = name.padEnd(10);
  const b = bar(stats.used, stats.allocated);
  const usage = `${formatNumber(stats.used).padStart(6)} / ${formatNumber(
    stats.allocated,
  )}`;
  return `  ${paddedName}${b}  ${usage.padEnd(14)}  ${extra}`;
}

function summarizeSlotDecisions(
  slotName: string,
  log: DecisionLog,
): { primary: string; secondary: string[] } {
  const slotDecisions = log.decisions.filter((d) => d.slot === slotName);
  const stats = log.stats.slotBreakdown[slotName];
  const secondary: string[] = [];

  const compressed = slotDecisions.find((d) => d.action === 'compressed');
  const truncated = slotDecisions.find((d) => d.action === 'truncated');

  let primary = '';
  if (compressed) {
    primary = 'compressed';
  } else if (truncated) {
    primary = 'truncated';
  } else if (stats && stats.itemsDropped > 0 && stats.itemsIncluded > 0) {
    primary = `${stats.itemsIncluded} of ${stats.itemsIncluded + stats.itemsDropped} included`;
  } else if (stats && stats.itemsDropped > 0) {
    primary = `all ${stats.itemsDropped} dropped`;
  } else {
    primary = 'included as-is';
  }

  // Add per-item drop details (only meaningful for retrieved slots with
  // individual item decisions)
  const itemDrops = slotDecisions.filter(
    (d) => d.action === 'dropped' && d.itemId,
  );
  for (const d of itemDrops) {
    const score =
      d.relevanceScore !== undefined
        ? ` (score: ${d.relevanceScore.toFixed(2)})`
        : '';
    secondary.push(`${d.itemId} dropped${score}`);
  }

  return { primary, secondary };
}

export function formatExplanation(log: DecisionLog): string {
  const lines: string[] = [];
  lines.push('context-budget allocation — last pack()');
  lines.push('────────────────────────────────────────────');
  lines.push(`Total budget:    ${formatNumber(log.stats.totalBudget)} tokens`);
  lines.push(
    `Used:            ${formatNumber(log.stats.totalTokensUsed)} tokens (${log.stats.utilizationPercent}%)`,
  );
  lines.push('');
  lines.push('Slot breakdown:');

  for (const [name, stats] of Object.entries(log.stats.slotBreakdown)) {
    const { primary, secondary } = summarizeSlotDecisions(name, log);
    lines.push(slotLine(name, stats, primary));
    for (const s of secondary) {
      lines.push(`  ${' '.repeat(10)}${' '.repeat(BAR_WIDTH + 2)}${' '.repeat(16)}${s}`);
    }
  }

  lines.push('');
  lines.push(`Decisions made: ${log.decisions.length}`);
  lines.push(
    `LLM/embedding calls used for scoring/compression: ${log.llmCallsUsed}`,
  );

  return lines.join('\n');
}
