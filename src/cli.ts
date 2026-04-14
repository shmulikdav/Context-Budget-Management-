#!/usr/bin/env node
/**
 * context-budget CLI.
 *
 * Subcommands:
 *   analyze   — token breakdown of a prompt file
 *   simulate  — dry-run pack() from a JSON context file
 *   count     — token count of a string
 *   plan      — interactive budget planner
 */

import * as fs from 'fs';
import * as path from 'path';
import * as readline from 'readline';
import { Command } from 'commander';
import Table from 'cli-table3';
import { ContextBudget } from './budget';
import { countTokens } from './tokenizer';
import type { PackInput } from './types';

const program = new Command();

program
  .name('context-budget')
  .description('Intelligent context window management for LLM applications')
  .version('0.1.0');

// ---------------------------------------------------------------------------
// analyze
// ---------------------------------------------------------------------------

program
  .command('analyze')
  .description('Analyze a prompt file and show token breakdown')
  .requiredOption('-f, --file <path>', 'path to the prompt file')
  .option('-m, --model <model>', 'model id for token counting', 'gpt-4o')
  .option('-b, --budget <number>', 'token budget to compare against', '200000')
  .action((opts: { file: string; model: string; budget: string }) => {
    const filePath = path.resolve(opts.file);
    if (!fs.existsSync(filePath)) {
      console.error(`context-budget: file not found: ${filePath}`);
      process.exit(1);
    }
    const text = fs.readFileSync(filePath, 'utf8');
    const totalBudget = parseInt(opts.budget, 10);

    const sections = detectSections(text);
    const table = new Table({
      head: ['Section', 'Tokens', 'Bar', '% of budget'],
      colWidths: [22, 12, 14, 14],
    });

    let total = 0;
    for (const [name, body] of sections) {
      const tokens = countTokens(body, opts.model);
      total += tokens;
      const pct = (tokens / totalBudget) * 100;
      table.push([
        name,
        tokens.toLocaleString(),
        bar(pct, 10),
        `${pct.toFixed(1)}%`,
      ]);
    }

    console.log(`context-budget analyze — ${path.basename(filePath)}`);
    console.log('────────────────────────────────────');
    console.log(`Model:   ${opts.model}`);
    console.log(`Budget:  ${totalBudget.toLocaleString()} tokens available`);
    console.log('');
    console.log('Detected sections:');
    console.log(table.toString());
    console.log('');
    const totalPct = (total / totalBudget) * 100;
    console.log(
      `Total used: ${total.toLocaleString()} tokens (${totalPct.toFixed(1)}% of budget)`,
    );
  });

// ---------------------------------------------------------------------------
// simulate
// ---------------------------------------------------------------------------

program
  .command('simulate')
  .description('Dry-run pack() from a JSON context file (no LLM calls)')
  .requiredOption('-f, --file <path>', 'path to JSON context file')
  .option('-b, --budget <number>', 'total token budget', '8000')
  .option('-m, --model <model>', 'model id', 'gpt-4o')
  .action(async (opts: { file: string; budget: string; model: string }) => {
    const filePath = path.resolve(opts.file);
    if (!fs.existsSync(filePath)) {
      console.error(`context-budget: file not found: ${filePath}`);
      process.exit(1);
    }
    const input: PackInput = JSON.parse(fs.readFileSync(filePath, 'utf8'));
    const totalTokens = parseInt(opts.budget, 10);

    const budget = new ContextBudget({
      model: opts.model,
      totalTokens,
      reserveTokens: Math.floor(totalTokens * 0.1),
      slots: [
        { name: 'system', priority: 1, maxTokens: Math.floor(totalTokens * 0.25), compression: 'none' },
        { name: 'query', priority: 2, maxTokens: Math.floor(totalTokens * 0.1), compression: 'truncate' },
        { name: 'retrieved', priority: 3, maxTokens: Math.floor(totalTokens * 0.5), compression: 'drop', scoring: 'keyword' },
        { name: 'history', priority: 4, maxTokens: Math.floor(totalTokens * 0.15), compression: 'drop' },
      ],
    });

    await budget.simulate(input);
    console.log(budget.explain());
  });

// ---------------------------------------------------------------------------
// count
// ---------------------------------------------------------------------------

program
  .command('count <text>')
  .description('Print the token count of a string')
  .option('-m, --model <model>', 'model id', 'gpt-4o')
  .action((text: string, opts: { model: string }) => {
    const n = countTokens(text, opts.model);
    console.log(`${n} tokens  (model: ${opts.model})`);
  });

// ---------------------------------------------------------------------------
// plan — interactive
// ---------------------------------------------------------------------------

program
  .command('plan')
  .description('Interactive budget planner')
  .action(async () => {
    const rl = readline.createInterface({
      input: process.stdin,
      output: process.stdout,
    });

    const ask = (q: string) =>
      new Promise<string>((resolve) => rl.question(q, resolve));

    console.log('context-budget interactive budget planner');
    console.log('─────────────────────────────────────────');
    const model = (await ask('Model [gpt-4o]: ')) || 'gpt-4o';
    const totalStr = (await ask('Total token budget [8000]: ')) || '8000';
    const total = parseInt(totalStr, 10);
    const reserveStr =
      (await ask('Reserve tokens for output [1000]: ')) || '1000';
    const reserve = parseInt(reserveStr, 10);
    const systemStr =
      (await ask('System slot maxTokens [2000]: ')) || '2000';
    const retrievedStr =
      (await ask('Retrieved slot maxTokens [4000]: ')) || '4000';
    const historyStr =
      (await ask('History slot maxTokens [500]: ')) || '500';

    rl.close();

    const slots = [
      { name: 'system', max: parseInt(systemStr, 10) },
      { name: 'query', max: 500 },
      { name: 'retrieved', max: parseInt(retrievedStr, 10) },
      { name: 'history', max: parseInt(historyStr, 10) },
    ];

    const available = total - reserve;
    const sum = slots.reduce((a, s) => a + s.max, 0);

    console.log('');
    console.log(`Model:           ${model}`);
    console.log(`Total tokens:    ${total}`);
    console.log(`Reserved output: ${reserve}`);
    console.log(`Available:       ${available}`);
    console.log('');

    const table = new Table({
      head: ['Slot', 'maxTokens', '% of available'],
      colWidths: [16, 14, 18],
    });
    for (const s of slots) {
      table.push([
        s.name,
        s.max.toLocaleString(),
        `${((s.max / available) * 100).toFixed(1)}%`,
      ]);
    }
    table.push([
      'TOTAL',
      sum.toLocaleString(),
      `${((sum / available) * 100).toFixed(1)}%`,
    ]);
    console.log(table.toString());

    if (sum > available) {
      console.log('');
      console.log(
        `Note: slot maxTokens sum (${sum}) exceeds available (${available}). That's OK — context-budget will allocate in priority order and compress overflows.`,
      );
    }
  });

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

function bar(percent: number, width: number): string {
  const filled = Math.min(width, Math.round((percent / 20) * width));
  return '█'.repeat(filled) + '░'.repeat(width - filled);
}

function detectSections(text: string): Array<[string, string]> {
  // Split on markdown headers (# Section Name). If no headers found, return
  // the whole text as one "Prompt" section.
  const lines = text.split('\n');
  const sections: Array<[string, string[]]> = [];
  let current: [string, string[]] | null = null;

  for (const line of lines) {
    const match = line.match(/^#{1,3}\s+(.+)$/);
    if (match) {
      if (current) sections.push(current);
      current = [(match[1] ?? 'Section').trim(), []];
    } else if (current) {
      current[1].push(line);
    } else {
      current = ['Prompt', [line]];
    }
  }
  if (current) sections.push(current);

  return sections.map(([name, body]) => [name, body.join('\n')]);
}

program.parseAsync(process.argv).catch((err) => {
  console.error(err);
  process.exit(1);
});
