#!/usr/bin/env node
// Tailor a LaTeX master CV to one job posting with a local open model.
//
//   node bin/cv-tailor.mjs --master examples/sample_master_cv.tex --job examples/job.json --out out/
//
// Needs Ollama running (ollama serve) and Tectonic or XeLaTeX on the PATH.
// Writes out/<name>.tex, out/<name>.pdf and out/report.json.
import { readFile, writeFile, mkdir } from 'node:fs/promises';
import path from 'node:path';
import { parseArgs } from 'node:util';
import { tailor, createRouter, askModel, compilePdf, JobError, PRIMARY, FALLBACK } from '../lib/tailor.mjs';

const { values } = parseArgs({
  options: {
    master: { type: 'string' }, job: { type: 'string' }, out: { type: 'string', default: 'out' },
    model: { type: 'string' }, fallback: { type: 'string' }, engine: { type: 'string' }, help: { type: 'boolean', short: 'h' }
  }
});
if (values.help || !values.master || !values.job) {
  console.log('Usage: node bin/cv-tailor.mjs --master cv.tex --job job.json|job.txt [--out out/] [--model qwen3:14b] [--fallback qwen3:4b-instruct-2507-q4_K_M|none] [--engine tectonic|xelatex]');
  process.exit(values.help ? 0 : 1);
}

const masterTex = await readFile(values.master, 'utf8');
const raw = await readFile(values.job, 'utf8');
// A .json job is an object with position, organization, description, ...; anything else is the posting text.
const job = values.job.endsWith('.json') ? JSON.parse(raw) : { position: path.basename(values.job), description: raw };
const fallback = values.fallback === 'none' ? '' : values.fallback || FALLBACK;
const router = createRouter({
  primary: values.model || PRIMARY, fallback,
  ask: (model, messages, schema, timeoutMs) => askModel(messages, schema, { model, timeoutMs })
});
const started = Date.now();
try {
  const result = await tailor(masterTex, job, { router, compile: (tex) => compilePdf(tex, values.engine ? { engine: values.engine } : {}) });
  await mkdir(values.out, { recursive: true });
  const base = result.attachment_name.replace(/\.pdf$/, '');
  await writeFile(path.join(values.out, base + '.tex'), result.tex);
  await writeFile(path.join(values.out, base + '.pdf'), result.pdf);
  await writeFile(path.join(values.out, 'report.json'), JSON.stringify({ model: result.model, report: result.report, plan: result.plan }, null, 2));
  const r = result.report;
  console.log(`Done in ${Math.round((Date.now() - started) / 1000)}s with ${result.model}${r.fallback_reason ? ` (fallback: ${r.fallback_reason})` : ''}: ` +
    `${r.pages} page, ${r.reverted.length} rewrite(s) reverted by the fact guard, ${r.dropped.length} unknown item(s) dropped.`);
  console.log(`Wrote ${path.join(values.out, base + '.pdf')}`);
} catch (error) {
  console.error('Failed:', error instanceof JobError ? error.code : error.message);
  process.exit(1);
}
