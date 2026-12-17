# CV Studio: fact-checked, one-page CV tailoring with fine-tuned open LLMs

[![Tests](https://github.com/Yassine-Benchekroun/cv-studio/actions/workflows/test.yml/badge.svg)](https://github.com/Yassine-Benchekroun/cv-studio/actions/workflows/test.yml)

CV Studio turns one long **LaTeX master CV** into a **one-page CV tailored to a specific job posting**. It keeps your
design exactly as it is and never invents facts. Two open models, **Qwen3 14B and Qwen3 4B fine-tuned with
Unsloth**, choose what to keep. A fact guard and an operations-research optimizer make sure the result is truthful
and fits on one page.

Everything runs on free, local infrastructure: [Ollama](https://ollama.com) for the models, Tectonic or XeLaTeX for
the PDF, and Google Colab for training.

<p align="center"><img src="docs/tailored_example.png" width="520" alt="A one-page tailored CV produced by the pipeline"></p>
<p align="center"><sub>Pipeline output for the fictional <code>examples/sample_master_cv.tex</code> and
<code>examples/job.json</code>, from the plan in <code>examples/plan.json</code>. That plan was written by hand to show
every step, including one rewrite the fact guard rejects.</sub></p>

---

## Why it is built this way

Asking an LLM to "rewrite my CV for this job" fails in three predictable ways. The layout breaks, the model
embellishes, and the result spills onto a second page. CV Studio handles each one with a mechanism, not a prompt:

| Problem | Mechanism |
| --- | --- |
| The model breaks the LaTeX layout | **The model never writes LaTeX.** The master CV is parsed into a *form*: each summary line, entry, bullet and skills group is a field. Everything between fields (preamble, macros, colours, spacing) is kept as raw text, so `render(parse(tex)) === tex`, byte for byte. |
| The model invents tools, numbers or employers | **Fact guard.** Every reworded line is checked against the master CV. A number, tool or proper name that does not appear there reverts the line to the original wording. Unknown ids, bullets and skills are dropped. |
| The model returns invalid or endless JSON | **Schema-constrained decoding.** Ollama receives a JSON Schema whose ids are enumerated from *your* CV, with length and item caps, so the grammar forces a valid, finite answer. |
| The tailored CV does not fit on one page | **Knapsack optimizer.** The model only *scores* candidate entries and bullets (0 to 10). A multiple-choice knapsack picks the highest-value set within a line budget. If the compiled PDF is still too long, the layout is tightened and the budget lowered until it fits. |
| A big model is too slow on a CPU runner | **14B main model, 4B fallback.** A router switches to the 4B on timeout, load failure, broken or cut-off answers, or when the time budget runs low, and records why. |

## How it works

```mermaid
flowchart LR
    A[LaTeX master CV] -->|parse| B[Form<br/>fields + raw LaTeX]
    J[Job posting] --> P
    B --> P[Prompt + JSON Schema<br/>ids from your CV]
    P --> R{Router}
    R -->|first| M14[Qwen3 14B<br/>fine-tuned]
    R -->|fallback| M4[Qwen3 4B<br/>fine-tuned]
    M14 --> PL[Plan<br/>scored candidates]
    M4 --> PL
    PL --> G[Fact guard]
    G --> O[Knapsack optimizer<br/>line budget]
    O --> L[render: same LaTeX design]
    L --> C[Tectonic / XeLaTeX]
    C -->|more than 1 page| O
    C -->|1 page| PDF[Tailored PDF]
```

**The plan** is the only thing the model produces:

```json
{
  "summary": { "summary-1": "Final-year AI engineering student focused on computer vision ..." },
  "entries": [
    { "id": "experience-1", "score": 10, "bullets": [ { "n": 0, "score": 10, "text": "" },
                                                    { "n": 2, "score": 8,  "text": "Served the defect detector behind a FastAPI endpoint ..." } ] },
    { "id": "projects-1",   "score": 10, "bullets": [ { "n": 0, "score": 10, "text": "" } ] }
  ],
  "skills": [ { "group": "skills-2", "items": ["PyTorch", "OpenCV", "NumPy"] } ]
}
```

An empty `text` keeps the original bullet. The model may list a couple more candidates than the page can hold.
Choosing among them is the optimizer's job, not the model's.

**The optimizer** (`optimize` in `src/cv-core.js`) solves a small multiple-choice knapsack problem by exhaustive
search with pruning. Each candidate entry offers options: keep it with its top 1 or 2 bullets, or drop it. Each option
has a value (3 × entry score + bullet scores) and a cost in estimated lines. The search respects per-section limits
(at most 2 experiences and 2 projects, or 3 projects in a projects-only CV) and minimums. After each compile, the
worker shortens the layout first (unused skills groups, long skills lists, sections kept as written), then lowers
the line budget so the optimizer drops the least relevant bullet or entry, and compiles again.

## Fine-tuning (Google Colab)

`training/cv_tailor_colab.ipynb` builds the dataset and trains both models in one run:

1. **Job postings:** your own saved postings plus public job-posting datasets from Hugging Face
   (`training/jobsources.py`). They are normalised, tagged by field (vision, NLP, data, backend, embedded, security,
   research, plus about 10% poor matches), language (EN/FR), level and length, deduplicated, and sampled so every
   kind is represented. About 10% of postings are held out for testing.
2. **Teacher:** Qwen3 32B, served by Ollama on an A100, writes a scored plan for each posting, sometimes on a shuffled
   copy of the CV so the student learns to read ids instead of memorising one CV. Fictional CVs generated by the
   teacher add variety.
3. **Fact-safe labels:** every teacher plan goes through the same fact guard. Rewrites that add a fact are replaced by
   the original wording rather than discarding the whole example, so far fewer examples are lost.
4. **Students:** Qwen3 14B (QLoRA, 4-bit) and Qwen3 4B Instruct (LoRA) are trained with Unsloth on the *same*
   examples, using response-only loss, so the fallback behaves like the main model.
5. **Export and test:** both models are exported to GGUF (q4_k_m) with matching Ollama Modelfiles. The 14B, a hybrid
   reasoning model trained without thinking, gets an empty think block in its template. Both are tested exactly as
   they run in production: Ollama, the same schema, the same retry, then the fact guard and optimizer.

### Results

| | Qwen3 14B (main) | Qwen3 4B (fallback) |
| --- | --- | --- |
| Training examples | 914 | 914 (same data) |
| Held-out postings: valid JSON on first try | 5 / 5 | 5 / 5 |
| Held-out postings: plan passed the fact guard unchanged | 5 / 5 | 5 / 5 |
| Answer time on a Colab GPU (after the first, model-loading call) | about 7 s | about 3 s |

The held-out test is small: 5 postings per model. It is a smoke test of the end-to-end behaviour, not a benchmark.
The training answers are short (median 1,929 characters, longest 2,837), and none was truncated at the 6,144-token
training limit.

**A failure worth noting.** In an early test, the 4B sometimes repeated itself inside a JSON string until it hit
the token limit, which produced unterminated JSON. The training data was clean, so the cause was sampling, not
the labels. The fix is structural: the schema now caps every string and list, so the decoding grammar forces the
answer to close, and the runtime detects `done_reason: "length"` and retries once with a repetition penalty
before falling back.

## Quick start

Requirements: Node.js 20+, [Ollama](https://ollama.com), and [Tectonic](https://tectonic-typesetting.github.io) or
XeLaTeX. Python 3 is only needed for the tests that compare the Python and JavaScript versions.

```bash
ollama pull qwen3:14b
ollama pull qwen3:4b-instruct-2507-q4_K_M

node bin/cv-tailor.mjs --master examples/sample_master_cv.tex --job examples/job.json --out out/
```

It prints which model answered, the page count and what the fact guard reverted, and writes
`out/CV_Alex_Martin.tex`, `out/CV_Alex_Martin.pdf` and `out/report.json`.

The job can be a JSON object (`position`, `organization`, `description`, `requirements`, ...) or a plain text file.
To use your own fine-tuned models, create them in Ollama from the exported GGUFs and pass `--model` and `--fallback`.

| Setting | Default | Meaning |
| --- | --- | --- |
| `--model` / `CV_MODEL` | `qwen3:14b` | main model |
| `--fallback` / `CV_FALLBACK_MODEL` | `qwen3:4b-instruct-2507-q4_K_M` | fallback model, `none` to turn it off |
| `CV_PRIMARY_TIMEOUT_MIN` | `8` | minutes the main model gets before the fallback takes over |
| `--engine` / `LATEX_ENGINE` | `tectonic` | `tectonic` or `xelatex` |
| `CV_PAGE_LIMIT` | `1` | pages allowed |

`out/report.json` records which model answered, why the fallback was used (if it was), what the fact guard
reverted, and every layout step taken to fit the page.

## Supported LaTeX

The parser recognises common CV templates without configuration: Jake's resume (`\resumeSubheading`,
`\resumeItem`, ...), moderncv (`\cventry`, `\cvitem`), AltaCV-style `\cvevent`, and the `\cvsection` /
`\projectheading` / `projectblock` style used in the example. Section roles (summary, experience, projects,
skills, education) are detected from English and French titles. Sections it does not recognise are kept exactly as
written. Spoken languages, soft skills and interests are never rewritten.

## Project layout

```
src/cv-core.js              form parser, renderer, prompt, JSON schema, fact guard, optimizer (browser + Node)
lib/tailor.mjs              Ollama client, 14B/4B router, page fitting loop, PDF compile
bin/cv-tailor.mjs           command-line tool
training/cvtailor.py        line-by-line Python twin of cv-core.js, used in Colab
training/jobsources.py      job-posting collection, tagging, sampling and hold-out split
training/cv_tailor_colab.ipynb   dataset generation, QLoRA/LoRA fine-tuning, GGUF export, end-to-end test
tests/                      parity (Python vs JavaScript), optimizer, router and fallback, fitting loop, data tools
examples/                   fictional master CV, job posting, plan and the tailored result
```

`npm test` runs the whole suite. The parity test runs the Python module on the same inputs and checks that forms,
prompts, schemas, applied plans and optimizer choices are identical, so the model sees exactly the same prompt in
training and in use.

## Background

CV Studio was first built as a feature of a personal internship-tracking dashboard. There it runs in GitHub Actions
every 15 minutes and attaches each tailored PDF to the matching application email. This repository extracts it
as a standalone project.

**Author:** Yassine Hamda Benchekroun · [Portfolio](https://yassine-benchekroun.github.io) ·
[GitHub](https://github.com/Yassine-Benchekroun)
