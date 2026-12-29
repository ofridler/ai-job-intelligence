# Model selection: Haiku 5.5 vs Sonnet 5.6 for requirement extraction

**Date:** 2026-12-29
**Decision:** keep `claude-haiku-5-5` as the default (`llm_model` unchanged).

## Method
- `scripts/compare_models.py` runs `app.llm.AnthropicLLMClient`, the same code path as
  `POST /jobs/analyze`, on 3 fixed postings, 3 runs per model and posting (18 calls).
  - **a_clear_en:** English, with explicit requirements and nice-to-haves.
  - **b_messy_he:** Hebrew marketing text with the requirements buried inside it, and English
    tech terms mixed in.
  - **c_vague:** no concrete requirements at all.
- **How each model was asked:**
  - **Haiku 5.5:** forced tool call, `max_tokens` 2048, no thinking.
  - **Sonnet 5.6:** it rejects a forced tool call, so it gets `tool_choice: auto` plus a
    prompt instruction, effort `low` (it always thinks) and `max_tokens` 8000.
  - Both use the same strict tool schema and system prompt.
- **Expected answers:** written in the script before the run. "Hits" counts how many
  expected skill keywords appear in any extracted skill.

## Results
All 18 calls succeeded on the first attempt. The 3 runs for each posting were close, so
there's one row per posting below, with run-to-run differences noted. Cost and latency
are the mean (cost) and median (latency) of the 3 runs.

| model | posting | required / nice hits | years | seniority | remote | tokens in/out | cost_usd | latency_ms |
|---|---|---|---|---|---|---|---|---|
| haiku-5-5 | a_clear_en | 5/5, 3/3 | 5 | senior | remote | 944 / 208 | 0.000198 | 1498 |
| haiku-5-5 | b_messy_he | 6/6, 2/2 (run 2: 5/6) | 4 | senior | hybrid | 1295 / ~200 | 0.000230 | 1177 |
| haiku-5-5 | c_vague | none, none | null | null | null | 864 / 135 | 0.000154 | 928 |
| sonnet-5-6 | a_clear_en | 5/5, 3/3 | 5 | senior | remote | 843 / ~229 | 0.003969 | 1703 |
| sonnet-5-6 | b_messy_he | 5/6, 2/2 | 4 | senior | hybrid | 1194 / 237 | 0.004758 | 1823 |
| sonnet-5-6 | c_vague | none, none | null | null | null | 763 / 154 | 0.003066 | 1474 |

Totals for the 9 calls per model: Haiku $0.001746, Sonnet $0.035380.

## Quality differences observed
- **Extraction accuracy: no meaningful difference.** Both found every required and
  nice-to-have item in (a) and (b), and the right years, seniority and remote policy.
  - The Hebrew posting stated these only in running text ("4 שנים לפחות", "בכיר/ה",
    "היברידית"), and both still got them.
  - Both put Kafka and Airflow under nice-to-have from "יתרון גדול".
- **No invented requirements on the vague posting.** Both returned empty lists and
  nulls in all 6 runs. This was the hallucination test, and both passed.
- **The 5/6 scores are about output language, not missed skills.** Both models extracted
  the English-level requirement, but sometimes wrote it in Hebrew, so the English
  keyword check didn't match.
  - Sonnet kept the posting's Hebrew phrasing in all 3 runs ("כתיבת טסטים עם pytest",
    "אנגלית ברמה גבוהה").
  - Haiku translated to English in 2 runs and kept Hebrew in 1.
  - Our prompt doesn't say which language to use, so neither is wrong. Haiku is less
    consistent, though.
- **Sonnet adds a generic item.** It listed "(Professional) backend development" as a
  required skill in (a). That's defensible, but it's noise for skill matching.
- **Neither model normalizes skills.** Both return entries like "Go or Python" and
  "PostgreSQL in production, including query tuning" as single items. Fixing that is a
  prompt and schema job, not a reason to switch models.
- **Consistency:** Sonnet's outputs were identical across runs for (b) and (c). Haiku
  varied slightly, in wording and in the language choice above.

## Cost and latency
- **Cost:** Sonnet is about **20× Haiku** per call: 20.3× overall, 19.9× to 20.7× per
  posting. That follows the list prices ($2 / $10 vs $0.10 / $0.50 per MTok); token counts
  are similar. At Haiku's ~$0.0002 per posting, 1M postings cost about $200, against
  about $3,900 on Sonnet.
- **Latency:** Sonnet is about **1.5× slower**, with a median of 1722 ms against 1163 ms
  (the mean ratio is 1.39×). Haiku's slowest call, 2034 ms, was the first call of the
  run.

## Recommendation
Keep **Haiku 5.5** as the default. On these postings Sonnet gave the same extraction
quality, including on the messy Hebrew one, at 20× the cost and 1.5× the latency. The
data doesn't justify changing `llm_model`. Sonnet's one advantage was output that's the
same from run to run, and a prompt instruction is a cheaper way to get that.

Follow-ups this suggests:
1. Say in the prompt what language to output, for example skill names in English with
   tech terms kept as written. That removes the Haiku inconsistency seen in (b).
2. Ask for one skill per item, without qualifiers, if skills are going to be matched
   or counted.
3. Revisit the choice with a real eval set, as below.

## Caveats
This is a smoke test, not an eval: 3 synthetic postings that I wrote, 3 runs each, with
scoring done by keyword hits and by reading the output. A decision that holds up needs:
- 50 or more real postings across languages and levels of clarity
- labelled expected fields
- per-field precision and recall
- a hallucination rate on vague postings

The latency figures come from 9 calls per model, made from one machine on one day.

To reproduce: `uv run python -m scripts.compare_models --repeats 3 --json-out results.json`
(this makes real, billed calls).
