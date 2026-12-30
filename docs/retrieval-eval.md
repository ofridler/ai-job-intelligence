# Retrieval evaluation: job search

**Date:** 2026-12-30
**Setup:** `voyage-4-lite`, 1024 dims, exact cosine ranking, 3 postings with one chunk each.
**Result:** every case ranked as expected. With 3 postings this is a smoke test, not a benchmark.

## Method
- `evals/retrieval_cases.json` holds 10 cases: 6 English and 4 Hebrew queries, 3 of them with
  filters. Cases 1-3 avoid the target posting's own terms, and in cases 3, 4, 5 and 10 the query
  and the target posting are in different languages.
- Expected companies were written from the posting text before any search was run, and were not
  changed afterwards. Only relevant companies are listed, best first.
- `scripts/eval_retrieval.py` calls `search_jobs`, the function behind `POST /jobs/search`, so
  skill aliases, filters and SQL are the same. One difference: the 10 queries are embedded in one
  request, with the same model and input type, to stay inside Voyage's rate limit.
- The script stops if the stored postings are not exactly the labelled ones.

## Metrics
| cases | recall@1 | recall@3 | precision@3 | MRR |
|---|---|---|---|---|
| all (10) | 0.950 | 1.000 | 0.367 | 1.000 |
| unfiltered (7) | 0.929 | 1.000 | 0.381 | 1.000 |
| filtered (3) | 1.000 | 1.000 | 0.333 | 1.000 |

**Every number is the best possible for these labels.**
- recall@1 is below 1 because case 7 has two expected companies and only one can be first.
- precision@3 divides by 3, and nine cases have one expected company, so each is capped at 0.333.
- recall@3 cannot fail on unfiltered cases: the top 3 is the whole collection.
- That leaves recall@1 and MRR as the only informative metrics. Even random ordering of 3 postings
  scores an MRR of about 0.61 when one is relevant.

## Results per case
| # | query | filters | expected | got (similarity) | first hit |
|---|---|---|---|---|---|
| 1 | someone to keep large-scale server software alive, even when it breaks at night | - | FinCore | FinCore 0.345, בנק דוגמה 0.254, ShopWave 0.132 | 1 |
| 2 | making online shops look good and easy to use on phones | - | ShopWave | ShopWave 0.279, FinCore 0.084, בנק דוגמה 0.060 | 1 |
| 3 | making a chatbot answer questions from a company's private files | - | בנק דוגמה | בנק דוגמה 0.308, FinCore 0.137, ShopWave 0.091 | 1 |
| 4 | פיתוח ממשקי משתמש לאתר קניות | - | ShopWave | ShopWave 0.334, בנק דוגמה 0.181, FinCore 0.145 | 1 |
| 5 | מהנדס תשתיות לעיבוד תשלומים בקנה מידה גדול | - | FinCore | FinCore 0.350, בנק דוגמה 0.245, ShopWave 0.125 | 1 |
| 6 | מערכות RAG וחיפוש סמנטי בפייתון | - | בנק דוגמה | בנק דוגמה 0.484, FinCore 0.188, ShopWave 0.123 | 1 |
| 7 | Python backend developer | - | בנק דוגמה, FinCore | בנק דוגמה 0.564, FinCore 0.501, ShopWave 0.287 | 1 |
| 8 | cloud infrastructure and event streaming | remote_policy=hybrid | FinCore | FinCore 0.371, בנק דוגמה 0.217 | 1 |
| 9 | senior server-side role | skill=python, max_years_experience=5 | בנק דוגמה | בנק דוגמה 0.322 | 1 |
| 10 | עבודה מלאה מהבית | max_years_experience=5 | ShopWave | ShopWave 0.274, בנק דוגמה 0.265 | 1 |

## Failures
There were none, so there is no failure pattern to analyze. That says more about how easy the set
is than about search quality. The weak spots it does show:
- **Case 10 was nearly a miss.** "Full work from home" beat the hybrid bank posting by only 0.009.
  Work arrangement is one sentence in a posting about something else, so the embedding barely
  reflects it. Users who care about it should use the `remote_policy` filter.
- **Case 9 does not test ranking.** The filters leave one posting, so any ranking would pass.
- **Similarity is not an absolute score.** The correct answer in case 10 scored 0.274, while an
  irrelevant posting in case 7 scored 0.287. A fixed "good enough" cutoff would not work here.

## Caveats
- **Three postings in three different fields.** Picking frontend, bank AI or fintech backend is
  easy. Real search has to separate many similar backend roles, and this does not test that.
- **Ten queries, one run, one labeller.** Changing one case moves recall@1 by up to 0.1. The labels
  were written by Claude, which also wrote the search code, with the postings in view.
- **Only the description is embedded.** Queries by title, company or city are not covered.
- **Not covered:** queries with no good answer, multi-chunk postings, typos, and unknown years or
  remote policy.

A real evaluation needs:
- several hundred real postings, with many near-duplicates in the same field
- 50 to 100 or more queries, taken from real users where possible
- graded relevance (not only yes or no), labelled by at least two people who did not build search
- recall@10 and nDCG@10, with confidence intervals
- a keyword-search baseline, to show whether embeddings earn their cost
- separate scores for Hebrew, English and cross-language queries

## Reproduce
Needs `EMBEDDING_API_KEY` and a database holding only these three postings:

```sh
uv run python -m scripts.eval_retrieval
```

It makes one real Voyage request. Fields used by the filters, as extracted at ingest:
- **FinCore** (Senior Backend Engineer): 6 years, hybrid, skills include Python.
- **בנק דוגמה** (מפתח/ת AI בכיר/ה): 5 years, hybrid, skills include Python.
- **ShopWave** (Frontend Developer): 3 years, remote, no Python.

The descriptions:

> **FinCore:** We are looking for a senior backend engineer with 6+ years of experience building distributed systems in Java and Python. You will design microservices running on AWS and Kubernetes, work with PostgreSQL and Kafka, and own services end to end including CI/CD pipelines and on-call. Experience with payments or fintech is a strong advantage. Hybrid work model, two days from home.

> **בנק דוגמה:** למרכז החדשנות של הבנק דרוש/ה מפתח/ת בכיר/ה עם לפחות 5 שנות ניסיון בפיתוח backend בפייתון. התפקיד כולל בניית מערכות RAG על מסמכים פנימיים, עבודה עם ממשקי LLM, חיפוש סמנטי עם pgvector, והערכת איכות של תשובות המודל. ניסיון עם FastAPI ועם Docker חובה, היכרות עם MCP יתרון גדול. עבודה היברידית.

> **ShopWave:** Join our product team as a frontend developer with 3+ years of experience in React and TypeScript. You will build responsive e-commerce interfaces, work closely with designers in Figma, and write unit tests with Jest. Experience with Next.js and accessibility standards is a plus. Fully remote position.
