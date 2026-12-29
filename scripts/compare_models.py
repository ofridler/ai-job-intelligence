"""Compare models on job-requirement extraction. Manual only: makes real, billed API calls.

Usage (from the repo root, with LLM_API_KEY in .env):
    uv run python -m scripts.compare_models [--repeats 3] [--json-out results.json]

Not part of tests or CI. Extraction goes through app.llm.AnthropicLLMClient, so this
measures exactly what the service does.
"""

import argparse
import json
import logging
import re
import statistics
import sys
from dataclasses import asdict, dataclass, field

from app.config import get_settings
from app.llm import AnthropicLLMClient, LLMRequestError
from app.skills import normalize_requirements

MODELS = ["claude-haiku-5-5", "claude-sonnet-5-6"]


@dataclass(frozen=True)
class Sample:
    name: str
    description: str
    # Written before any run, to score against. Skills are lowercase keywords;
    # a hit is a keyword contained in any extracted required/nice-to-have skill.
    expected_required: list[str]
    expected_nice: list[str]
    expected_years: int | None
    expected_seniority: str | None
    # Canonical required-skill names, for the stricter exact-match check.
    expected_canonical: list[str] = field(default_factory=list)


SAMPLES = [
    Sample(
        name="a_clear_en",
        description=(
            "Senior Backend Engineer (Remote, EU time zones)\n\n"
            "We build payment infrastructure used by 2,000 merchants.\n\n"
            "Requirements:\n"
            "- 5+ years of professional backend development\n"
            "- Strong Go or Python\n"
            "- PostgreSQL in production, including query tuning\n"
            "- Experience running services on Kubernetes\n"
            "- Solid understanding of REST API design\n\n"
            "Nice to have:\n"
            "- Kafka or another event-streaming platform\n"
            "- Terraform\n"
            "- Payments or fintech background\n\n"
            "This is a fully remote position."
        ),
        expected_required=["go", "python", "postgres", "kubernetes", "rest"],
        expected_nice=["kafka", "terraform", "payment"],
        expected_years=5,
        expected_seniority="senior",
        expected_canonical=["Go", "Python", "PostgreSQL", "Kubernetes", "REST"],
    ),
    Sample(
        name="b_messy_he",
        description=(
            "🚀 רוצים להיות חלק מהסיפור הכי מרגש בתעשייה?! 🚀\n"
            "אצלנו ב-DataWave אנחנו לא רק חברה - אנחנו משפחה! ארוחות בוקר כל יום, "
            "הפי האוור בימי חמישי, וצוות שפשוט כיף לקום אליו בבוקר. "
            "גייסנו לאחרונה סבב B ואנחנו גדלים בקצב מטורף 📈\n\n"
            "אנחנו מחפשים מפתח/ת Backend בכיר/ה שיצטרף/תצטרף לצוות הדאטה. "
            "אצלנו כל אחד משפיע, ואין דבר כזה 'זה לא התפקיד שלי'. "
            "מי שמגיע/ה עם ניסיון של 4 שנים לפחות בפיתוח Python, "
            "ומכיר/ה לעומק FastAPI או Django, ירגיש/תרגיש בבית. "
            "עבודה יומיומית עם PostgreSQL ו-AWS (Lambda, S3) היא חלק מהעבודה, "
            "וגם כתיבת טסטים עם pytest. "
            "אם יש לך ניסיון עם Kafka או Airflow - בכלל וואו, זה יתרון גדול! "
            "אנגלית ברמה גבוהה - חובה.\n\n"
            "המשרה היברידית: 3 ימים במשרד המהמם שלנו בתל אביב, ליד הרכבת. "
            "שלחו קו״ח ובואו נדבר! 💜"
        ),
        expected_required=["python", "fastapi", "postgres", "aws", "pytest", "english"],
        expected_nice=["kafka", "airflow"],
        expected_years=4,
        expected_seniority="senior",
        expected_canonical=[
            "Python",
            "FastAPI",
            "Django",
            "PostgreSQL",
            "AWS",
            "pytest",
            "English",
        ],  # fmt: skip
    ),
    Sample(
        name="c_vague",
        description=(
            "Join our fast-growing startup! We're looking for a passionate, driven "
            "rockstar developer who loves technology and wants to make an impact. "
            "You'll work on exciting projects with a talented team in a dynamic "
            "environment. Competitive salary and great culture. Apply now!"
        ),
        expected_required=[],
        expected_nice=[],
        expected_years=None,
        expected_seniority=None,
    ),
]


@dataclass
class RunResult:
    model: str
    sample: str
    run: int
    ok: bool
    required_skills: list[str] = field(default_factory=list)
    nice_to_have: list[str] = field(default_factory=list)
    years: int | None = None
    seniority: str | None = None
    remote_policy: str | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    cost_usd: float | None = None
    latency_ms: float | None = None
    attempts: int | None = None
    error: str | None = None
    required_hits: str = ""
    nice_hits: str = ""
    exact_hits: str = ""
    hebrew_items: int = 0
    compound_items: int = 0


class _FailureCapture(logging.Handler):
    """Keeps the last failure record so a FAILED row can show the error type."""

    def __init__(self) -> None:
        super().__init__(level=logging.WARNING)
        self.last: logging.LogRecord | None = None

    def emit(self, record: logging.LogRecord) -> None:
        if record.getMessage() == "llm_call_failed":
            self.last = record


_HEBREW = re.compile(r"[\u0590-\u05FF]")
_COMPOUND = re.compile(r"\bor\b|\bאו\b|/", re.IGNORECASE)
_SLASH_NAMES = {"ci/cd", "tcp/ip", "pl/sql"}


def _is_compound(skill: str) -> bool:
    """Alternatives in one item ("Go or Python", "FastAPI/Django") or a long phrase."""
    if skill.lower() in _SLASH_NAMES:
        return False
    return bool(_COMPOUND.search(skill)) or len(skill.split()) > 3


def _exact_hits(expected: list[str], extracted: list[str]) -> str:
    if not expected:
        return "-"
    lowered = {s.lower() for s in extracted}
    return f"{sum(e.lower() in lowered for e in expected)}/{len(expected)}"


def _hits(expected: list[str], extracted: list[str]) -> str:
    if not expected:
        return f"0/0 (+{len(extracted)} extra)"
    lowered = [s.lower() for s in extracted]
    hit = sum(any(keyword in skill for skill in lowered) for keyword in expected)
    return f"{hit}/{len(expected)}"


def run(repeats: int) -> list[RunResult]:
    settings = get_settings()
    if settings.llm_api_key is None or not settings.llm_api_key.get_secret_value():
        sys.exit("LLM_API_KEY is not set (in .env or the environment).")
    api_key = settings.llm_api_key.get_secret_value()

    capture = _FailureCapture()
    app_logger = logging.getLogger("app")
    app_logger.addHandler(capture)
    app_logger.propagate = False

    results: list[RunResult] = []
    for model in MODELS:
        client = AnthropicLLMClient(api_key=api_key, model=model)
        for sample in SAMPLES:
            for i in range(1, repeats + 1):
                capture.last = None
                print(f"  {model} / {sample.name} / run {i} ...", file=sys.stderr)
                try:
                    extraction = client.extract_job_requirements(sample.description)
                except LLMRequestError:
                    rec = capture.last
                    error = getattr(rec, "last_error_type", "unknown") if rec else "unknown"
                    results.append(
                        RunResult(
                            model=model,
                            sample=sample.name,
                            run=i,
                            ok=False,
                            error=str(error),
                            attempts=getattr(rec, "attempts", None) if rec else None,
                            cost_usd=getattr(rec, "cost_usd", None) if rec else None,
                        )
                    )
                    continue
                # Same normalization the endpoint applies, so this measures API output.
                req = normalize_requirements(extraction.requirements)
                meta = extraction.meta
                all_skills = req.required_skills + req.nice_to_have
                results.append(
                    RunResult(
                        model=model,
                        sample=sample.name,
                        run=i,
                        ok=True,
                        required_skills=req.required_skills,
                        nice_to_have=req.nice_to_have,
                        years=req.years_experience,
                        seniority=req.seniority,
                        remote_policy=req.remote_policy,
                        input_tokens=meta.input_tokens,
                        output_tokens=meta.output_tokens,
                        cost_usd=meta.cost_usd,
                        latency_ms=meta.latency_ms,
                        attempts=meta.attempts,
                        required_hits=_hits(sample.expected_required, all_skills),
                        nice_hits=_hits(sample.expected_nice, all_skills),
                        exact_hits=_exact_hits(sample.expected_canonical, req.required_skills),
                        hebrew_items=sum(bool(_HEBREW.search(x)) for x in all_skills),
                        compound_items=sum(_is_compound(x) for x in all_skills),
                    )
                )
    return results


def _fmt(value: object) -> str:
    return "-" if value is None else str(value)


def print_table(results: list[RunResult]) -> None:
    headers = [
        "model", "posting", "run", "skills (req | nice)", "req hits", "nice hits", "exact",
        "heb", "cmpd",
        "years", "seniority", "remote", "tokens in/out", "cost_usd", "latency_ms", "tries",
    ]  # fmt: skip
    rows = []
    for r in results:
        if not r.ok:
            skills = f"FAILED: {r.error}"
            tokens = "-"
        else:
            skills = f"{', '.join(r.required_skills)} | {', '.join(r.nice_to_have)}"
            tokens = f"{r.input_tokens}/{r.output_tokens}"
        rows.append(
            [
                r.model, r.sample, str(r.run), skills, r.required_hits, r.nice_hits,
                r.exact_hits, str(r.hebrew_items), str(r.compound_items),
                _fmt(r.years), _fmt(r.seniority), _fmt(r.remote_policy), tokens,
                _fmt(r.cost_usd), _fmt(r.latency_ms), _fmt(r.attempts),
            ]
        )  # fmt: skip
    widths = [max(len(h), *(len(row[i]) for row in rows)) for i, h in enumerate(headers)]
    print(" | ".join(h.ljust(w) for h, w in zip(headers, widths, strict=True)))
    print("-+-".join("-" * w for w in widths))
    for row in rows:
        print(" | ".join(c.ljust(w) for c, w in zip(row, widths, strict=True)))


def print_summary(results: list[RunResult]) -> None:
    print("\nSummary per model")
    for model in MODELS:
        mine = [r for r in results if r.model == model]
        ok = [r for r in mine if r.ok]
        costs = [r.cost_usd for r in mine if r.cost_usd is not None]
        latencies = [r.latency_ms for r in ok if r.latency_ms is not None]
        out_tokens = [r.output_tokens for r in ok if r.output_tokens is not None]
        print(
            f"  {model}: ok {len(ok)}/{len(mine)}, "
            f"total cost ${sum(costs):.6f}, "
            f"mean cost/call ${(sum(costs) / len(costs)) if costs else 0:.6f}, "
            f"median latency {statistics.median(latencies) if latencies else 0:.0f} ms, "
            f"median output tokens {statistics.median(out_tokens) if out_tokens else 0:.0f}, "
            f"Hebrew items {sum(r.hebrew_items for r in ok)}, "
            f"compound items {sum(r.compound_items for r in ok)}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--json-out", help="also write raw results to this JSON file")
    args = parser.parse_args()

    results = run(args.repeats)
    print_table(results)
    print_summary(results)
    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump([asdict(r) for r in results], f, ensure_ascii=False, indent=2)
        print(f"\nRaw results: {args.json_out}")


if __name__ == "__main__":
    main()
