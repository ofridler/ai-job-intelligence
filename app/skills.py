"""Deterministic clean-up of extracted skill lists, applied after every extraction.

Deliberately small: trim, drop empties, map a few known aliases, de-duplicate.
Splitting compound items ("Go or Python") and translating is the prompt's job;
doing it in code would break skill names that contain "or" or similar words.
"""

from app.models import JobRequirements

# Keys are lowercase. Canonical names map to themselves so their casing is fixed too.
ALIASES: dict[str, str] = {
    "postgres": "PostgreSQL",
    "postgresql": "PostgreSQL",
    "k8s": "Kubernetes",
    "kubernetes": "Kubernetes",
    "js": "JavaScript",
    "javascript": "JavaScript",
    "ts": "TypeScript",
    "typescript": "TypeScript",
}


def normalize_skills(items: list[str], exclude: set[str] | None = None) -> list[str]:
    """Trim, drop empties, apply aliases, then de-duplicate case-insensitively,
    keeping the first occurrence. Items whose lowercase form is in `exclude` are dropped."""
    seen = set(exclude or ())
    result: list[str] = []
    for item in items:
        skill = item.strip()
        if not skill:
            continue
        skill = ALIASES.get(skill.lower(), skill)
        key = skill.lower()
        if key in seen:
            continue
        seen.add(key)
        result.append(skill)
    return result


def normalize_requirements(requirements: JobRequirements) -> JobRequirements:
    """Normalize both lists; a skill in both stays required and leaves nice_to_have."""
    required = normalize_skills(requirements.required_skills)
    nice = normalize_skills(requirements.nice_to_have, exclude={s.lower() for s in required})
    return requirements.model_copy(update={"required_skills": required, "nice_to_have": nice})
