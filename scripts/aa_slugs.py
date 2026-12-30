"""AA slug mapping — single source of truth.

Both scripts/add_model.py and scripts/fetch_aa_scores.py import from here
so they can never get out of sync. Add new entries below as you add
new models; both scripts pick them up automatically.

Format: our-slug → AA-URL-slug
"""
from __future__ import annotations

AA_SLUG_OVERRIDES: dict[str, str] = {
    "kimi-k3":                          "kimi-k3",
    "kimi-k2.7-code":                   "kimi-k2-7-code",  # AA uses hyphens, not dots
    "minlm-M3":                         "minimax-m3",
    "minlm-M2.7":                       "minimax-m2-7",
    "minlm-M2.7-highspeed":             "minimax-m2-7",  # alias — same model
    "openai/gpt-5.4-mini":              "gpt-5-mini",    # NOT gpt-5.4-mini
    "deepseek/deepseek-v4-flash":       "deepseek-v4-flash",
}


def get_aa_slug(our_slug: str) -> str | None:
    """Return AA's URL slug for our internal slug, or None if unknown."""
    return AA_SLUG_OVERRIDES.get(our_slug)
