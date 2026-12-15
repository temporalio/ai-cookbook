#!/usr/bin/env python3
"""Check recipe metadata across the AI cookbook.

Root cause: recipes are discovered by directory (agents/, deep_research/,
foundations/, mcp/) and the docs preview is generated from them. A recipe
without a README, or with a copied-in TODO description, renders as a blank
card in the preview - and build-docs-preview.sh does not fail on it.

Dependency-free and read-only. Exit 1 on problems, 2 if nothing was found.

    python scripts/check_recipe_metadata.py --check
    python scripts/check_recipe_metadata.py --json
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
SECTIONS = ("agents", "deep_research", "foundations", "mcp")
PLACEHOLDER = re.compile(r"\b(TODO|TBD|FIXME|lorem ipsum|placeholder|coming soon)\b", re.I)
TITLE_RE = re.compile(r"^#\s+(.+)$", re.M)


def recipes() -> list[Path]:
    out: list[Path] = []
    for section in SECTIONS:
        base = REPO / section
        if not base.is_dir():
            continue
        for p in sorted(base.iterdir()):
            if p.is_dir() and not p.name.startswith((".", "_", "node_modules")):
                out.append(p)
    return out


def check() -> dict:
    errors: list[str] = []
    found: list[dict] = []
    for p in recipes():
        rel = p.relative_to(REPO).as_posix()
        readme = p / "README.md"
        if not readme.is_file():
            errors.append(f"{rel}: missing README.md")
            continue
        body = readme.read_text(encoding="utf-8", errors="replace")
        title = TITLE_RE.search(body)
        if not title:
            errors.append(f"{rel}: README.md has no H1 title")
        elif PLACEHOLDER.search(title.group(1)):
            errors.append(f"{rel}: placeholder H1 title")
        # First paragraph after the title is what the preview card shows.
        rest = body[title.end():].strip() if title else body
        summary = next((ln.strip() for ln in rest.splitlines() if ln.strip() and not ln.startswith(("#", "```", "!["))), "")
        if not summary or len(summary) < 20:
            errors.append(f"{rel}: missing/too short description under the title")
        elif PLACEHOLDER.search(summary):
            errors.append(f"{rel}: placeholder description")
        code = list(p.rglob("*.py")) + list(p.rglob("*.ts"))
        if not code:
            errors.append(f"{rel}: no runnable .py/.ts source found")
        found.append({
            "recipe": rel,
            "title": title.group(1).strip() if title else "",
            "summary": summary[:100],
            "sources": len(code),
        })
    return {"sections": list(SECTIONS), "recipes": len(found), "errors": errors, "items": found}


def main() -> int:
    r = check()
    if "--json" in sys.argv:
        print(json.dumps(r, indent=2))
    else:
        print(f"Recipes: {r['recipes']} across {', '.join(r['sections'])}")
        for it in r["items"]:
            print(f"  {it['recipe']} ({it['sources']} sources) - {it['title']}")
        if r["errors"]:
            for e in r["errors"]:
                print(f"  - {e}", file=sys.stderr)
            print(f"\n{len(r['errors'])} problem(s).", file=sys.stderr)
        else:
            print("OK: every recipe has a titled README, a description, and runnable source.")
    return 1 if r["errors"] else 2 if not r["recipes"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
