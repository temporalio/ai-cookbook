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
# The docs build reads `description:` from a leading HTML comment, not from
# the paragraph under the H1 (see CLAUDE.md and .github/scripts/validate-frontmatter.js).
COMMENT_DESC_RE = re.compile(r"<!--\s*description:\s*(.*?)\s*-->", re.I | re.S)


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


def outside_fences(body: str) -> str:
    """Return markdown with fenced code blocks blanked out.

    A `# comment` inside a Python snippet is not an H1; matching the raw README
    would accept a README whose only `#` lines are code comments.
    """
    kept: list[str] = []
    fence = None
    for line in body.splitlines():
        stripped = line.strip()
        if fence is None and re.match(r"^(```|~~~)", stripped):
            fence = stripped[0] * 3
            kept.append("")
            continue
        if fence is not None:
            kept.append("")
            if stripped.startswith(fence):
                fence = None
            continue
        kept.append(line)
    return "\n".join(kept)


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
        prose = outside_fences(body)
        title = TITLE_RE.search(prose)
        if not title:
            errors.append(f"{rel}: README.md has no H1 title outside fenced code")
        elif PLACEHOLDER.search(title.group(1)):
            errors.append(f"{rel}: placeholder H1 title")
        # The docs build uses the HTML-comment description field; fall back to
        # the first paragraph under the H1 only when that field is absent.
        comment = COMMENT_DESC_RE.search(body[:2000])
        description = comment.group(1).strip() if comment else ""
        rest = prose[title.end():].strip() if title else prose
        summary = next(
            (ln.strip() for ln in rest.splitlines() if ln.strip() and not ln.startswith(("#", "```", "!["))),
            "",
        )
        if not description:
            errors.append(f"{rel}: missing 'description:' in leading HTML comment")
            description = summary
        elif PLACEHOLDER.search(description):
            errors.append(f"{rel}: placeholder description")
        if not summary or len(summary) < 20:
            errors.append(f"{rel}: missing/too short description under the title")
        elif PLACEHOLDER.search(summary):
            errors.append(f"{rel}: placeholder text in body summary")
        code = list(p.rglob("*.py")) + list(p.rglob("*.ts"))
        if not code:
            errors.append(f"{rel}: no runnable .py/.ts source found")
        found.append({
            "recipe": rel,
            "title": title.group(1).strip() if title else "",
            "summary": description[:100],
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
