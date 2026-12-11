"""Check repository-relative links in project documentation."""

import re
from pathlib import Path
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[1]
LINK = re.compile(r"\]\((?:<([^>]+)>|([^\s)]+))")
REFERENCE = re.compile(r"(?m)^\s*\[[^\]]+\]:\s*(?:<([^>]+)>|(\S+))")


def test_relative_markdown_links_resolve():
    broken = []
    for document in [ROOT / "README.md", *sorted((ROOT / "docs").rglob("*.md"))]:
        body = re.sub(r"(?ms)^(\x60{3,}|~{3,}).*?^\1[ \t]*$", "", document.read_text(encoding="utf-8"))
        for bracketed, plain in (*LINK.findall(body), *REFERENCE.findall(body)):
            target = urlsplit(bracketed or plain)
            if target.scheme or target.netloc or not target.path or target.path.startswith("/"):
                continue
            if not (document.parent / unquote(target.path)).exists():
                broken.append(f"{document.relative_to(ROOT)} -> {target.path}")
    assert not broken, broken
