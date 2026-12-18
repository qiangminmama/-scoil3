"""Swap opaque page backgrounds for the transparent class that reveals the
body's glass gradient. Only the page-root wrappers are touched."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "frontend" / "src"
REPLACEMENTS = [
    ("min-h-screen bg-charcoal ", "min-h-screen page-bg "),
    ("h-screen bg-charcoal ", "h-screen page-bg "),
    ("min-h-screen place-items-center bg-charcoal ", "min-h-screen place-items-center page-bg "),
    ("relative h-screen w-screen overflow-hidden bg-charcoal", "relative h-screen w-screen overflow-hidden page-bg"),
]

changed = []
for path in ROOT.rglob("*.tsx"):
    text = path.read_text(encoding="utf-8")
    original = text
    for old, new in REPLACEMENTS:
        text = text.replace(old, new)
    if text != original:
        path.write_text(text, encoding="utf-8")
        changed.append(path.name)

print("changed:", ", ".join(sorted(changed)) or "(none)")
