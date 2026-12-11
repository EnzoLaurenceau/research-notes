"""Refuse a publish when a staged file holds a secret or private data.

Usage: python tools/leak_check.py [root]   -> exit 0 if clean, 1 if anything matches.
Run with no network. Patterns are deliberately broad: a false alarm costs a minute,
a leaked key or client name costs far more.
"""
import re
import sys
from pathlib import Path

PATTERNS = {
    "private key": r"-----BEGIN [A-Z ]*PRIVATE KEY-----",
    "api key / token": r"(?i)\b(sk-[A-Za-z0-9_-]{16,}|gh[pousr]_[A-Za-z0-9]{20,}|xox[abp]-[A-Za-z0-9-]{10,}|AKIA[0-9A-Z]{16}|AIza[0-9A-Za-z_-]{30,})",
    "assignment of secret": r"(?i)\b(api[_-]?key|secret|token|password|passwd)\b\s*[:=]\s*['\"][^'\"\s]{8,}",
    "email": r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}",
    "phone (BE/FR)": r"\+3[23]\s?\d[\d\s]{7,}",
    "ipv4": r"\b(?!127\.0\.0\.1\b)(?!0\.0\.0\.0\b)(?:\d{1,3}\.){3}\d{1,3}\b",
    "windows user path": r"(?i)C:[\\/]+Users[\\/]+Enzo",
    # ponytail: names of clients and private projects; extend when a new client appears.
    "private name": r"(?i)\b(strima|venkai|velorama|ahmed|gavin|promenease|schufa|hetzner|mimo|forge_)\b",
}
SKIP_DIRS = {".git", "__pycache__", "target", "node_modules", ".venv"}
ALLOW_FILE = ".leakallow"  # one exact matched string per line, reviewed by a human


def scan(root: Path) -> list[str]:
    allow = set()
    if (root / ALLOW_FILE).exists():
        allow = {l.strip() for l in (root / ALLOW_FILE).read_text(encoding="utf-8").splitlines() if l.strip()}
    hits = []
    files = root.rglob("*")
    if (root / ".git").exists():  # scan exactly what git would publish, ignored drafts excluded
        import subprocess
        out = subprocess.run(["git", "-C", str(root), "ls-files", "--cached", "--others", "--exclude-standard"],
                             capture_output=True, text=True, check=True).stdout
        files = [root / f for f in out.splitlines()]
    for p in files:
        if not p.is_file() or SKIP_DIRS & set(p.parts) or p.name in (ALLOW_FILE, "leak_check.py"):
            continue
        if p.name == ".env" or p.suffix in {".pem", ".key", ".gguf", ".safetensors", ".db", ".sqlite"}:
            hits.append(f"{p}: forbidden file type")
            continue
        try:
            text = p.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            hits.append(f"{p}: binary file, review by hand")
            continue
        for label, pat in PATTERNS.items():
            for m in re.finditer(pat, text):
                if m.group(0) not in allow:
                    line = text.count("\n", 0, m.start()) + 1
                    hits.append(f"{p}:{line}: {label}: {m.group(0)[:40]}")
    return hits


def _selfcheck() -> None:
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        (root / "ok.py").write_text("x = 1\n", encoding="utf-8")
        assert scan(root) == [], scan(root)
        (root / "bad.py").write_text('API_KEY = "sk-abcdefghijklmnopqrstu"\n', encoding="utf-8")
        assert any("api key" in h for h in scan(root))
        (root / "client.md").write_text("Pilot for STRIMA\n", encoding="utf-8")
        assert any("private name" in h for h in scan(root))


if __name__ == "__main__":
    _selfcheck()
    target = Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
    found = scan(target)
    for h in found:
        print(h)
    print(f"leak_check: {len(found)} hit(s) in {target}")
    sys.exit(1 if found else 0)
