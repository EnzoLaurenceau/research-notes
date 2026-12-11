"""Deterministic part of the daily research routine. The LLM only writes the content.

  python tools/daily.py trending [--days 30]   repos that gained the most stars, recent ones first
  python tools/daily.py pull                   fetch this morning's scan from the Cloudflare Worker
  python tools/daily.py issues                 open, reproducible issues in target repos (unseen only)
  python tools/daily.py next                   create the folder for the next backlog item, print its path
  python tools/daily.py check <dir>            tests + README contract + leak_check; exit 1 on failure
  python tools/daily.py finalize <dir>         check, commit, tick backlog, push if AUTO_PUSH, write report
  python tools/daily.py weekly-next            scaffold next OSS_IDEAS.md item as its own MIT repo in ../oss/
  python tools/daily.py selfcheck              run the built-in assertions

Needs: git, gh (logged in), python. No LLM call anywhere in this file.
"""
import datetime as dt
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BACKLOG = ROOT / "BACKLOG.md"
REPORTS = ROOT / "reports"
DRAFTS = ROOT / "drafts"
SEEN = DRAFTS / "seen_issues.json"
TODAY = dt.date.today().isoformat()
REMOTE_REPO = "EnzoLaurenceau/research-notes"
GIT_NAME = "Enzo Laurenceau"
NOREPLY_DOMAIN = "@users.noreply.github.com"
GIT_EMAIL = "58723691+EnzoLaurenceau" + NOREPLY_DOMAIN
TRANSPARENCY = "Written with AI coding agents; experiments run and checked by Enzo Laurenceau."
README_SECTIONS = ("## Problem", "## Method", "## Results", "## Reproduce", "## Limits")
TARGET_REPOS = ["ggml-org/llama.cpp", "gfx-rs/wgpu", "huggingface/candle", "ggml-org/ggml",
                "arcprize/ARC-AGI-3-Agents"]
ISSUE_WORDS = ["quantiz", "dequant", "wgsl", "kernel", "shader", "q4", "q8", "gguf", "environment", "agent"]


def run(cmd, cwd=ROOT, check=False):
    r = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if check and r.returncode:
        sys.exit(f"command failed ({r.returncode}): {' '.join(cmd)}\n{r.stderr.strip()}")
    return r


def gh_json(path):
    r = run(["gh", "api", "-H", "Accept: application/vnd.github+json", path])
    if r.returncode:
        sys.exit(f"gh api {path} failed: {r.stderr.strip()} -> check network and `gh auth status`")
    return json.loads(r.stdout)


# ---------- trending ----------
def trending(days=30, top=40):
    since = (dt.date.today() - dt.timedelta(days=days)).isoformat()
    q = f"created:>{since}+stars:>300"
    items = gh_json(f"search/repositories?q={q}&sort=stars&order=desc&per_page=100")["items"]
    rows = []
    for it in items:
        age = max(1, (dt.date.today() - dt.date.fromisoformat(it["created_at"][:10])).days)
        rows.append({"repo": it["full_name"], "stars": it["stargazers_count"], "age_days": age,
                     "stars_per_day": round(it["stargazers_count"] / age, 1),
                     "license": (it.get("license") or {}).get("spdx_id"), "lang": it["language"],
                     "topics": it.get("topics", [])[:6], "desc": (it["description"] or "")[:140]})
    rows.sort(key=lambda r: -r["stars_per_day"])
    rows = rows[:top]
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / f"trending-{TODAY}.json").write_text(json.dumps(rows, indent=1, ensure_ascii=False), encoding="utf-8")
    lines = [f"# Trending GitHub, created after {since}, sorted by stars/day", "",
             "| repo | ★ | ★/day | license | lang | description |", "|---|---|---|---|---|---|"]
    lines += [f"| {r['repo']} | {r['stars']} | {r['stars_per_day']} | {r['license']} | {r['lang']} | "
              f"{r['desc'].replace('|', '/')} |" for r in rows]
    out = REPORTS / f"trending-{TODAY}.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(out)
    return rows


# ---------- issues ----------
def pick_issues(issues, seen, words=ISSUE_WORDS, limit=3):
    """Unseen, unassigned, open issues with a target word in the title, fewest comments first."""
    keep = [i for i in issues
            if "pull_request" not in i and not i.get("assignee") and i["html_url"] not in seen
            and any(w in i["title"].lower() for w in words)]
    keep.sort(key=lambda i: (i["comments"], -int(i["number"])))
    return keep[:limit]


RADAR_URL_FILE = ROOT / "RADAR_URL"  # gitignored: the Worker's URL, kept out of the public repo


def pull():
    """Fetch the scan the Cloudflare Worker ran this morning (works even if the PC was off at 06:00)."""
    import urllib.request
    if not RADAR_URL_FILE.exists():
        sys.exit("RADAR_URL file missing: put the Worker URL in it")
    url = RADAR_URL_FILE.read_text(encoding="utf-8").strip().rstrip("/") + "/latest"
    with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "daily.py"}), timeout=30) as r:
        data = json.load(r)
    DRAFTS.mkdir(exist_ok=True)
    (DRAFTS / f"radar-{TODAY}.json").write_text(json.dumps(data, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"date": data.get("date"), "trending": len(data.get("trending", [])),
                      "issues": len(data.get("issues", [])), "errors": data.get("errors", [])}, ensure_ascii=False))
    return data


def issues():
    DRAFTS.mkdir(exist_ok=True)
    seen = set(json.loads(SEEN.read_text(encoding="utf-8"))) if SEEN.exists() else set()
    found = []
    radar = DRAFTS / f"radar-{TODAY}.json"
    radar_issues = json.loads(radar.read_text(encoding="utf-8")).get("issues", []) if radar.exists() else []
    if radar_issues:  # the Worker already did the GitHub calls this morning
        found = [i for i in radar_issues if i["url"] not in seen][:10]
    for repo in ([] if radar_issues else TARGET_REPOS):
        data = gh_json(f"repos/{repo}/issues?state=open&sort=created&direction=desc&per_page=50")
        for i in pick_issues(data, seen, limit=2):
            found.append({"repo": repo, "number": i["number"], "title": i["title"], "url": i["html_url"],
                          "comments": i["comments"], "created": i["created_at"][:10]})
    found.sort(key=lambda f: f["comments"])
    out = DRAFTS / f"issues-{TODAY}.json"
    out.write_text(json.dumps(found, indent=1, ensure_ascii=False), encoding="utf-8")
    if found:  # only the first one is handed to the writer today; mark it seen
        seen.add(found[0]["url"])
        SEEN.write_text(json.dumps(sorted(seen), indent=1), encoding="utf-8")
    print(json.dumps(found[:1], ensure_ascii=False))
    return found


# ---------- backlog ----------
def slugify(text):
    words = re.sub(r"[^a-z0-9 ]", " ", text.lower().split(":")[0]).split()
    return "-".join(words[:5]) or "item"


def next_item():
    text = BACKLOG.read_text(encoding="utf-8")
    m = re.search(r"^- \[ \] (.+)$", text, re.M)
    if not m:
        sys.exit("backlog empty: add lines to BACKLOG.md")
    n = len([p for p in ROOT.iterdir() if p.is_dir() and re.match(r"\d\d-", p.name)]) + 1
    folder = ROOT / f"{n:02d}-{slugify(m.group(1))}"
    folder.mkdir(exist_ok=True)
    print(json.dumps({"folder": str(folder), "topic": m.group(1)}, ensure_ascii=False))
    return folder


def tick(folder):
    text = BACKLOG.read_text(encoding="utf-8")
    text = re.sub(r"^- \[ \] ", f"- [x] ({TODAY}, {folder.name}) ", text, count=1, flags=re.M)
    BACKLOG.write_text(text, encoding="utf-8")


# ---------- check ----------
def readme_problems(readme_text):
    probs = [f"missing section {s}" for s in README_SECTIONS if s not in readme_text]
    if TRANSPARENCY not in readme_text:
        probs.append("missing transparency line")
    if TODAY not in readme_text and "not measured" not in readme_text:
        probs.append("no number dated today and no 'not measured'")
    return probs


def check(folder):
    folder = Path(folder).resolve()
    results = {}
    readme = folder / "README.md"
    results["readme"] = readme_problems(readme.read_text(encoding="utf-8")) if readme.exists() else ["no README.md"]
    tests = list(folder.rglob("test_*.py"))
    if (folder / "Cargo.toml").exists():
        r = run(["cargo", "test", "--quiet"], cwd=folder)
    elif tests:
        r = run([sys.executable, "-m", "pytest", "-q", str(folder)], cwd=folder)
    else:
        r = None
    results["tests"] = "no test found" if r is None else ("ok" if r.returncode == 0 else r.stdout[-800:] + r.stderr[-400:])
    leak = run([sys.executable, str(ROOT / "tools" / "leak_check.py"), str(repo_root(folder))])
    results["leak_check"] = "ok" if leak.returncode == 0 else leak.stdout[-800:]
    ok = not results["readme"] and results["tests"] == "ok" and results["leak_check"] == "ok"
    print(json.dumps({"ok": ok, **results}, indent=1, ensure_ascii=False))
    return ok, results


# ---------- finalize ----------
def repo_root(folder):
    """A weekly tool is its own git repo; a daily note lives inside research-public."""
    return folder if (folder / ".git").exists() else ROOT


def finalize(folder):
    folder = Path(folder).resolve()
    ok, results = check(folder)
    pushed = "no (check failed)"
    if ok:
        root = repo_root(folder)
        weekly = root == folder
        paths = ["."] if weekly else [str(folder.relative_to(ROOT)), "tools", ".gitignore"]
        run(["git", "add", *paths], cwd=root, check=True)
        if run(["git", "diff", "--cached", "--quiet"], cwd=root).returncode:  # something staged
            run(["git", "commit", "-q", "-m", f"Add {folder.name}" if not weekly else f"{folder.name}: weekly build"],
                cwd=root, check=True)
        if not weekly:
            tick(folder)
        # ponytail: AUTO_PUSH lives in research-public and governs both daily notes and weekly tools
        emails = set(run(["git", "log", "--format=%ae%n%ce"], cwd=root).stdout.split())
        bad = sorted(e for e in emails if not e.endswith(NOREPLY_DOMAIN))
        if bad:  # commit metadata escapes leak_check, so check it here
            pushed = f"no (personal e-mail in commits: {bad}; set user.email to the GitHub noreply address)"
        elif (ROOT / "AUTO_PUSH").exists():
            remote = f"EnzoLaurenceau/{folder.name}" if weekly else REMOTE_REPO
            if run(["git", "remote", "get-url", "origin"], cwd=root).returncode:
                r = run(["gh", "repo", "create", remote, "--public", "--source", ".", "--push"], cwd=root)
            else:
                r = run(["git", "push", "-q", "origin", "main"], cwd=root)
            pushed = "yes" if r.returncode == 0 else f"failed: {r.stderr.strip()[:200]}"
        else:
            pushed = "no (AUTO_PUSH absent, commit is local)"
    REPORTS.mkdir(exist_ok=True)
    issue = DRAFTS / f"issues-{TODAY}.json"
    report = [f"# Report {TODAY}", f"- item: {folder.name}", f"- check ok: {ok}",
              f"- README: {results['readme'] or 'ok'}", f"- tests: {results['tests'][:300]}",
              f"- leak_check: {results['leak_check'][:300]}", f"- pushed: {pushed}",
              f"- issue candidates: {issue.name if issue.exists() else 'none'}"]
    (REPORTS / f"{TODAY}.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    print("\n".join(report))
    sys.exit(0 if ok else 1)


IDEAS = ROOT / "OSS_IDEAS.md"
OSS_DIR = ROOT.parent / "oss"
MIT = """MIT License

Copyright (c) {year} Enzo Laurenceau

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""


def weekly_next():
    """Scaffold the next unticked idea of OSS_IDEAS.md as its own git repo (MIT)."""
    text = IDEAS.read_text(encoding="utf-8")
    m = re.search(r"^- \[ \] \*\*([a-z0-9-]+)\*\*(.*)$", text, re.M)
    if not m:
        sys.exit("no idea left in OSS_IDEAS.md")
    slug, pitch = m.group(1), m.group(2).strip(" —-")
    repo = OSS_DIR / slug
    repo.mkdir(parents=True, exist_ok=True)
    (repo / "LICENSE").write_text(MIT.format(year=dt.date.today().year), encoding="utf-8")
    if not (repo / "README.md").exists():
        (repo / "README.md").write_text(f"# {slug}\n\n{pitch}\n\n" + "\n\n".join(README_SECTIONS)
                                        + f"\n\n## License\nMIT\n\n{TRANSPARENCY}\n", encoding="utf-8")
    (repo / ".gitignore").write_text("target/\n__pycache__/\n.venv/\nnode_modules/\n.env\n", encoding="utf-8")
    if not (repo / ".git").exists():
        run(["git", "init", "-q", "-b", "main"], cwd=repo, check=True)
    run(["git", "config", "user.name", GIT_NAME], cwd=repo, check=True)
    run(["git", "config", "user.email", GIT_EMAIL], cwd=repo, check=True)
    IDEAS.write_text(text.replace(m.group(0), m.group(0).replace("- [ ]", f"- [x] ({TODAY})", 1), 1), encoding="utf-8")
    print(json.dumps({"repo": str(repo), "slug": slug, "pitch": pitch}, ensure_ascii=False))


def selfcheck():
    assert slugify("Déquantization Q4_0 / Q8_0 en WGSL : noyau") == "d-quantization-q4-0-q8"
    good = "\n".join(README_SECTIONS) + f"\n{TRANSPARENCY}\nmeasured {TODAY}\n"
    assert readme_problems(good) == []
    assert "missing transparency line" in readme_problems("\n".join(README_SECTIONS) + "\nnot measured")
    fake = [{"title": "Q4 dequant wrong", "html_url": "a", "comments": 3, "number": 1, "assignee": None},
            {"title": "Docs typo", "html_url": "b", "comments": 0, "number": 2, "assignee": None},
            {"title": "WGSL kernel crash", "html_url": "c", "comments": 1, "number": 3, "assignee": None},
            {"title": "kernel PR", "html_url": "d", "comments": 0, "number": 4, "assignee": None, "pull_request": {}}]
    assert [i["html_url"] for i in pick_issues(fake, seen={"x"})] == ["c", "a"]
    assert [i["html_url"] for i in pick_issues(fake, seen={"c"})] == ["a"]
    print("selfcheck ok")


if __name__ == "__main__":
    args = sys.argv[1:] or ["selfcheck"]
    cmd = args[0]
    if cmd == "trending":
        trending(int(args[2]) if len(args) > 2 and args[1] == "--days" else 30)
    elif cmd == "pull":
        pull()
    elif cmd == "issues":
        issues()
    elif cmd == "next":
        next_item()
    elif cmd == "check":
        sys.exit(0 if check(args[1])[0] else 1)
    elif cmd == "finalize":
        finalize(args[1])
    elif cmd == "weekly-next":
        weekly_next()
    elif cmd == "selfcheck":
        selfcheck()
    else:
        sys.exit(__doc__)
