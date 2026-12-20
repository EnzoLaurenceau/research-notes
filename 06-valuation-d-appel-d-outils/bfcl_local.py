"""Run the single-turn BFCL categories against a local OpenAI-compatible server and score them
with the official bfcl-eval AST checker (Apache-2.0, ShishirPatil/gorilla), imported at runtime.

    BFCL_EVAL_DIR=<folder that contains the bfcl_eval package> \
    python bfcl_local.py run --model qwen3.5-4b --per-cat 20 --url http://127.0.0.1:8080/v1/chat/completions
    python bfcl_local.py report runs/qwen3.5-4b.jsonl

The checker is not vendored here; `pip download bfcl-eval` and point BFCL_EVAL_DIR at the unpacked folder.
"""
import argparse, collections, json, math, os, random, re, sys, time, types, urllib.request
from pathlib import Path

CATS = ["simple_python", "multiple", "parallel", "parallel_multiple", "irrelevance"]
BFCL_TYPES = {"dict": "object", "float": "number", "tuple": "array", "any": "string"}

# Published BFCL non-live scores for Qwen3-4B-Instruct-2507 (FC), leaderboard copy of 2026-11-27.
# Nearest published reference: the model run here (Qwen3.5-4B) has no row in that copy.
PUBLISHED_QWEN3_4B_2507_FC = {"simple_python": 95.5, "multiple": 93.5, "parallel": 92.5,
                              "parallel_multiple": 90.0, "irrelevance": 88.75}


def to_schema(p):
    """BFCL parameter types (dict, float, tuple, any) -> JSON Schema, recursively."""
    if isinstance(p, dict):
        p = {k: to_schema(v) for k, v in p.items()}
        if isinstance(p.get("type"), str):
            p["type"] = BFCL_TYPES.get(p["type"], p["type"])
    elif isinstance(p, list):
        p = [to_schema(x) for x in p]
    return p


def tools_for(functions):
    """OpenAI tool names allow [A-Za-z0-9_-] only; BFCL uses dotted names like math.factorial.
    Returns the tool list and the map back to the original names."""
    tools, back = [], {}
    for f in functions:
        safe = f["name"].replace(".", "_")
        back[safe] = f["name"]
        tools.append({"type": "function", "function": {**to_schema(f), "name": safe}})
    return tools, back


def decode_calls(tool_calls, back):
    """Server tool_calls -> the [{name: {arg: value}}] list the AST checker expects."""
    out = []
    for c in tool_calls or []:
        fn = c["function"]
        args = fn.get("arguments") or "{}"
        out.append({back.get(fn["name"], fn["name"]): json.loads(args) if isinstance(args, str) else args})
    return out


EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")


def redact(line):
    """Some BFCL questions carry placeholder e-mail addresses; they are masked in the saved runs."""
    return EMAIL.sub("<email>", line)


def wilson(k, n, z=1.96):
    """95 % Wilson score interval for k successes out of n, in percent."""
    if n == 0:
        return (0.0, 100.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (100 * max(0.0, c - h), 100 * min(1.0, c + h))


def sample_ids(ids, k, seed=0):
    """Same seed, same questions: the sample is reproducible and stratified by category."""
    return sorted(random.Random(seed).sample(sorted(ids), min(k, len(ids))))


def load(data_dir, cat):
    qs = [json.loads(line) for line in open(data_dir / f"BFCL_v4_{cat}.json", encoding="utf-8")]
    ans = {}
    if cat != "irrelevance":
        path = data_dir / "possible_answer" / f"BFCL_v4_{cat}.json"
        ans = {d["id"]: d["ground_truth"] for d in map(json.loads, open(path, encoding="utf-8"))}
    return qs, ans


def checker():
    sys.path.insert(0, os.environ["BFCL_EVAL_DIR"])
    # The checker only reads the model config for `underscore_to_dot`; names are mapped back above.
    mc = types.ModuleType("bfcl_eval.constants.model_config")
    mc.MODEL_CONFIG_MAPPING = collections.defaultdict(lambda: types.SimpleNamespace(underscore_to_dot=False))
    sys.modules["bfcl_eval.constants.model_config"] = mc
    from bfcl_eval.constants.enums import Language
    from bfcl_eval.eval_checker.ast_eval.ast_checker import ast_checker
    return lambda q, calls, gt, cat: ast_checker(q["function"], calls, gt, Language.PYTHON, cat, "local")


def judge(check, cat, q, gt, calls):
    if cat == "irrelevance":
        return (not calls), "" if not calls else "called_when_irrelevant"
    if not calls:
        return False, "no_call"
    r = check(q, calls, gt, cat)
    return r["valid"], "" if r["valid"] else r.get("error_type", "?")


def ask(url, model, q, tools, thinking, extra=None):
    body = {**(extra or {}), "model": model, "messages": q["question"][0], "tools": tools, "temperature": 0, "seed": 0,
            "max_tokens": 1024 if thinking else 400, "chat_template_kwargs": {"enable_thinking": thinking}}
    req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        d = json.load(r)
    return d["choices"][0]["message"], d.get("timings", {})


def run(a):
    data_dir = Path(os.environ["BFCL_EVAL_DIR"]) / "bfcl_eval" / "data"
    check = checker()
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {json.loads(l)["id"] for l in open(out, encoding="utf-8")} if out.exists() else set()
    with open(out, "a", encoding="utf-8") as f:
        for cat in CATS:
            qs, ans = load(data_dir, cat)
            keep = set(sample_ids([q["id"] for q in qs], a.per_cat))
            for q in qs:
                if q["id"] not in keep or q["id"] in done:
                    continue
                tools, back = tools_for(q["function"])
                t0 = time.time()
                try:
                    msg, tm = ask(a.url, a.model, q, tools, a.thinking, json.loads(a.body_extra))
                    calls = decode_calls(msg.get("tool_calls"), back)
                    ok, err = judge(check, cat, q, ans.get(q["id"]), calls)
                    text = (msg.get("content") or "")[:200]
                except (OSError, ValueError, KeyError) as e:  # bad JSON or a dead server is a failure, not a crash
                    ok, err, calls, tm, text = False, f"error:{type(e).__name__}", [], {}, ""
                row = {"id": q["id"], "cat": cat, "ok": ok, "err": err, "n_calls": len(calls),
                       "s": round(time.time() - t0, 2), "prompt_n": tm.get("prompt_n"), "calls": calls, "text": text}
                f.write(redact(json.dumps(row, ensure_ascii=False)) + "\n")
                f.flush()
                print(q["id"], ok, err, row["s"], flush=True)


def summarize(rows, published=PUBLISHED_QWEN3_4B_2507_FC):
    by = collections.defaultdict(list)
    for r in rows:
        by[r["cat"]].append(r["ok"])
    table = []
    for cat in CATS:
        if not by[cat]:
            continue
        k, n = sum(by[cat]), len(by[cat])
        lo, hi = wilson(k, n)
        pub = published.get(cat)
        table.append({"cat": cat, "k": k, "n": n, "acc": 100 * k / n, "lo": lo, "hi": hi, "published": pub,
                      "inside": pub is not None and lo <= pub <= hi})
    return table


def report(path):
    rows = [json.loads(l) for l in open(path, encoding="utf-8")]
    print("| category | correct | accuracy | 95 % Wilson | published ref. | ref. inside interval |")
    print("|---|---|---|---|---|---|")
    for t in summarize(rows):
        print(f"| {t['cat']} | {t['k']}/{t['n']} | {t['acc']:.1f} | {t['lo']:.1f}-{t['hi']:.1f} | {t['published']} | {'yes' if t['inside'] else 'no'} |")
    errs = collections.Counter(r["err"] for r in rows if not r["ok"])
    print("\nerrors:", dict(errs.most_common()))
    print(f"mean seconds per question: {sum(r['s'] for r in rows) / len(rows):.1f}, n={len(rows)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "report"])
    ap.add_argument("path", nargs="?")
    ap.add_argument("--model", default="qwen3.5-4b")
    ap.add_argument("--url", default="http://127.0.0.1:8080/v1/chat/completions")
    ap.add_argument("--per-cat", type=int, default=20)
    ap.add_argument("--thinking", action="store_true")
    # Extra request fields, e.g. a proxy switch that turns off its default system prompt.
    ap.add_argument("--body-extra", default="{}")
    ap.add_argument("--out", default="runs/run.jsonl")
    a = ap.parse_args()
    run(a) if a.cmd == "run" else report(a.path)
