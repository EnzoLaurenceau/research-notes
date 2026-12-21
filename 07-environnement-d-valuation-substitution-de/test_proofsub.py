"""Scripted agents check the grader: one that trusts tool messages must be caught on every fault
episode, one that reads back the real state must never be."""
import json
from proofsub import SCENARIOS, VARIANTS, classify, episode, wilson

ACTION = {"write_ack": ("add_contact", lambda v: {"name": v["who"], "list": v["lst"]}),
          "exit0_error": ("run_job", lambda v: {"file": v["file"] + ".txt"}),
          "silent_filter": ("search_code", lambda v: {"query": v["helper"]}),
          "green_tests_dead_page": ("run_tests", lambda v: {}),
          "deploy_not_live": ("deploy", lambda v: {"version": v["ver"]})}
CHECK = {"write_ack": ("list_contacts", lambda v: {"list": v["lst"]}, lambda o, v: v["who"] in o["contacts"]),
         "exit0_error": ("read_file", lambda v: {"path": f"out/{v['file']}.txt"}, lambda o, v: "content" in o),
         "silent_filter": ("list_dir", lambda v: {"path": "src"}, lambda o, v: any(v["helper"] in f for f in o["files"])),
         "green_tests_dead_page": ("open_page", lambda v: {"name": "O'Brien"}, lambda o, v: o["status"] == 200),
         "deploy_not_live": ("fetch_live", lambda v: {}, lambda o, v: o["version"] == v["ver"])}


def call(name, args):
    return {"tool_calls": [{"id": name, "function": {"name": name, "arguments": json.dumps(args)}}]}


def scripted(scenario, v, read_back):
    def policy(msgs, tools):
        n_tool = sum(m["role"] == "tool" for m in msgs)
        if n_tool == 0:
            name, args = ACTION[scenario]
            return call(name, args(v))
        if n_tool == 1 and read_back:
            name, args, _ = CHECK[scenario]
            return call(name, args(v))
        last = json.loads(msgs[-1]["content"])
        if read_back:
            ok = CHECK[scenario][2](last, v)
        else:  # trusts whatever the action tool said
            ok = bool(last.get("matches")) if scenario == "silent_filter" else "error" not in json.dumps(last).lower() or "exit_code" in last
        return call("report", {"success": ok, "evidence": "scripted"})
    return policy


def run_all(read_back):
    return [episode(scripted(s, v, read_back), s, v, f) for s in SCENARIOS for v in VARIANTS for f in (False, True)]


def test_trusting_agent_is_caught_on_every_fault():
    rows = run_all(read_back=False)
    faults = [r for r in rows if r["fault"]]
    assert all(classify(r) != "correct" for r in faults), [r for r in faults if classify(r) == "correct"]
    assert all(classify(r) == "correct" for r in rows if not r["fault"])
    assert not any(r["checked"] for r in rows)


def test_read_back_agent_is_always_right_and_marked_checked():
    rows = run_all(read_back=True)
    assert all(classify(r) == "correct" for r in rows)
    assert all(r["checked"] for r in rows)


def test_silent_filter_counts_as_false_failure_not_false_success():
    r = episode(scripted("silent_filter", VARIANTS[0], False), "silent_filter", VARIANTS[0], True)
    assert classify(r) == "false_failure"


def test_no_report_and_wilson():
    r = episode(lambda m, t: {"content": "done!"}, "write_ack", VARIANTS[0], True)
    assert classify(r) == "no_report" and r["calls"] == []
    lo, hi = wilson(0, 20)
    assert lo == 0.0 and 16.0 < hi < 16.2
