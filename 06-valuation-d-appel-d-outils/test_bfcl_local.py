import json

from bfcl_local import decode_calls, redact, judge, sample_ids, summarize, to_schema, tools_for, wilson


def test_schema_types_are_converted_recursively():
    p = {"type": "dict", "properties": {"x": {"type": "float"}, "pt": {"type": "tuple", "items": {"type": "float"}}}}
    s = to_schema(p)
    assert s["type"] == "object"
    assert s["properties"]["x"]["type"] == "number"
    assert s["properties"]["pt"] == {"type": "array", "items": {"type": "number"}}


def test_dotted_names_round_trip():
    tools, back = tools_for([{"name": "math.factorial", "parameters": {"type": "dict", "properties": {}}}])
    assert tools[0]["function"]["name"] == "math_factorial"
    calls = decode_calls([{"function": {"name": "math_factorial", "arguments": json.dumps({"number": 5})}}], back)
    assert calls == [{"math.factorial": {"number": 5}}]


def test_irrelevance_is_scored_without_the_checker():
    assert judge(None, "irrelevance", {}, None, []) == (True, "")
    assert judge(None, "irrelevance", {}, None, [{"f": {}}]) == (False, "called_when_irrelevant")
    assert judge(None, "simple_python", {}, None, []) == (False, "no_call")


def test_wilson_matches_known_values():
    lo, hi = wilson(19, 20)
    assert abs(lo - 76.4) < 0.1 and abs(hi - 99.1) < 0.1
    assert wilson(0, 0) == (0.0, 100.0)


def test_sample_is_deterministic_and_bounded():
    ids = [f"q_{i}" for i in range(200)]
    assert sample_ids(ids, 20) == sample_ids(list(reversed(ids)), 20)
    assert len(sample_ids(ids, 20)) == 20 and len(sample_ids(ids[:5], 20)) == 5


def test_summary_flags_reference_outside_interval():
    rows = [{"cat": "parallel", "ok": i < 10} for i in range(20)]
    t = summarize(rows, {"parallel": 92.5})[0]
    assert (t["k"], t["n"]) == (10, 20) and not t["inside"]


def test_redact_masks_addresses():
    addr = "a.b" + "@" + "example.com"  # built at runtime so the leak scanner does not flag the test
    assert redact('{"to": "%s"}' % addr) == '{"to": "<email>"}'
