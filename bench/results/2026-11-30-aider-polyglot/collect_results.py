"""collect_results.py RUNS_DIR [25b]: each run's exercises as JSON lines (model, exercise, outcomes, tokens, seconds):
the -s15 / -s35 / -s50 runs (results.jsonl), or with 25b the -s25b runs of the 25 further exercises (results-25b.jsonl)."""
import glob
import json
import sys

R = sys.argv[1]
B = len(sys.argv) > 2 and sys.argv[2] == "25b"
for d in sorted(glob.glob(f"{R}/20*--aider-*-s25b" if B else f"{R}/20*--aider-*-s[135][550]")):
    tail = "-s25b" if B else d[-4:]
    model = d.split("--aider-")[1][:-len(tail)]; part = tail[2:]
    for f in glob.glob(d + "/*/exercises/practice/*/.aider.results.json"):
        r = json.load(open(f))
        p = f.split("/")
        print(json.dumps({"model": model, "ex": p[-5] + "/" + p[-2], "out": r["tests_outcomes"],
                          "tok": r.get("completion_tokens", 0), "s": r["duration"],
                          "mal": r.get("num_malformed_responses", 0), "to": r.get("test_timeouts", 0), "part": part, "ptok": r.get("prompt_tokens", 0)}))
