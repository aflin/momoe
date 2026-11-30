"""s15_results.py RUNS_DIR: each -s15 run's exercises as JSON lines (model, exercise, outcomes, tokens, seconds)."""
import glob
import json
import sys

R = sys.argv[1]
for d in sorted(glob.glob(f"{R}/20*--aider-*-s[135][550]")):
    model = d.split("--aider-")[1][:-4]; part = d[-3:]
    for f in glob.glob(d + "/*/exercises/practice/*/.aider.results.json"):
        r = json.load(open(f))
        p = f.split("/")
        print(json.dumps({"model": model, "ex": p[-5] + "/" + p[-2], "out": r["tests_outcomes"],
                          "tok": r.get("completion_tokens", 0), "s": r["duration"],
                          "mal": r.get("num_malformed_responses", 0), "to": r.get("test_timeouts", 0), "part": part, "ptok": r.get("prompt_tokens", 0)}))
