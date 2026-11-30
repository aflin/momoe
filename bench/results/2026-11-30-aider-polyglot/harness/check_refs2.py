"""check_refs2.py T: each of the 50 exercises with its reference solution in place (each reference file under its own
name; C++'s header-only references; Rust's Cargo-example.toml), through the harness's test commands - every one must
pass, or no model could."""
import glob
import json
import os
import shutil
import subprocess
import sys

T = sys.argv[1]
SUB = T + "/polyglot-subset50"
OUT = "/tmp/aider-refs-" + os.uname().nodename
CMD = {"python": ["pytest", "-q"], "rust": ["cargo", "test", "--", "--include-ignored"], "go": ["go", "test", "./..."],
       "javascript": [T + "/scripts/npm-test.sh"], "cpp": [T + "/scripts/cpp-test.sh"], "java": ["./gradlew", "test"]}
bad = []
for lang, names in json.load(open(T + "/subset50.json")).items():
    for n in names:
        d = f"{OUT}/{lang}/{n}"
        shutil.rmtree(d, ignore_errors=True)
        shutil.copytree(f"{SUB}/{lang}/exercises/practice/{n}", d)
        cfg = json.load(open(f"{d}/.meta/config.json"))["files"]
        sol = cfg["solution"]
        soldir = os.path.dirname(sol[0])
        if lang == "cpp":
            for s in sol:
                open(f"{d}/{s}", "w").write("")
        for ex in cfg["example"]:
            b = os.path.basename(ex)
            if lang == "rust" and b == "example.rs":
                b = "lib.rs"
            elif lang == "cpp":
                b = next(s for s in sol if s.endswith(".h")) if b.endswith(".h") else next(s for s in sol if s.endswith(".cpp"))
            elif lang in ("python", "javascript", "go") and len(cfg["example"]) == 1:
                b = os.path.basename(sol[0])
            shutil.copy(f"{d}/{ex}", os.path.join(d, soldir, b))
        for extra in glob.glob(f"{d}/.meta/Cargo-example.toml"):
            shutil.copy(extra, f"{d}/Cargo.toml")
        if lang == "java":
            for p in glob.glob(f"{d}/src/test/**/*.java", recursive=True):
                s = open(p).read()
                open(p, "w").write(s.replace("@Disabled", "// @Disabled"))
        try:
            r = subprocess.run(["nice", "-n", "19", *CMD[lang]], cwd=d, capture_output=True, text=True, timeout=900)
            ok, tail = r.returncode == 0, (r.stdout + r.stderr).strip().splitlines()[-3:]
        except subprocess.TimeoutExpired:
            ok, tail = False, ["timeout"]
        print(f"{lang:10s} {n:28s} {'ok' if ok else 'FAIL'}", "" if ok else " | ".join(tail)[:200], flush=True)
        if not ok:
            bad.append(f"{lang}/{n}")
print("not passing with the reference:", bad or "none")
