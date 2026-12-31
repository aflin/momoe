"""released_files_scan.py SETUP_DIR: import that tree's setup.py and print every pinned file it holds, as JSON lines
{"name", "size", "sha256"}: any (name, ..., size, ..., sha) found anywhere in its module-level values."""
import importlib.util, json, os, re, sys
d = sys.argv[1]
sys.path.insert(0, d)
os.chdir(d)
spec = importlib.util.spec_from_file_location("setup_scan", os.path.join(d, "setup.py"))
m = importlib.util.module_from_spec(spec)
sys.modules["setup_scan"] = m
spec.loader.exec_module(m)
HEX = re.compile(r"^[0-9a-f]{64}$")
FILE = re.compile(r"\.[A-Za-z0-9]{1,12}$")   # (any file name: the (name, size, sha) shape rules out the rest)
out, seen = {}, set()
def add(name, size, sha):
    name = name.rsplit("/", 1)[-1]
    if FILE.search(name) and "{" not in name and not name.startswith("-") and isinstance(size, int) and size > 0 and isinstance(sha, str) and HEX.match(sha):
        out[(name, size, sha)] = 1
def walk(v, key=None, depth=0):
    if depth > 8 or id(v) in seen:
        return
    if isinstance(v, (dict, list, tuple)):
        seen.add(id(v))
    if isinstance(v, dict):
        for k, x in v.items():
            if isinstance(k, str) and isinstance(x, (tuple, list)):
                ints = [e for e in x if isinstance(e, int) and not isinstance(e, bool)]
                shas = [e for e in x if isinstance(e, str) and HEX.match(e)]
                if ints and shas:
                    add(k, ints[0], shas[0])
            walk(x, k, depth + 1)
    elif isinstance(v, (list, tuple)):
        strs = [e for e in v if isinstance(e, str)]
        ints = [e for e in v if isinstance(e, int) and not isinstance(e, bool)]
        shas = [e for e in strs if HEX.match(e)]
        names = [e for e in strs if FILE.search(e)]
        if names and ints and shas:
            add(names[0], ints[0], shas[0])
        elif key and isinstance(key, str) and ints and shas and len(v) <= 4:
            add(key, ints[0], shas[0])
        for x in v:
            walk(x, key, depth + 1)
for k, v in list(vars(m).items()):
    if not k.startswith("__"):
        walk(v, k)
for (n, s, h) in sorted(out):
    print(json.dumps({"name": n, "size": s, "sha256": h}))
