"""make_tables.py: the tables of docs/CODING_BENCHMARK.md from results.jsonl (one line per model and exercise: Aider's
.aider.results.json, as collected by collect_results.py) and, for the 75-exercise table, results-25b.jsonl (the 25
further exercises, collect_results.py RUNS 25b).

    python bench/results/2026-11-30-aider-polyglot/make_tables.py
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
rows = [json.loads(line) for line in open(HERE / "results.jsonl")]

# (results key, the name in the tables, quant, machine)
MODELS = [
    ("fn-iq3_xxs", "Qwen3.8-Flash-Next", "IQ3_XXS (ISTA GSQ-RCO)", "PC, 2 cards"),
    ("swift-iq3_xxs", "Swift 1.5", "IQ3_XXS (GSQ-RCO)", "PC, 2 cards"),
    ("ornith15-iq4_xs", "Ornith-1.5-35B-A3B", "IQ4_XS (bartowski)", "DGX Spark"),
    ("ornith122", "Ornith-1.5-122B-A10B", "UD-IQ3_XXS (Unsloth)", "DGX Spark"),
    ("kat-coder-iq4_xs", "KAT-Coder-V2.5-Dev", "IQ4_XS (bartowski)", "DGX Spark"),
    ("qwen36-iq4_xs", "Qwen3.6-35B-A3B", "IQ4_XS (bartowski)", "DGX Spark"),
    ("strata-inkling-2-mini-ud-iq4_xs", "Inkling-2-Mini", "UD-IQ4_XS (Unsloth)", "DGX Spark"),
    ("gigachat4-q4_k_m", "GigaChat4-37B-A4B", "Q4_K_M (ai-sage)", "DGX Spark"),
    ("hy4-maya-xs", "Hy4-flash Maya-XS", "IQ2_XXS", "PC, 2 cards"),
    ("flint-ud-q4_k_xl", "Flint-40B-A2.5B", "UD-Q4_K_XL (Unsloth)", "DGX Spark"),
    ("hy4-maya-m", "Hy4-flash Maya-M", "IQ3_XXS", "DGX Spark"),
    ("gemma4-ud-q4_k_xl", "Gemma 4 26B-A4B", "UD-Q4_K_XL (Unsloth)", "PC, 1 card"),
    ("lightning-ud-q4_k_xl", "Nemotron 3.5 Lightning", "UD-Q4_K_XL (Unsloth)", "DGX Spark"),
    ("qwen4-35b-ud-q4_k_xl", "Qwen4-35B-A3B (high)", "UD-Q4_K_XL (Unsloth)", "DGX Spark"),
    ("qwen4-35b-ud-q4_k_xl-xhigh", "Qwen4-35B-A3B (xhigh)", "UD-Q4_K_XL (Unsloth)", "DGX Spark"),
    ("deepseek-v4.1-flash-ist-das-2.00bpw", "DeepSeek-V4.1-Flash", "IST-DAS 2.00 bpw", "DGX Spark"),
    ("nemochonk-ud-q4_k_xl", "NemoChonk Nano 95B-A7B", "UD-Q4_K_XL (Unsloth)", "DGX Spark"),
]
LANGS = ["cpp", "go", "java", "javascript", "python", "rust"]
LANG_NAMES = {"cpp": "C++", "go": "Go", "java": "Java", "javascript": "JavaScript", "python": "Python", "rust": "Rust"}


def passed(r):
    return any(r["out"])


def first(r):
    return r["out"][:1] == [True]


def k(n):
    return f"{n / 1000:.1f}K" if n < 1e6 else f"{n / 1e6:.2f}M"


by = {m: [r for r in rows if r["model"] == m] for m, *_ in MODELS}
MODELS = [m for m in MODELS if len(by[m[0]]) == 50]          # only the finished runs (all 50 exercises)
MODELS.sort(key=lambda x: (-sum(map(passed, by[x[0]])), -sum(map(first, by[x[0]]))))   # every table: best first

print("| Model | Quant | Ran on | Passed | First try | Tokens written | Per exercise | Per exercise passed |")
print("| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |")
for m, name, quant, where in MODELS:
    rs = by[m]
    n, p2, p1 = len(rs), sum(map(passed, rs)), sum(map(first, rs))
    tok = sum(r["tok"] for r in rs)
    print(f"| {name} | {quant} | {where} | {p2} / {n} ({100 * p2 / n:.0f}%) | {p1} | {k(tok)} | {k(tok / n)} | "
          f"{k(tok / max(1, p2))} |")

print()
print("| Language (exercises) | " + " | ".join(name for _, name, *_ in MODELS) + " |")
print("| --- |" + " ---: |" * len(MODELS))
for lang in LANGS:
    n = sum(1 for r in by[MODELS[0][0]] if r["ex"].startswith(lang + "/"))
    cells = []
    for m, *_ in MODELS:
        rs = [r for r in by[m] if r["ex"].startswith(lang + "/")]
        cells.append(f"{sum(map(passed, rs))}")
    print(f"| {LANG_NAMES[lang]} ({n}) | " + " | ".join(cells) + " |")

print()
# (the caption of the folded table is printed here too, so its counts come from the same data as the table)
print(f"<summary>{len({r['ex'] for r in rows})} exercises x {len(MODELS)} runs</summary>")
print()
print("| Exercise | " + " | ".join(name for _, name, *_ in MODELS) + " |")
print("| --- |" + " --- |" * len(MODELS))
index = {(r["model"], r["ex"]): r for r in rows}
for ex in sorted({r["ex"] for r in rows}):
    cells = []
    for m, *_ in MODELS:
        r = index.get((m, ex))
        if r is None:
            cells.append("-")
            continue
        res = "1st" if first(r) else ("2nd" if passed(r) else "fail")
        cells.append(f"{res} ({k(r['tok'])})")
    print(f"| {ex} | " + " | ".join(cells) + " |")

# the 75 exercises: the 50 above and the 25 further ones (subset25b.json), for the models that ran both
rows25 = [json.loads(line) for line in open(HERE / "results-25b.jsonl")] if (HERE / "results-25b.jsonl").exists() else []
by25 = {m: [r for r in rows25 if r["model"] == m] for m, *_ in MODELS}
# where the 25 ran when not where the 50 did
WHERE25 = {"hy4-maya-xs": "DGX Spark, drafting", "ornith15-iq4_xs": "PC, 1 card"}
both = [x for x in MODELS if len(by25[x[0]]) == 25]
if both:
    print()
    print("| Model | Quant | Passed of 75 | First try | The 50 | The 25 further | Tokens written | Per exercise passed "
          "| Hours: the 50 + the 25 | Ran on |")
    print("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |")
    both.sort(key=lambda x: (-sum(map(passed, by[x[0]] + by25[x[0]])), -sum(map(first, by[x[0]] + by25[x[0]]))))
    for m, name, quant, where in both:
        a, b = by[m], by25[m]
        p50, p25 = sum(map(passed, a)), sum(map(passed, b))
        tok = sum(r["tok"] for r in a + b)
        h50, h25 = sum(r["s"] for r in a) / 3600, sum(r["s"] for r in b) / 3600
        ran = where if m not in WHERE25 else f"{where} (the 50), {WHERE25[m]} (the 25)"
        print(f"| {name} | {quant} | {p50 + p25} / 75 ({100 * (p50 + p25) / 75:.0f}%) | {sum(map(first, a + b))} | "
              f"{p50} | {p25} | {k(tok)} | {k(tok / max(1, p50 + p25))} | {h50:.1f} + {h25:.1f} | {ran} |")
