"""make_tables.py: the tables of docs/CODING_BENCHMARK.md from results.jsonl (one line per model and exercise: Aider's
.aider.results.json, as collected by collect_results.py).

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
    ("qwen4-35b-ud-q4_k_xl", "Qwen4-35B-A3B", "UD-Q4_K_XL (Unsloth)", "DGX Spark"),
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
