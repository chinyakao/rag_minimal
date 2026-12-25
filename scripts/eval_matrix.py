"""跑完所有檢索設定的 eval, 印出一張 Markdown 比較表 (GitHub Actions 用, 本機也能跑).

用法:
    python scripts/fetch_oem_changelog.py    # 先下載資料
    python scripts/eval_matrix.py            # 建兩個模型的索引, 跑 10 組 eval, 不需 API key

表格印在最後; 在 GitHub Actions 上也會寫到該次執行的 Summary 頁.
MiniLM 與 BM25 的四組會和 README 的數字比對, 不同時印出警告 (不會讓程式失敗, 因為改切塊等設定時數字本來就會變).
"""
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MINILM = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
BGE = "BAAI/bge-small-en-v1.5"
PREFIX = "Represent this sentence for searching relevant passages: "  # bge model card 建議的查詢前綴

# (名稱, 環境變數, eval.py 參數, README 的 (原題, 換句話說) 命中數; None = 沒有基準)
RUNS = [
    ("bm25", {"EMBED_MODEL": MINILM}, ["--bm25"], (18, 3)),
]
for label, env, base in [
    ("MiniLM", {"EMBED_MODEL": MINILM}, [(13, 3), (17, 3), (17, 2)]),
    ("bge-small", {"EMBED_MODEL": BGE}, [None] * 3),
    ("bge-small + 查詢前綴", {"EMBED_MODEL": BGE, "EMBED_QUERY_PREFIX": PREFIX}, [None] * 3),
]:
    RUNS += [
        (f"{label}, vector", env, [], base[0]),
        (f"{label}, hybrid", env, ["--hybrid"], base[1]),
        (f"{label}, hybrid (`BM25_WEIGHT=2`)", {**env, "BM25_WEIGHT": "2"}, ["--hybrid"], base[2]),
    ]
# 會影響結果的變數一律由上面的表決定, 不受外面的環境影響
CONTROLLED = ("EMBED_MODEL", "EMBED_QUERY_PREFIX", "BM25_WEIGHT", "RETRIEVAL", "CHUNK_TITLE", "DATA_DIR",
              "EMBED_BACKEND")


def run(args, env):
    clean = {k: v for k, v in os.environ.items() if k not in CONTROLLED}
    p = subprocess.run([sys.executable, *args], cwd=ROOT, env={**clean, **env, "PYTHONIOENCODING": "utf-8"},
                       stdout=subprocess.PIPE, text=True, encoding="utf-8")
    print(p.stdout, flush=True)
    if p.returncode:
        sys.exit(f"{' '.join(args)} 失敗 (exit {p.returncode})")
    return p.stdout


def group(title):
    print(f"::group::{title}" if os.environ.get("GITHUB_ACTIONS") else f"\n===== {title} =====", flush=True)


def endgroup():
    if os.environ.get("GITHUB_ACTIONS"):
        print("::endgroup::", flush=True)


def parse(out):
    """從 eval.py 的輸出取 ((原題命中, 題數), (換句話說命中, 題數), 沒中的題號)."""
    hit, total = map(int, re.search(r"hit@\d+ = (\d+)/(\d+)", out).groups())
    p_hit, p_total = map(int, re.search(r"^  paraphrase\s+(\d+)/(\d+)", out, re.M).groups())
    misses = re.findall(r"^MISS #(\d+)", out, re.M)
    return (hit - p_hit, total - p_total), (p_hit, p_total), misses


def main():
    index_info = []
    for model in (MINILM, BGE):
        group(f"index {model}")
        out = run(["rag.py", "index"], {"EMBED_MODEL": model})
        endgroup()
        index_info.append(out.strip().splitlines()[-1])

    rows, warnings = [], []
    for name, env, args, base in RUNS:
        group(f"eval {name}")
        orig, para, misses = parse(run(["eval.py", *args], env))
        endgroup()
        hit, total = orig[0] + para[0], orig[1] + para[1]
        if base is None:
            check = "-"
        elif (orig[0], para[0]) == base:
            check = "相同"
        else:
            check = f"不同 (README {base[0]} + {base[1]})"
            warnings.append(f"{name}: 得到 {orig[0]} + {para[0]}, README 是 {base[0]} + {base[1]}")
        rows.append(f"| {name} | {orig[0]}/{orig[1]} | {para[0]}/{para[1]} | {hit}/{total} = {hit / total:.2f} "
                    f"| {check} | {' '.join(misses) or '-'} |")

    table = "\n".join([
        "## 檢索 eval (hit@3)", "",
        "| 方法 | 原題 | 換句話說 | 全部 | 與 README 基準 | 沒中的題號 |",
        "|---|---|---|---|---|---|", *rows, "", *[f"- {i}" for i in index_info], ""])
    print(table)
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as f:
            f.write(table)
    for w in warnings:
        print(f"::warning::與 README 基準不同: {w}" if os.environ.get("GITHUB_ACTIONS") else f"警告: {w}")


if __name__ == "__main__":
    main()
