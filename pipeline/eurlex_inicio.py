"""Where the 512-token window falls in MultiEURLEX acts (Appendix F of the thesis).

For each act: tokens of the title (text before the enacting formula, e.g. "A COMISSÃO EUROPEIA,"), tokens until the
first article ("Artigo 1.o") and total tokens, with the Qwen3-Embedding tokenizer. Writes
`resultados/eda/eurlex_inicio_docs.csv` (one row per act) and `resultados/eda/eurlex_inicio_resumo.csv` (per
primary label). Run from `pipeline/` with the `tcc` env.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

import pandas as pd
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parent
SRC = Path(os.environ.get("MRL_DATA_ROOT", ROOT.parent / "dados")) / "multi-eurlex-pt" / "multieurlex_pt_dev.jsonl"
OUT = ROOT / "resultados" / "eda"
LIMIT = 512
AUTHORITY = re.compile(r"^(A|O|OS|AS) [A-ZÇÃÉÍÓÚÂÊÕ ]{5,}")
FIRST_ARTICLE = re.compile(r"^Artigo 1\.?\s*o?\b|^Artigo único", re.MULTILINE)


def main() -> None:
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-Embedding-0.6B")
    n_tokens = lambda s: len(tok(s, add_special_tokens=False)["input_ids"])
    rows = []
    for line in SRC.read_text(encoding="utf-8").splitlines():
        doc = json.loads(line)
        text = doc["text"]
        lines = text.split("\n")
        cut = next((i for i, l in enumerate(lines[:15]) if AUTHORITY.match(l.strip())), None)
        title = " ".join(lines[:cut]) if cut else ""
        art = FIRST_ARTICLE.search(text)
        rows.append({
            "celex_id": doc["celex_id"],
            "primary_label": doc["primary_label"],
            "title": title,
            "title_tokens": n_tokens(title) if title else None,
            "tokens_to_article_1": n_tokens(text[: art.start()]) if art else None,
            "total_tokens": n_tokens(text),
        })
    docs = pd.DataFrame(rows)
    docs["title_in_window"] = docs.title_tokens.notna() & (docs.title_tokens <= LIMIT)
    docs["article_in_window"] = docs.tokens_to_article_1.notna() & (docs.tokens_to_article_1 < LIMIT)
    docs["truncated"] = docs.total_tokens > LIMIT
    OUT.mkdir(parents=True, exist_ok=True)
    docs.to_csv(OUT / "eurlex_inicio_docs.csv", index=False)

    summary = (
        docs.groupby("primary_label")
        .agg(
            n=("celex_id", "size"),
            title_tokens_median=("title_tokens", "median"),
            title_in_window_pct=("title_in_window", lambda s: 100 * s.mean()),
            article_in_window_pct=("article_in_window", lambda s: 100 * s.mean()),
            truncated_pct=("truncated", lambda s: 100 * s.mean()),
        )
        .sort_values("n", ascending=False)
        .reset_index()
    )
    total = pd.DataFrame([{
        "primary_label": "Todos", "n": len(docs), "title_tokens_median": docs.title_tokens.median(),
        "title_in_window_pct": 100 * docs.title_in_window.mean(),
        "article_in_window_pct": 100 * docs.article_in_window.mean(), "truncated_pct": 100 * docs.truncated.mean(),
    }])
    pd.concat([summary, total], ignore_index=True).to_csv(OUT / "eurlex_inicio_resumo.csv", index=False)
    print(pd.concat([summary, total], ignore_index=True).round(1).to_string())


if __name__ == "__main__":
    main()
