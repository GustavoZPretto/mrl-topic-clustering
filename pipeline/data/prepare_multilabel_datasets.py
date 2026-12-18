"""Builds the two multi-label corpora added to the experiment, as local JSONL files.

  - MultiEURLEX (Portuguese, `dev` split, EuroVoc level_1 domains): long legal documents.
    Source: coastalcph/multi_eurlex on the HF Hub (raw tar.gz, contains all 23 languages).
  - Reuters-21578 (ModApte split via NLTK, 90 topics): classic English newswire corpus.

Each record keeps the full label set (`labels`) and a single `primary_label` used by
the experiment's homogeneity metric: the label of the document that is most frequent
across the whole corpus (ties broken alphabetically).

Usage (from the pipeline/ folder): python data/prepare_multilabel_datasets.py
"""

from __future__ import annotations

import json
import os
import re
import tarfile
import urllib.request
from collections import Counter
from pathlib import Path

_TCC_ROOT = Path(os.environ.get("MRL_DATA_ROOT", Path(__file__).resolve().parent.parent.parent / "dados"))
MULTIEURLEX_OUT = _TCC_ROOT / "multi-eurlex-pt" / "multieurlex_pt_dev.jsonl"
REUTERS_OUT = _TCC_ROOT / "reuters21578" / "reuters21578_modapte.jsonl"

EUROVOC_URL = "http://publications.europa.eu/resource/authority/eurovoc/{}"


def _primary_labels(label_sets: list[list[str]]) -> list[str]:
    freq = Counter(label for labels in label_sets for label in labels)
    return [min(labels, key=lambda lab: (-freq[lab], lab)) for labels in label_sets]


def _write_jsonl(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        for record in records:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(f"wrote {len(records)} records -> {path}")


def _eurovoc_domain_name(concept_id: str) -> str:
    request = urllib.request.Request(
        EUROVOC_URL.format(concept_id), headers={"Accept": "application/rdf+xml"}
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        body = response.read().decode("utf-8")
    match = re.search(r'prefLabel xml:lang="en">([^<]+)<', body)
    return match.group(1).strip() if match else concept_id


def prepare_multieurlex_pt(language: str = "pt", split_file: str = "dev.jsonl") -> None:
    from huggingface_hub import hf_hub_download

    archive = hf_hub_download("coastalcph/multi_eurlex", "data/multi_eurlex.tar.gz", repo_type="dataset")
    rows: list[dict] = []
    # Sequential gzip stream: the tarball interleaves all splits/languages, no random access.
    with tarfile.open(archive, "r|gz") as tar:
        for member in tar:
            if not member.isfile() or Path(member.name).name != split_file:
                continue
            handle = tar.extractfile(member)
            for line in handle:
                data = json.loads(line)
                text = (data["text"].get(language) or "").strip()
                labels = data["eurovoc_concepts"]["level_1"]
                if text and labels:
                    rows.append({"celex_id": data["celex_id"], "text": text, "label_ids": labels})
            break

    names = {cid: _eurovoc_domain_name(cid) for cid in sorted({c for r in rows for c in r["label_ids"]})}
    for row in rows:
        row["labels"] = sorted(names[c] for c in row.pop("label_ids"))
    for row, primary in zip(rows, _primary_labels([r["labels"] for r in rows])):
        row["primary_label"] = primary
    _write_jsonl(MULTIEURLEX_OUT, rows)


def prepare_reuters() -> None:
    import nltk

    nltk.download("reuters", quiet=True)
    from nltk.corpus import reuters

    rows: list[dict] = []
    for fileid in reuters.fileids():
        text = re.sub(r"\s+", " ", reuters.raw(fileid)).strip()
        labels = sorted(reuters.categories(fileid))
        if text and labels:
            rows.append(
                {"fileid": fileid, "split": fileid.split("/")[0], "text": text, "labels": labels}
            )
    for row, primary in zip(rows, _primary_labels([r["labels"] for r in rows])):
        row["primary_label"] = primary
    _write_jsonl(REUTERS_OUT, rows)


if __name__ == "__main__":
    prepare_reuters()
    prepare_multieurlex_pt()
