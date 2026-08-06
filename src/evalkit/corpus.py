"""SciFact loading. TS equivalent: loadJsonl / loadQrels in 02-hybrid.ts"""

import json
from dataclasses import dataclass
from pathlib import Path

DATA = Path(__file__).parent.parent / "data"


@dataclass(frozen=True)
class Doc:
    id: str
    title: str
    text: str

    @property
    def full(self) -> str:
        return f"{self.title} {self.text}"


@dataclass(frozen=True)
class Query:
    id: str
    text: str


def load_corpus() -> list[Doc]:
    with open(DATA / "corpus.jsonl") as f:
        return [
            Doc(id=d["_id"], title=d["title"], text=d["text"])
            for d in (json.loads(line) for line in f if line.strip())
        ]


def load_queries() -> list[Query]:
    with open(DATA / "queries.jsonl") as f:
        return [
            Query(id=q["_id"], text=q["text"])
            for q in (json.loads(line) for line in f if line.strip())
        ]


def load_qrels() -> dict[str, set[str]]:
    """query_id -> set of relevant doc_ids. Skips non-positive judgments."""
    qrels: dict[str, set[str]] = {}
    with open(DATA / "qrels" / "test.tsv") as f:
        next(f)  # header
        for line in f:
            if not line.strip():
                continue
            qid, doc_id, score = line.split("\t")
            if int(score) <= 0:
                continue
            qrels.setdefault(qid, set()).add(doc_id)
    return qrels
