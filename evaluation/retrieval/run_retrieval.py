"""Запуск из корня: python -m evaluation.retrieval.run_retrieval --methods tfidf --k 5

Каждый вызов поиска сохраняется в requests.tsv, даже если ответ пуст.
Все попадания сохраняются в hits.tsv. В ноутбуке используйте await run(...).
"""
import argparse
import asyncio
import csv
import hashlib
import json
import math
import platform
import sys
from contextlib import asynccontextmanager
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from project_paths import KB_DIR

EVAL = ROOT / "evaluation"
BENCH = EVAL / "benchmark"
MANIFEST = KB_DIR / "manifest.json"
METHODS = ("tfidf", "bm25", "dense", "hybrid_intersection", "hybrid")
DENSE = set(METHODS[2:])
KEY = ("query_id", "method", "requested_k")
REQUEST = KEY + ("status", "returned_count", "latency_ms", "error")
HIT = KEY + ("rank", "doc_id", "section_id", "retrieval_score")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_tsv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


def load_queries(split, ids=None):
    rows = {}
    with (BENCH / "queries.jsonl").open(encoding="utf-8-sig") as f:
        for line in f:
            if not line.strip():
                continue
            q = json.loads(line)
            if q["split"] == split and q["requires_rag"] == 1:
                if q["query_id"] in rows:
                    raise ValueError(f"Повтор query_id {q['query_id']}")
                rows[q["query_id"]] = q
    wanted = set(rows if ids is None else ids)
    if not wanted or wanted - rows.keys():
        raise ValueError(f"Нет запросов для {split} или неверные ID: {wanted - rows.keys()}")
    return {i: rows[i] for i in sorted(wanted)}


def query_text(row):
    return "\n".join(s.strip() for s in (row["question"], row.get("initial_data") or "")
                     if s.strip())


def add_options(parser):
    parser.add_argument("--split", choices=("dev", "test"), default="dev")
    parser.add_argument("--run-id", default="baseline", help="Имя эксперимента")


def run_path(split, run_id):
    if not run_id or run_id in (".", "..") or Path(run_id).name != run_id:
        raise ValueError("run_id должен быть именем каталога")
    return EVAL / "runs" / split / run_id


@asynccontextmanager
async def prepare_retriever(methods=METHODS):
    """Клиент закрывается и при неуспешном fit. Лексический режим не требует Ollama."""
    from retriever.retriever import Retriever
    connector = None
    try:
        if DENSE.intersection(methods):
            from llm_utils.llm_main import AsyncOpenAIAPIConnector
            connector = AsyncOpenAIAPIConnector(
                None, system_prompt_name=None, base_url="http://127.0.0.1:11434/v1",
                api_key="ollama")
        retriever = Retriever(embedding_connector=connector)
        await retriever.fit(dense=connector is not None)
        yield retriever
    finally:
        if connector is not None:
            await connector.client.close()


async def search_one(retriever, query, method, k):
    # В ранней версии проекта intersection есть как отдельный метод,
    # но ещё не зарегистрирован в search(). Его старые ранги могут иметь пропуски.
    if method == "hybrid_intersection" and hasattr(retriever, "hybrid_intersection"):
        raw = await retriever.hybrid_intersection(query, k)
    else:
        raw = await retriever.search(query=query, method=method, top_k=k)
    ordered = sorted(raw, key=lambda h: int(h["rank"]))
    if len(ordered) > k or len({int(h["rank"]) for h in ordered}) != len(ordered):
        raise ValueError("Некорректное число результатов или одинаковые ранги")
    hits = []
    for rank, h in enumerate(ordered, 1):
        if not math.isfinite(float(h["score"])) or int(h["rank"]) < 1:
            raise ValueError("Некорректный score или rank")
        hits.append({**h, "rank": rank, "score": float(h["score"])})
    return hits


async def get_retrieved_docs(retriever, query, top_k=5, methods=METHODS):
    """Для отладки в Jupyter: method -> упорядоченный список словарей."""
    return {m: await search_one(retriever, query, m, top_k) for m in methods}


def make_config(retriever, queries, split, methods, ks):
    packages = {}
    for pkg in ("pandas", "numpy", "razdel", "pymorphy2", "nltk", "openai"):
        try:
            packages[pkg] = version(pkg)
        except PackageNotFoundError:
            pass
    return dict(split=split, query_ids=list(queries), methods=list(methods), ks=list(ks),
                python=platform.python_version(), packages=packages,
                manifest_sha256=sha(MANIFEST), queries_sha256=sha(BENCH / "queries.jsonl"),
                retriever_sha256=sha(ROOT / "retriever/retriever.py"),
                runner_sha256=sha(Path(__file__)),
                bm25_k=retriever.bm25_k, bm25_b=retriever.bm25_b,
                embedding_model=retriever.embedding_model if DENSE.intersection(methods) else None,
                corpus_hash=retriever.get_corpus_hash())


async def collect(retriever, queries, methods, ks, folder):
    """Сохраняем отдельные реальные вызовы для каждого K, не смешиваем задержки."""
    failures = 0
    with (folder / "requests.tsv").open("w", encoding="utf-8", newline="") as rf, \
         (folder / "hits.tsv").open("w", encoding="utf-8", newline="") as hf:
        requests = csv.writer(rf, delimiter="\t", lineterminator="\n")
        hits = csv.writer(hf, delimiter="\t", lineterminator="\n")
        requests.writerow(REQUEST)
        hits.writerow(HIT)
        for qid, q in queries.items():
            text = query_text(q)
            for method in methods:
                for k in ks:
                    key = (qid, method, k)
                    started = perf_counter()
                    try:
                        result = await search_one(retriever, text, method, k)
                    except Exception as exc:
                        ms = (perf_counter() - started) * 1000
                        failures += 1
                        error = f"{type(exc).__name__}: {exc}"[:500]
                        requests.writerow((*key, "error", 0, ms, error))
                        print(key, error, file=sys.stderr)
                        continue
                    ms = (perf_counter() - started) * 1000
                    for hit in result:
                        hits.writerow((*key, hit["rank"], hit["doc_id"],
                                       hit["section_id"], hit["score"]))
                    requests.writerow((*key, "ok", len(result), ms, ""))
            hf.flush()
            rf.flush()
            print(qid, flush=True)
    return failures


async def run(split="dev", run_id="baseline", methods=METHODS, ks=(1, 3, 5, 7, 10), ids=None):
    methods, ks = tuple(dict.fromkeys(methods)), tuple(sorted(set(ks)))
    if not methods or set(methods) - set(METHODS) or not ks or min(ks) < 1:
        raise ValueError("Проверь методы и значения K")
    queries = load_queries(split, ids)
    folder = run_path(split, run_id)
    if folder.exists():
        raise FileExistsError(f"{folder} уже существует. Выбери новый --run-id")
    async with prepare_retriever(methods) as retriever:
        config = make_config(retriever, queries, split, methods, ks)
        # Прогрев не входит в метрики скорости.
        if DENSE.intersection(methods):
            await retriever.search(query="Гарантийный ремонт", method="dense", top_k=1)
        folder.mkdir(parents=True)
        (folder / "config.json").write_text(json.dumps(config, indent=2, ensure_ascii=False),
                                             encoding="utf-8")
        failures = await collect(retriever, queries, methods, ks, folder)
    print(folder)
    if failures:
        raise RuntimeError(f"Сбоев поиска: {failures}. См. requests.tsv")
    return folder


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    add_options(cli)
    cli.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS)
    cli.add_argument("--k", dest="ks", nargs="+", type=int, default=[1, 3, 5, 7, 10])
    cli.add_argument("--ids", nargs="+", help="Например Q001 Q003")
    asyncio.run(run(**vars(cli.parse_args())))
