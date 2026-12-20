"""Проверка benchmark.xlsx и детерминированный экспорт разметки RAG v1.

Из корня проекта:
    python evaluation/retrieval/prepare_benchmark.py --check-only
    python evaluation/retrieval/prepare_benchmark.py

Нужны Python 3.10+ и openpyxl. Запуск LLM и загрузка TXT не требуются.
"""

import argparse
import csv
import hashlib
import io
import json
import sys
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import BadZipFile

from openpyxl import load_workbook
from openpyxl.utils.exceptions import InvalidFileException

ROOT = Path(__file__).resolve().parents[2]
BENCHMARK = ROOT / "evaluation" / "benchmark" / "benchmark.xlsx"
MANIFEST = ROOT / "knowledge_base" / "manifest.json"
SPLITS = {"dev": 75, "test": 25}
SCENARIOS = {
    "fact", "paraphrase", "multi_section", "multi_document",
    "exception", "version", "unanswerable", "no_rag",
}
QUERY_FIELDS = (
    "query_id", "source_id", "question", "initial_data", "task_type",
    "scenario_type", "requires_rag", "answerable", "split",
)
DOC_FIELDS = ("query_id", "doc_id", "score", "is_required")
SEC_FIELDS = ("query_id", "section_id", "score", "is_required")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def text(value):
    return "" if value is None else str(value).strip()


def number(value, allowed, where):
    # Excel может вернуть 1, 1.0 или строку "1". Дробные значения не округляем.
    for n in allowed:
        if value == n or text(value) == str(n):
            return n
    raise ValueError(f"{where}: ожидается одно из {allowed}, получено {value!r}")


def rows(book, sheet, required):
    """Читаем по названиям столбцов, чтобы порядок столбцов можно было менять."""
    require(sheet in book.sheetnames, f"Нет листа {sheet}")
    values = iter(book[sheet].values)
    header = [text(x) for x in next(values, ())]
    for name in required:
        require(header.count(name) == 1, f"{sheet}: нужен ровно один столбец {name}")
    for i, cells in enumerate(values, 2):
        if not any(text(x) for x in cells):
            continue
        row = dict(zip(header, cells))
        for name in required:
            if text(row[name]).startswith("="):
                raise ValueError(f"{sheet}!{i}, {name}: вместо формулы укажи значение")
        yield f"{sheet}!{i}", row


def read_manifest(manifest):
    documents, parent = set(), {}
    for doc in manifest["documents"]:
        did = text(doc["doc_id"])
        require(did and did not in documents, f"Пустой или повторный doc_id {did!r}")
        documents.add(did)
        for sec in doc["sections"]:
            sid = text(sec["section_id"])
            require(sid and sid not in parent, f"Пустой или повторный section_id {sid!r}")
            parent[sid] = did
    require(parent, "В манифесте нет секций")
    return documents, parent


def read_queries(book):
    queries, seen = {}, {}
    for loc, row in rows(book, "queries", QUERY_FIELDS):
        q = {field: text(row[field]) for field in QUERY_FIELDS}
        qid = q["query_id"]
        require(qid and qid not in queries, f"{loc}: пустой или повторный query_id {qid!r}")
        require(q["question"] and q["task_type"], f"{loc}: нет question или task_type")
        require(q["split"] in SPLITS, f"{loc}: неизвестная выборка {q['split']!r}")
        scenario = q["scenario_type"]
        require(scenario in SCENARIOS, f"{loc}: неизвестный сценарий {scenario!r}")
        q["source_id"] = q["source_id"] or None
        q["requires_rag"] = number(row["requires_rag"], (0, 1), loc + " requires_rag")
        if q["answerable"]:
            q["answerable"] = number(row["answerable"], (0, 1), loc + " answerable")
        else:
            q["answerable"] = None
        expected = {"no_rag": (0, None), "unanswerable": (1, 0)}.get(scenario, (1, 1))
        require((q["requires_rag"], q["answerable"]) == expected,
                f"{loc}: для {scenario} нужны (requires_rag, answerable) = {expected}")
        key = tuple(" ".join(q[k].casefold().split()) for k in ("question", "initial_data"))
        require(key not in seen, f"{loc}: вход совпадает с {seen.get(key)}")
        seen[key] = qid
        queries[qid] = q
    counts = Counter(q["split"] for q in queries.values())
    require(counts == SPLITS, f"Ожидалось {SPLITS}, получено {dict(counts)}")
    return queries


def read_qrels(book, queries, sheet, id_field, documents, parent):
    """Пара (query_id, ID источника) однозначно задаёт оценку и обязательность."""
    result = {}
    fields = DOC_FIELDS + (("section_id",) if id_field == "section_id" else ())
    for loc, row in rows(book, sheet, fields):
        qid, did, item = (text(row[k]) for k in ("query_id", "doc_id", id_field))
        require(qid in queries, f"{loc}: неизвестный query_id {qid!r}")
        require(queries[qid]["requires_rag"], f"{loc}: для {qid} поиск отключён")
        require(did in documents, f"{loc}: неизвестный документ {did!r}")
        if id_field == "section_id":
            require(parent.get(item) == did, f"{loc}: секция {item!r} не найдена в {did}")
        require((qid, item) not in result, f"{loc}: повтор пары {qid}, {item}")
        score = number(row["score"], (0, 1, 2), loc + " score")
        mandatory = number(row["is_required"], (0, 1), loc + " is_required")
        require(mandatory == int(score == 2), f"{loc}: в v1 обязательны только оценки 2")
        require(not score or queries[qid]["answerable"] == 1,
                f"{loc}: для вопроса без ответа допустимы только оценки 0")
        result[qid, item] = (score, mandatory)
    return result


def validate_levels(queries, docs, sections, parent):
    # В разметке v1 оценка документа равна максимуму по его секциям.
    derived = {}
    for (qid, sid), grade in sections.items():
        key = (qid, parent[sid])
        derived[key] = max(derived.get(key, (0, 0)), grade)
    for key in sorted(docs.keys() | derived.keys()):
        require(docs.get(key) == derived.get(key),
                f"{key}: документ {docs.get(key)}, по секциям {derived.get(key)}")
    covered = {qid for (qid, _), (_, required) in sections.items() if required}
    for qid, q in queries.items():
        if q["answerable"] == 1:
            require(qid in covered, f"{qid}: нет обязательных источников")


def make_exports(queries, docs, sections):
    # expected_result не читается. Метки из JSONL нужны только для оценки.
    lines = [json.dumps(queries[qid], ensure_ascii=False) for qid in sorted(queries)]
    files = {"queries.jsonl": ("\n".join(lines) + "\n").encode("utf-8")}
    for level, fields, labels in [
        ("documents", DOC_FIELDS, docs), ("sections", SEC_FIELDS, sections)
    ]:
        for split in SPLITS:
            stream = io.StringIO(newline="")
            writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
            writer.writerow(fields)
            for (qid, item), grade in sorted(labels.items()):
                if queries[qid]["split"] == split:
                    writer.writerow((qid, item, *grade))
            files[f"qrels/{level}/{split}.tsv"] = stream.getvalue().encode("utf-8")
    return files


def prepare_benchmark(benchmark=BENCHMARK, manifest=MANIFEST, output_dir=None, check_only=False):
    """Валидирует оба уровня до записи. Возвращает сводку и SHA-256 файлов."""
    benchmark, manifest = Path(benchmark).resolve(), Path(manifest).resolve()
    target = Path(output_dir).resolve() if output_dir else benchmark.parent
    xlsx, raw = benchmark.read_bytes(), manifest.read_bytes()
    data = json.loads(raw.decode("utf-8-sig"))
    documents, parent = read_manifest(data)
    book = load_workbook(io.BytesIO(xlsx), read_only=True, data_only=False)
    try:
        queries = read_queries(book)
        docs = read_qrels(book, queries, "documents_qrels", "doc_id", documents, parent)
        sections = read_qrels(book, queries, "sections_qrels", "section_id", documents, parent)
    finally:
        book.close()
    validate_levels(queries, docs, sections, parent)
    files = make_exports(queries, docs, sections)
    summary = {
        "schema_version": 1,
        "corpus_version": data.get("version"),
        "benchmark_sha256": hashlib.sha256(xlsx).hexdigest(),
        "manifest_sha256": hashlib.sha256(raw).hexdigest(),
        "corpus": {"documents": len(documents), "sections": len(parent)},
        "splits": {},
        "exports_sha256": {name: hashlib.sha256(b).hexdigest() for name, b in files.items()},
    }
    for split in SPLITS:
        ids = {qid for qid, row in queries.items() if row["split"] == split}
        labels = Counter(queries[qid]["answerable"] for qid in ids)
        summary["splits"][split] = {
            "queries": len(ids), "answerable": labels[1],
            "unanswerable": labels[0], "no_rag": labels[None],
            "documents_qrels": sum(qid in ids for qid, _ in docs),
            "sections_qrels": sum(qid in ids for qid, _ in sections),
        }
    if not check_only:
        files["benchmark_meta.json"] = (json.dumps(summary, ensure_ascii=False, indent=2)
                                        + "\n").encode("utf-8")
        target.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=target) as tmp:
            for name, content in files.items():
                dest = target / name
                require(dest.resolve() not in (benchmark, manifest), f"Конфликт путей {dest}")
                require(not dest.is_dir(), f"Вместо файла найдена папка {dest}")
                dest.parent.mkdir(parents=True, exist_ok=True)
                staging = Path(tmp) / name
                staging.parent.mkdir(parents=True, exist_ok=True)
                staging.write_bytes(content)
            # Каждый файл заменяется целиком. Метаданные публикуются последними.
            for name in files:
                (Path(tmp) / name).replace(target / name)
    return summary


def main():
    parser = argparse.ArgumentParser(description="Проверка и экспорт бенчмарка RAG v1")
    parser.add_argument("--benchmark", type=Path, default=BENCHMARK, help="Путь к XLSX")
    parser.add_argument("--manifest", type=Path, default=MANIFEST, help="Манифест корпуса")
    parser.add_argument("--output-dir", type=Path, help="По умолчанию каталог XLSX")
    parser.add_argument("--check-only", action="store_true", help="Проверить без записи")
    args = parser.parse_args()
    try:
        result = prepare_benchmark(**vars(args))
    except (OSError, ValueError, KeyError, TypeError, BadZipFile, InvalidFileException) as exc:
        print(f"Ошибка подготовки бенчмарка: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(result["splits"], ensure_ascii=False, indent=2))
    if args.check_only:
        print("Проверка пройдена. Файлы не записывались.")
    else:
        print("Экспорт завершён:", (args.output_dir or args.benchmark.resolve().parent).resolve())
    return 0


if __name__ == "__main__":
    sys.exit(main())
