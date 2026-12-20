"""Слепая доразметка по объединению всех методов и K одного прогона.

python -m evaluation.retrieval.prepare_pool --split dev --run-id baseline
Существующую разметку и предыдущие таблицы с ручными правками не меняет.
"""
import argparse
import hashlib
import json
from pathlib import Path

if __package__:
    from .evaluate import load_gold, load_run, write_book
    from .run_retrieval import EVAL, MANIFEST, add_options
else:
    from evaluate import load_gold, load_run, write_book
    from run_retrieval import EVAL, MANIFEST, add_options


def corpus():
    """Восстанавливаем точный текст пункта из TXT, защищаемся от старых смещений."""
    docs, sections = {}, {}
    for doc in json.loads(MANIFEST.read_text(encoding="utf-8"))["documents"]:
        text = (MANIFEST.parent / doc["path"]).read_text(encoding="utf-8")
        if hashlib.sha256(text.encode("utf-8")).hexdigest() != doc["sha256"]:
            raise ValueError(f"Документ изменился: {doc['doc_id']}. Проверь manifest.json")
        docs[doc["doc_id"]] = doc
        for sec in doc["sections"]:
            sections[sec["section_id"]] = (sec["heading"], text[sec["start"]:sec["end"]])
    return docs, sections


def prepare_pool(split="dev", run_id="baseline", output=None):
    out = Path(output) if output else EVAL / "results" / "retrieval" / split / run_id / "pool.xlsx"
    if out.exists():
        raise FileExistsError(f"Файл уже есть: {out}. Укажи другое имя через --output")
    queries, requests, groups = load_run(split, run_id)
    gold = load_gold(split)
    docs, sections = corpus()
    candidates = set()
    for (qid, method, k), hits in groups.items():
        for h in hits:
            did, sid = h["doc_id"], h["section_id"]
            # Оценка 0 — полноценная разметка, проверяем членство, а не истинность.
            if sid not in gold["sections"][qid]:
                candidates.add((qid, did, sid))
    pending, documents = [], {}
    for qid, did, sid in sorted(candidates):
        q, doc = queries[qid], docs[did]
        context = dict(query_id=qid, question=q["question"], initial_data=q["initial_data"],
                       doc_id=did, title=doc["title"], status=doc["status"])
        heading, text = sections[sid]
        pending.append(dict(**context, section_id=sid, heading=heading, text=text))
        if did not in gold["docs"][qid]:
            documents.setdefault((qid, did), dict(**context, section_ids=[]))["section_ids"].append(sid)
    count_errors = sum(row["status"] == "error" for row in requests.values())
    guide = [
        f"Выборка {split}. Вопросов с поиском: {len(queries)}. Сбоев: {count_errors}.",
        f"Новых пар вопрос–секция: {len(pending)}. Новых пар вопрос–документ: {len(documents)}.",
        "Методы, позиции и оценки ретриверов скрыты. Одна строка на пару. Пустая оценка означает, что проверка ещё не выполнена.",
        "На листе sections заполни score. 2 — обязательное основание, 1 — полезное дополнение, 0 — нерелевантный пункт. В note можно записать обоснование.",
        "Перенеси проверенные строки в sections_qrels исходной книги. Для score=2 задай is_required=1, иначе 0. Не переноси пустые оценки.",
        "Лист documents содержит только новые документы. На documents_qrels добавь их и обнови уже размеченные документы по максимуму всех старых и новых оценок секций для каждой пары. Проверь is_required.",
        "Если для вопроса без ответа нашёлся положительный источник, пересмотри разметку вопроса. Изменение queries.jsonl потребует нового запуска поиска.",
        "Сохрани отдельную версию benchmark.xlsx. Повтори prepare_benchmark.py, затем evaluate.py. Прежний metrics.xlsx будет заменён, при необходимости сохрани его копию.",
    ]
    common = ["query_id", "question", "initial_data", "doc_id", "title", "status"]
    write_book(out, {
        "sections": (pending, common + ["section_id", "heading", "text", "score", "note"]),
        "documents": (list(documents.values()), common + ["section_ids"]),
        "README": ([{"text": line} for line in guide], ["text"]),
    }, editable={"sections"})
    print(out, len(pending), "новых секций для проверки,", len(documents), "новых пар с документами")
    return out


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    add_options(cli)
    cli.add_argument("--output", type=Path, help="Новое имя файла .xlsx")
    prepare_pool(**vars(cli.parse_args()))
