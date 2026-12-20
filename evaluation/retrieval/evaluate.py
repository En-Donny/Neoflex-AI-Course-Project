"""Офлайн-оценка сохранённой выдачи. Не требует запущенной Ollama.

python -m evaluation.retrieval.evaluate --split dev --run-id baseline
"""
import argparse
import json
import math
from collections import defaultdict
from itertools import product
from pathlib import Path
from statistics import mean

import pandas as pd
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

if __package__:
    from .metrics import evaluate_hits
    from .run_retrieval import BENCH, MANIFEST, EVAL, add_options, load_queries, read_tsv, run_path, sha
else:
    from metrics import evaluate_hits
    from run_retrieval import BENCH, MANIFEST, EVAL, add_options, load_queries, read_tsv, run_path, sha

METRICS = ["precision@k", "recall@k", "required_recall@k", "all_required_hit@k",
           "rr@k", "ndcg@k", "judged@k", "precision_returned", "returned_unique"]


def load_gold(split="dev"):
    """gold[level][query_id][source_id] -> (score, is_required)."""
    gold = {}
    for level, field in (("docs", "doc_id"), ("sections", "section_id")):
        path = BENCH / "qrels" / ("documents" if level == "docs" else level) / f"{split}.tsv"
        labels = defaultdict(dict)
        for row in read_tsv(path):
            qid, item = row["query_id"], row[field]
            grade = int(row["score"]), int(row["is_required"])
            if item in labels[qid] or grade not in {(0, 0), (1, 0), (2, 1)}:
                raise ValueError(f"Недопустимая разметка {path}: {qid}, {item}")
            labels[qid][item] = grade
        gold[level] = labels
    return gold


def load_run(split, run_id):
    """Проверяем полноту эксперимента. Нулевая выдача и потерянный запрос различаются."""
    folder = run_path(split, run_id)
    cfg = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    if (cfg["split"] != split or cfg["manifest_sha256"] != sha(MANIFEST)
            or cfg["queries_sha256"] != sha(BENCH / "queries.jsonl")):
        raise ValueError("Запросы, манифест или split изменились. Нужен соответствующий прогон")
    queries = load_queries(split, cfg["query_ids"])
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    parents = {s["section_id"]: d["doc_id"] for d in manifest["documents"] for s in d["sections"]}
    expected = set(product(queries, cfg["methods"], cfg["ks"]))

    def key(row):
        return row["query_id"], row["method"], int(row["requested_k"])

    requests = {}
    for row in read_tsv(folder / "requests.tsv"):
        group = key(row)
        if group in requests or group not in expected or row["status"] not in ("ok", "error"):
            raise ValueError(f"Ошибка журнала запросов: {group}")
        ms = float(row["latency_ms"])
        if not math.isfinite(ms) or ms < 0:
            raise ValueError(f"Некорректная задержка: {group}")
        requests[group] = dict(row, requested_k=group[2], latency_ms=ms,
                               returned_count=int(row["returned_count"]))
    if expected != set(requests):
        raise ValueError(f"Прогон неполный, отсутствует {len(expected - set(requests))} вызовов")
    groups = {g: [] for g in requests}
    for row in read_tsv(folder / "hits.tsv"):
        group = key(row)
        if group not in groups or parents.get(row["section_id"]) != row["doc_id"]:
            raise ValueError(f"Неизвестный запрос или источник: {row}")
        score = float(row["retrieval_score"])
        if not math.isfinite(score):
            raise ValueError(f"Некорректный score: {group}")
        groups[group].append(dict(row, rank=int(row["rank"]), retrieval_score=score))
    for group, hits in groups.items():
        req = requests[group]
        hits.sort(key=lambda hit: hit["rank"])
        if (len(hits) != req["returned_count"] or len(hits) > group[2]
                or [x["rank"] for x in hits] != list(range(1, len(hits) + 1))
                or (req["status"] == "error" and hits)):
            raise ValueError(f"Проверь ранги, статус и длину выдачи: {group}")
    return queries, requests, groups


def summarize(rows, keys):
    if not rows:
        return []
    data = pd.DataFrame(rows)
    agg = data.groupby(keys, sort=True, dropna=False)
    result = agg[METRICS].mean().rename(columns={"rr@k": "mrr@k"})
    result.insert(0, "n", agg.size())
    return result.reset_index().to_dict("records")


def write_book(path, sheets, editable=()):
    """Оформление отчёта. Тексты из корпуса и вопросов записываются как строки."""
    from openpyxl import Workbook
    from openpyxl.worksheet.datavalidation import DataValidation

    wb = Workbook()
    wb.remove(wb.active)
    wide = {"question", "initial_data", "text", "note", "error", "missing_required",
            "ranked_ids", "unjudged", "value", "section_ids"}
    for name, (rows, headers) in sheets.items():
        ws = wb.create_sheet(name)
        ws.freeze_panes = "B2"
        ws.append(headers)
        for cell in ws[1]:
            cell.font = Font(bold=True, color="FFFFFF")
            cell.fill = PatternFill("solid", fgColor="193853")
        for entry in rows:
            values = []
            for h in headers:
                val = entry.get(h)
                if isinstance(val, list):
                    val = " | ".join(map(str, val))
                if isinstance(val, float) and not math.isfinite(val):
                    val = None
                values.append(val)
            ws.append(values)
        for j, h in enumerate(headers, 1):
            col = get_column_letter(j)
            width = 78 if h == "text" else 44 if h in wide else max(17, len(h) + 4)
            ws.column_dimensions[col].width = width
            if h == "score" and name in editable and rows:
                rule = DataValidation(type="list", formula1='"0,1,2"', allow_blank=True)
                rule.showErrorMessage = True
                ws.add_data_validation(rule)
                rule.add(f"{col}2:{col}{len(rows)+1}")
        for i, cells in enumerate(ws.iter_rows(min_row=2), 2):
            line_count = 1
            for cell, h in zip(cells, headers):
                if isinstance(cell.value, str):
                    cell.data_type = "s"
                    if h in wide:
                        width = ws.column_dimensions[cell.column_letter].width
                        line_count = max(line_count, sum(1 + int(len(t) / (width * .85))
                                                         for t in cell.value.splitlines()))
                if isinstance(cell.value, float):
                    cell.number_format = "0.000000"
                cell.alignment = Alignment(vertical="center", wrap_text=h in wide)
                color = "FFF2C9" if name in editable and h in ("score", "note") else (
                    "EDF5F9" if i % 2 == 0 else "FFFFFF")
                cell.fill = PatternFill("solid", fgColor=color)
            ws.row_dimensions[i].height = min(405, 17 * line_count + 5)
        ws.auto_filter.ref = ws.dimensions
    path.parent.mkdir(parents=True, exist_ok=True)
    wb.save(path)


def evaluate(split="dev", run_id="baseline"):
    queries, requests, groups = load_run(split, run_id)
    gold = load_gold(split)
    rows, negatives, errors, timing = [], [], [], []
    for group, req in requests.items():
        qid, method, k = group
        q, hits = queries[qid], groups[group]
        if req["status"] == "error":
            errors.append(req)
            continue
        base = dict(query_id=qid, method=method, k=k, scenario_type=q["scenario_type"])
        duplicates = len(hits) - len({h["section_id"] for h in hits})
        if q["answerable"] == 0:
            negatives.append(dict(**base, returned=len(hits),
                                  top_score=hits[0]["retrieval_score"] if hits else None,
                                  section_ids=[h["section_id"] for h in hits]))
            continue
        scores = evaluate_hits(hits, gold["docs"][qid], gold["sections"][qid], k)
        for level, values in scores.items():
            rows.append(dict(**base, level=level, duplicate_sections=duplicates, **values))
    for method, k in sorted({g[1:] for g in requests}):
        batch = [r for g, r in requests.items() if g[1:] == (method, k)]
        ok = [r["latency_ms"] for r in batch if r["status"] == "ok"]
        timing.append(dict(method=method, k=k, calls=len(batch), errors=len(batch)-len(ok),
                           mean_ms=mean(ok) if ok else None,
                           median_ms=pd.Series(ok, dtype=float).median() if ok else None,
                           p95_ms=pd.Series(ok, dtype=float).quantile(.95) if ok else None))

    keys = ["level", "method", "k"]
    summary = summarize(rows, keys)
    by_scenario = summarize(rows, keys + ["scenario_type"])
    columns = ["query_id", "method", "k", "scenario_type", "level", *METRICS,
               "required_total", "relevant_total", "duplicate_sections", "ranked_ids",
               "grades", "missing_required", "unjudged"]
    stats = ["n", *["mrr@k" if key == "rr@k" else key for key in METRICS]]
    folder = run_path(split, run_id)
    info = {"split": split, "run_id": run_id, "errors": len(errors),
            "ranking_questions": sum(q["answerable"] == 1 for q in queries.values()),
            "policy": "Без разметки вклад 0. Документы внутри K секций, precision@k делится на K.",
            "status": "Неполный прогон, см. errors" if errors else "Без сбоев поиска"}
    for file in [folder/"config.json", folder/"requests.tsv", folder/"hits.tsv",
                 BENCH/"qrels"/"documents"/f"{split}.tsv", BENCH/"qrels"/"sections"/f"{split}.tsv",
                 Path(__file__), Path(__file__).with_name("metrics.py")]:
        info[f"sha256 {file.parent.name}/{file.name}"] = sha(file)
    sheets = {
        "summary": (summary, keys + stats),
        "by_scenario": (by_scenario, keys + ["scenario_type"] + stats),
        "by_query": (rows, columns),
        "misses": ([r for r in rows if r["missing_required"]], columns),
        "unanswerable": (negatives, ["query_id", "method", "k", "scenario_type",
                                     "returned", "top_score", "section_ids"]),
        "latency": (timing, list(timing[0])),
        "errors": (errors, list(next(iter(requests.values())))),
        "metadata": ([dict(key=k, value=v) for k, v in info.items()], ["key", "value"]),
    }
    out = EVAL / "results" / "retrieval" / split / run_id / "metrics.xlsx"
    write_book(out, sheets)
    print(f"{out}\nОшибок поиска: {len(errors)}. В средние входят только успешные вызовы.")
    return out


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    add_options(cli)
    evaluate(**vars(cli.parse_args()))
