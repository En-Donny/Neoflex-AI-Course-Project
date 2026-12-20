"""Метрики одного вопроса. qrels = {id: (score, is_required)} для ВСЕХ его источников.


"""
from math import log2, isclose
from typing import Iterable, Mapping

Qrels = Mapping[str, tuple[int, int]]


def dcg(scores):
    """Ранг начинается с 1. Первый делитель равен log2(2) = 1."""
    return sum((2 ** int(score) - 1) / log2(rank + 1)
               for rank, score in enumerate(scores, start=1))


def ndcg_k(retrieved_scores, all_scores, k):
    if k < 1:
        raise ValueError("k должно быть положительным")
    ideal = sorted(all_scores, reverse=True)[:k]
    denominator = dcg(ideal)
    return dcg(list(retrieved_scores)[:k]) / denominator if denominator else None


def rr_k(scores):
    """Для вопроса считаем RR, после усреднения по вопросам получим MRR."""
    return next((1.0 / rank for rank, grade in enumerate(scores, 1)
                 if grade >= 1), 0.0)


def calc_all_metrics(retrieved_ids: Iterable[str], qrels: Qrels, k: int) -> dict:
    """Сначала ограничиваем фактическую выдачу K позициями, затем убираем повторы.

    Для документов K — бюджет секций. Уникальных документов может быть меньше.
    Дополнительно считаем precision_returned с делением на число уникальных ID.
    Без положительных эталонов задача не входит в оценку ранжирования.
    """
    if k < 1:
        raise ValueError("k должно быть положительным")
    ids = list(dict.fromkeys(list(retrieved_ids)[:k]))
    relevant = {key for key, (score, _) in qrels.items() if score >= 1}
    required = {key for key, (_, flag) in qrels.items() if flag}
    if not relevant or not required or not required <= relevant:
        raise ValueError("Для метрик нужны положительные и обязательные qrels одного вопроса")
    missing = required.difference(ids)
    unjudged = [key for key in ids if key not in qrels]
    # Неразмеченные позиции не сдвигают ранги и пока дают нулевой вклад.
    scores = [qrels.get(key, (0, 0))[0] for key in ids]
    found = len(relevant.intersection(ids))
    return {
        "precision@k": found / k,
        "recall@k": found / len(relevant),
        "required_recall@k": len(required.intersection(ids)) / len(required),
        "all_required_hit@k": int(not missing),
        "rr@k": rr_k(scores),
        "ndcg@k": ndcg_k(scores, [v[0] for v in qrels.values()], k),
        "judged@k": (len(ids) - len(unjudged)) / len(ids) if ids else None,
        "precision_returned": found / len(ids) if ids else None,
        "returned_unique": len(ids),
        "relevant_total": len(relevant),
        "required_total": len(required),
        "missing_required": sorted(missing),
        "unjudged": unjudged,
        "ranked_ids": ids,
        "grades": scores,
    }


def evaluate_hits(hits, docs_qrels: Qrels, sections_qrels: Qrels, k: int):
    """Один и тот же top-K секций для обоих уровней, без добора документов."""
    ranked = sorted(hits, key=lambda x: int(x["rank"]))[:k]
    return {
        "docs": calc_all_metrics([h["doc_id"] for h in ranked], docs_qrels, k),
        "sections": calc_all_metrics([h["section_id"] for h in ranked], sections_qrels, k),
    }


if __name__ == "__main__":
    # Регрессия Q001: два пункта A, затем два неразмеченных документа и B.
    gold = {"A": (2, 1), "B": (1, 0), "C": (1, 0), "D": (0, 0)}
    result = calc_all_metrics(["A", "A", "X", "Y", "B"], gold, 5)
    assert result["grades"] == [2, 0, 0, 1]
    assert result["required_recall@k"] == result["all_required_hit@k"] == 1
    assert isclose(result["ndcg@k"], 0.8304853296300547)
    assert rr_k([]) == rr_k([0, 0]) == 0
    assert calc_all_metrics([], gold, 5)["ndcg@k"] == 0
    assert calc_all_metrics(["X", "D"], gold, 5)["judged@k"] == 0.5
    assert isclose(ndcg_k([2, 2, 0, 0, 1], [2, 2, 1, 1, 1, 1, 0], 5), 0.850140288426797)
    print("Проверки metrics.py пройдены")
