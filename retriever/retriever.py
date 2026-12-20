import json
import hashlib
import re
from pathlib import Path
import numpy as np
import pandas as pd
from razdel import tokenize
import pymorphy2
from nltk.corpus import stopwords
from collections import Counter
from functools import lru_cache
from tqdm.asyncio import tqdm_asyncio
import asyncio
from project_paths import KB_DIR, CACHE_DIR

# -------------------------
# 1) Морфология и токенизация
# -------------------------
morph = pymorphy2.MorphAnalyzer()

semaphore = asyncio.Semaphore(5)



class Retriever:

    def __init__(
        self,
        embedding_connector=None,
        embedding_model="qwen3-embedding:0.6b",
        base_path: str | Path = KB_DIR,
        cache_dir: str | Path = CACHE_DIR,
        bm25_k: float = 1.5,
        bm25_b: float = 0.75
    ):

        self.base = Path(base_path).resolve()

        self.cache_dir = Path(cache_dir).resolve()

        self.manifest_path = (
            self.base / "manifest.json"
        )

        if bm25_k < 0:
            raise ValueError("bm25_k must be non-negative")

        if not 0 <= bm25_b <= 1:
            raise ValueError("bm25_b must be between 0 and 1")

        self.bm25_k = bm25_k
        self.bm25_b = bm25_b


        if not self.manifest_path.is_file():
            raise FileNotFoundError(
                f"Manifest not found: {self.manifest_path}"
            )

        self.docs = json.loads(
            self.manifest_path.read_text(encoding="utf-8")
        )["documents"]

        self.raw_stops = stopwords.words("russian")

        self.stop_words = {
            self.normalize_ru(w)
            for w in self.raw_stops
        }

        protected_words = {
            "не", "ни", "нет", "без",
            "если", "только", "до", "после",
            "при", "кроме", "или", "можно", "нельзя"
        }

        self.stop_words -= {
            self.normalize_ru(w)
            for w in protected_words
        }

        self.docs_secs = None
        self.word_counts = None

        self.section_list = []
        self.vocabulary = []

        self.docs_count = 0
        self.mean_docs_len = 0

        self.idf_vector = None
        self.tfidf_matrix = None
        self.bm25_matrix = None

        self.embedding_model = embedding_model
        self.embedding_connector = embedding_connector
        self.embedding_batch = 32
        self.corpus_embeddings = None
        self.corpus_embeddings_path = None

    def read_manifest(self):

        return json.loads(
            self.manifest_path.read_text(
                encoding="utf-8"
            )
        )["documents"]

    def get_corpus_hash(self):

        sections = list(zip(
            self.docs_secs["doc_section"].tolist(),
            self.docs_secs["content"].tolist()
        ))

        payload = json.dumps(
            {
                "model": self.embedding_model,
                "sections": sections
            },
            ensure_ascii=False
        )

        return hashlib.sha256(
            payload.encode("utf-8")
        ).hexdigest()


    async def get_embeddings(self, texts: list[str]):
        return np.array(
            await self.embedding_connector.embeddings(
                model=self.embedding_model,
                texts=texts
        ),
        dtype=np.float32
    )

    async def process_batch(self, batch):
        async with semaphore:
            return await self.get_embeddings(batch)

    async def create_corpus_embeddings(self):
        if self.docs_secs is None:
            raise RuntimeError(
                "Call section_division() first"
            )

        list_texts = self.docs_secs["content"].values.tolist()
        batches = [list_texts[i: i + self.embedding_batch] for i in range(0, len(list_texts), self.embedding_batch)]

        results = await tqdm_asyncio.gather(
            *[
                self.process_batch(batch)
                for batch in batches
            ]
        )

        embeddings = np.vstack(results)
        self.corpus_embeddings = embeddings
        norms = np.linalg.norm(
            self.corpus_embeddings,
            axis=1,
            keepdims=True
        )
        self.corpus_embeddings = np.divide(
            self.corpus_embeddings,
            norms,
            out=np.zeros_like(self.corpus_embeddings),
            where=norms != 0
        )      

        np.save(self.corpus_embeddings_path, self.corpus_embeddings)
            


    @staticmethod
    @lru_cache(maxsize=100_000)
    def normalize_ru(word: str) -> str:
        """
        Лемматизация через PyMorphy2.
        """
        word = word.lower().replace("ё", "е")
        return morph.parse(word)[0].normal_form


    def text_preproc_ru(self, text: str) -> str:
        """
        Токенизация Razdel -> очистка -> лемматизация -> строка токенов.
        """
        text = "" if text is None else str(text)

        out = []

        for t in tokenize(text):
            w = t.text.lower().replace("ё", "е")

            if not any(char.isalnum() for char in w):
                continue
            # оставляем только слова/смешанные токены с кириллицей или латиницей
            if re.fullmatch(r"[а-яё]+", w):
                lemma = self.normalize_ru(w)
            else:
                lemma = w

            if lemma in self.stop_words:
                continue

            out.append(lemma)
            # out.append(w)

        return " ".join(out)


    def word_counter(self) -> pd.DataFrame:

        if self.docs_secs is None:
            raise RuntimeError(
                "Call section_division() first"
            )

        rows = []

        for row in self.docs_secs.itertuples(index=False):

            counts = Counter(row.content_tokens)

            for term, count in counts.items():

                rows.append({
                    "doc": row.doc,
                    "doc_section": row.doc_section,
                    "term": term,
                    "count": count
                })

        self.word_counts = pd.DataFrame(rows)

        self.section_list = (
            self.docs_secs["doc_section"].to_numpy()
        )

        self.vocabulary = (
            self.word_counts["term"].unique()
        )

        self.docs_count = len(self.section_list)

        return self.word_counts


    def prepare_tf_idf_and_bm_25(
        self,
        smooth_idf=True
    ) -> pd.DataFrame:

        if self.word_counts is None:
            raise RuntimeError(
                "Call word_counter() first"
            )

        term_counts = self.word_counts.copy()

        if term_counts.empty:
            raise ValueError("Empty vocabulary")

        term_counts["count"] = (
            term_counts["count"].astype(float)
        )

        # Длина каждой секции
        term_counts["count_of_terms_in_d"] = (
            term_counts.groupby("doc_section")["count"]
            .transform("sum")
        )

        # Средняя длина секций
        self.mean_docs_len = (
            term_counts["count"].sum() /
            self.docs_count
        )

        # Количество секций, содержащих слово
        term_counts["df"] = (
            term_counts.groupby("term")["doc_section"]
            .transform("nunique")
        )

        # TF-IDF
        term_counts["tf"] = (
            term_counts["count"] /
            term_counts["count_of_terms_in_d"]
        )

        if smooth_idf:
            term_counts["idf"] = np.log(
                (self.docs_count + 1) /
                (term_counts["df"] + 1)
            ) + 1

        else:
            term_counts["idf"] = np.log(
                self.docs_count /
                term_counts["df"]
            ) + 1

        term_counts["tf_idf"] = (
            term_counts["tf"] *
            term_counts["idf"]
        )

        # BM25
        k1 = self.bm25_k
        b = self.bm25_b

        doc_len = term_counts["count_of_terms_in_d"]
        freq = term_counts["count"]

        term_counts["bm25_tf"] = (
            freq * (k1 + 1) /
            (
                freq +
                k1 * (
                    1 - b +
                    b * doc_len / self.mean_docs_len
                )
            )
        )

        term_counts["bm25_idf"] = np.log1p(
            (self.docs_count - term_counts["df"] + 0.5) /
            (term_counts["df"] + 0.5)
        )

        term_counts["bm25"] = (
            term_counts["bm25_tf"] *
            term_counts["bm25_idf"]
        )

        self.word_counts = term_counts

        self.term_index = {
            word: idx
            for idx, word in enumerate(self.vocabulary)
        }

        return term_counts


    def prepare_tfidf_bm25_matrix(self):

        if self.word_counts is None:
            raise RuntimeError(
                "Word counts are not initialized"
            )

        def build_matrix(column):

            return (
                self.word_counts
                .pivot(
                    index="doc_section",
                    columns="term",
                    values=column
                )
                .reindex(
                    index=self.section_list,
                    columns=self.vocabulary
                )
                .fillna(0)
                .to_numpy(dtype=np.float64)
            )

        self.tfidf_matrix = build_matrix("tf_idf")

        self.bm25_matrix = build_matrix("bm25")

        self.idf_vector = (
            self.word_counts
            .drop_duplicates("term")
            .set_index("term")["idf"]
            .reindex(self.vocabulary)
            .to_numpy(dtype=float)
        )

        norms = np.linalg.norm(
            self.tfidf_matrix,
            axis=1,
            keepdims=True
        )

        self.tfidf_matrix = np.divide(
            self.tfidf_matrix,
            norms,
            out=np.zeros_like(self.tfidf_matrix),
            where=norms != 0
        )


    def section_division(self) -> pd.DataFrame:

        rows = []

        for doc in self.docs:

            content = (
                self.base / doc["path"]
            ).read_text(encoding="utf-8")

            actual_hash = hashlib.sha256(
                content.encode("utf-8")
            ).hexdigest()

            if actual_hash != doc["sha256"]:
                raise ValueError(
                    f"Document {doc['doc_id']} "
                    "does not match manifest"
                )

            common_sections_part = (
                f'{doc["type"]} {doc["code"]}. '
                f'Редакция {doc["revision"]}.\n'
                f'{doc["title"]}\n'
            )

            for sec in doc["sections"]:

                section_text = content[
                    sec["start"]:sec["end"]
                ]

                rows.append({
                    "doc": doc["doc_id"],
                    "doc_section": sec["section_id"],
                    "title": doc["title"],
                    "heading": sec["heading"],
                    "status": doc["status"],
                    "revision": doc["revision"],
                    "department": doc["department"],
                    "section_text": section_text,
                    "content": common_sections_part + section_text
                })

        self.docs_secs = pd.DataFrame(rows)

        self.docs_secs["preproc_content"] = (
            self.docs_secs["content"]
            .map(self.text_preproc_ru)
        )

        self.docs_secs["content_tokens"] = (
            self.docs_secs["preproc_content"]
            .str.split()
        )

        return self.docs_secs


    async def load_or_build_embeddings(self):

        if self.embedding_connector is None:
            raise RuntimeError(
                "Embedding connector is required"
            )

        self.cache_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        corpus_hash = self.get_corpus_hash()

        self.corpus_embeddings_path = (
            self.cache_dir / f"{corpus_hash}.npy"
        )

        if self.corpus_embeddings_path.is_file():

            try:
                embeddings = np.load(
                    self.corpus_embeddings_path,
                    allow_pickle=False
                )

                if (
                    embeddings.ndim != 2 or
                    embeddings.shape[0] != len(self.docs_secs)
                ):
                    raise ValueError(
                        "Incorrect embedding matrix shape"
                    )

                self.corpus_embeddings = embeddings

                return

            except (ValueError, OSError, EOFError):
                pass

        await self.create_corpus_embeddings()
        

    async def fit(self, smooth_idf=True, dense=False):

        self.tfidf_matrix = None
        self.bm25_matrix = None
        self.idf_vector = None

        self.corpus_embeddings = None
        self.corpus_embeddings_path = None

        self.docs = self.read_manifest()

        self.section_division()

        if dense:
            await self.load_or_build_embeddings()

        self.word_counter()

        self.prepare_tf_idf_and_bm_25(
            smooth_idf=smooth_idf
        )

        self.prepare_tfidf_bm25_matrix()

        return self


    def get_top_k(self, scores, top_k):

        if top_k <= 0:
            raise ValueError("top_k must be positive")

        valid_indices = np.flatnonzero(scores > 0)

        order = np.argsort(
            -scores[valid_indices],
            kind="stable"
        )

        return valid_indices[order[:top_k]]


    def get_results(self, scores, top_k):

        top_indices = self.get_top_k(scores, top_k)

        results = []

        for rank, idx in enumerate(top_indices, start=1):

            section = self.docs_secs.iloc[idx]

            results.append({
                "rank": rank,
                "doc_id": section["doc"],
                "section_id": section["doc_section"],
                "status": section["status"],
                "score": float(scores[idx]),
                "text": section["content"]
            })

        return results


    def search_tfidf(self, query_vector, top_k):
        if self.tfidf_matrix is None:
            raise RuntimeError("Retrieval matrices are not initialized")

        query_tfidf = query_vector * self.idf_vector

        query_norm = np.linalg.norm(query_tfidf)

        if query_norm > 0:
            query_tfidf /= query_norm

        tfidf_scores = (
            self.tfidf_matrix @ query_tfidf
        )
        return self.get_results(tfidf_scores, top_k)


    def search_bm25(self, query_vector, top_k):
        if self.bm25_matrix is None:
            raise RuntimeError("Retrieval matrices are not initialized")

        query_binary = (query_vector > 0).astype(float)

        bm25_scores = (
            self.bm25_matrix @ query_binary
        )
        return self.get_results(bm25_scores, top_k)


    async def search_semantic(self, query: str, top_k: int):

        if self.corpus_embeddings is None:
            raise RuntimeError(
                "Call fit(dense=True) before semantic search"
            )

        query_embedding = (await self.get_embeddings([query]))[0]

        query_norm = np.linalg.norm(query_embedding)

        if not np.isfinite(query_norm) or query_norm == 0:
            raise ValueError("Invalid query embedding")

        query_embedding /= query_norm

        if (self.corpus_embeddings.shape[1] != query_embedding.shape[0]):
            raise ValueError("Embedding dimension mismatch")

        semantic_scores = self.corpus_embeddings @ query_embedding

        return self.get_results(semantic_scores, top_k)


    async def hybrid_intersection(
        self,
        query: str,
        top_k: int
    ):

        semantic_results = await self.search_semantic(
            query,
            top_k=top_k * 2
        )

        query_vector = self.prepare_query(query)

        bm25_results = self.search_bm25(
            query_vector,
            top_k=top_k * 2
        )

        bm25_section_ids = {
            doc["section_id"]
            for doc in bm25_results
        }

        relevant_docs = [
            doc
            for doc in semantic_results
            if doc["section_id"] in bm25_section_ids
        ][:top_k]

        return [
            {
                **doc,
                "rank": rank
            }
            for rank, doc in enumerate(
                relevant_docs,
                start=1
            )
        ]


    async def hybrid_search(self, query: str, top_k: int, rrf_k: int = 60):

        depth = max(20, top_k * 2)

        query_vector = self.prepare_query(query)

        bm25_results = self.search_bm25(query_vector, top_k=depth)

        semantic_results = await self.search_semantic(query, top_k=depth)

        documents = {}

        for results in (bm25_results, semantic_results):

            for doc in results:

                section_id = doc["section_id"]

                if section_id not in documents:

                    documents[section_id] = {
                        **doc,
                        "score": 0.0
                    }

                documents[section_id]["score"] += (
                    1 / (rrf_k + doc["rank"])
                )

        ranked_docs = sorted(
            documents.values(),
            key=lambda doc: doc["score"],
            reverse=True
        )[:top_k]

        for rank, doc in enumerate(ranked_docs, start=1):
            doc["rank"] = rank

        return ranked_docs


    def prepare_query(self, query):

        tokens = self.text_preproc_ru(query).split()

        vector = np.zeros(
            len(self.vocabulary),
            dtype=float
        )

        for word, count in Counter(tokens).items():

            if word in self.term_index:
                vector[self.term_index[word]] = count

        return vector


    async def search(self, query: str, method: str = "bm25", top_k: int = 5):

        if top_k <= 0:
            raise ValueError("top_k must be positive")

        if not query.strip():
            return []

        if method == "dense":
            return await self.search_semantic(query, top_k)

        if method == "hybrid":
            return await self.hybrid_search(query, top_k)

        if method == "hybrid_intersection":
            return await self.hybrid_intersection(query, top_k)

        if method not in {"tfidf", "bm25"}:
            raise ValueError(f"Unknown search method: {method}")

        query_vector = self.prepare_query(query)

        if not query_vector.any():
            return []

        if method == "tfidf":
            return self.search_tfidf(query_vector, top_k)

        return self.search_bm25(query_vector, top_k)
