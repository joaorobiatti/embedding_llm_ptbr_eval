from typing import Dict, List, Literal, Optional

import numpy as np

from core.messages import INDEX_NOT_INITIALIZED_MSG
from datamodel import Document, Query
from core.models.model_base import ModelBase
from core.search.base_search import DenseBaseSearch
from core.index.index_base import IndexBase


class DenseRetriever(DenseBaseSearch):
    def __init__(
        self,
        distance_metric: Optional[str],
        index: Optional[IndexBase] = None,
        dtype: Optional[np.dtype] = np.float32,
        model: Optional[ModelBase] = None,
        embeddings_path: Optional[Dict[Literal["corpus", "queries"], str]] = None,
        regen_embeddings: bool = False,
    ):
        super().__init__(distance_metric, dtype)
        self.index = index
        self.embeddings_path = embeddings_path
        self.model = model
        self.regen_embeddings = regen_embeddings

    def index_search(
        self,
        corpus: Dict[str, Document],
        queries: Dict[str, Query],
        top_k: int,
        **kwargs,
    ) -> Dict[str, List[Dict[str, float]]]:
        max_elements = kwargs.get("max_elements", 1_000_0000)

        if not self.index:
            raise ValueError(INDEX_NOT_INITIALIZED_MSG)

        if self.model:
            if self.embeddings["corpus"] is None or self.regen_embeddings:
                print("Encoding corpus for index search...")
                corpus_emb_dict = self.model.encode_corpus(
                    texts=self.export_corpus_as_dict(corpus), **kwargs
                )
                self.set_corpus_embeddings(list(corpus_emb_dict.values()))

            if self.embeddings["queries"] is None or self.regen_embeddings:
                print("Encoding queries for index search...")
                query_emb_dict = self.model.encode_queries(
                    texts=self.export_queries_as_dict(queries), **kwargs
                )
                self.set_query_embeddings(list(query_emb_dict.values()))

        for k, v in self.embeddings.items():
            if v is None:
                raise ValueError(f"{k} embeddings not found")

        print("Shape of loaded corpus embeddings:", self.embeddings["corpus"].shape)

        self.index.build_index(
            dim=self.embeddings["corpus"].shape[1],
            max_elements=max_elements,
        )

        chunk_size = 10_000
        n_corpus = len(self.embeddings["corpus"])
        for start in range(0, n_corpus, chunk_size):
            self.index.insert_corpus(
                corpus_embeddings=self.embeddings["corpus"],
                start_position=start,
                chunk_size=chunk_size,
            )

        ranked_docs = self.index.search(
            queries_embeddings=self.embeddings["queries"],
            k=top_k,
        )

        return ranked_docs

    def __repr__(self) -> str:
        return f"IndexBiEncoderRetriever(model={self.model}, index={self.index})"
