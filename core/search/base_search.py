from abc import ABC, abstractmethod
from typing import Dict, List, Optional

import numpy as np
import torch

from core.messages import NOT_IMPLEMENTED_MSG
from datamodel import Document, Query
from distance_metrics import cos_sim, dot_product


class DenseBaseSearch(ABC):
    def __init__(
        self,
        distance_metric: Optional[str],
        dtype: Optional[np.dtype] = np.float32,
    ):
        self.embeddings = {"corpus": None, "queries": None}
        self.distance_metrics = {
            "cos_sim": cos_sim,
            "dot": dot_product,
        }
        self.distance_metric = distance_metric
        self.results = {}
        self.dtype = dtype

    def set_corpus_embeddings(self, embeddings) -> None:
        if isinstance(embeddings, list):
            embeddings = np.array(embeddings, dtype=self.dtype)
        else:
            embeddings = embeddings.astype(self.dtype)
        self.embeddings["corpus"] = embeddings

    def set_query_embeddings(self, embeddings) -> None:
        if isinstance(embeddings, list):
            embeddings = np.array(embeddings, dtype=self.dtype)
        else:
            embeddings = embeddings.astype(self.dtype)
        self.embeddings["queries"] = embeddings

    @abstractmethod
    def index_search(
        self,
        corpus: Dict[str, Document],
        queries: Dict[str, Query],
        top_k: int,
        **kwargs,
    ) -> Dict[str, List[Dict[str, float]]]:
        raise NotImplementedError(NOT_IMPLEMENTED_MSG)

    def exact_search(
        self,
        corpus: Dict[str, Document],
        queries: Dict[str, Query],
        top_k: int,
        **kwargs,
    ) -> Dict[str, List[Dict[str, float]]]:
        """
        Perform exact search using cosine similarity or dot product.
        """

        if self.distance_metric not in self.distance_metrics:
            raise ValueError(
                f"distance_metric: {self.distance_metric} must be either 'cos_sim' or 'dot'."
            )

        if self.embeddings.get("corpus") is None:
            if not getattr(self, "model", None):
                raise ValueError(
                    "Model is not set. Cannot generate document embeddings."
                )
            print("Encoding corpus...")
            corpus_emb_dict = self.model.encode_corpus(
                texts=self.export_corpus_as_dict(corpus), **kwargs
            )
            self.set_corpus_embeddings(list(corpus_emb_dict.values()))

        if self.embeddings.get("queries") is None:
            if not getattr(self, "model", None):
                raise ValueError("Model is not set. Cannot generate query embeddings.")
            print("Encoding queries...")
            query_emb_dict = self.model.encode_queries(
                texts=self.export_queries_as_dict(queries), **kwargs
            )
            self.set_query_embeddings(list(query_emb_dict.values()))

        similarity_fn = self.distance_metrics[self.distance_metric]
        similarity_matrix = similarity_fn(
            self.embeddings["queries"], self.embeddings["corpus"]
        )

        results: Dict[str, Dict[str, float]] = {}

        corpus_ids = list(corpus.keys())

        for query_idx, query_id in enumerate(queries.keys()):
            similarities = similarity_matrix[query_idx]
            k = min(top_k, similarities.shape[0])
            top_k_indices = torch.topk(similarities, k=k).indices.tolist()

            results[query_id] = {
                str(corpus_ids[idx]): float(similarities[idx].item())
                for idx in top_k_indices
            }

        return results
