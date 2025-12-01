from typing import Dict, List, Optional, Union

import hnswlib
import numpy as np

from core.messages import (
    CORPUS_EMBEDDINGS_MISSING_MSG,
    INDEX_LOAD_ERROR_MSG,
    INDEX_NOT_FOUND_MSG,
    INDEX_NOT_INITIALIZED_MSG,
    QUERY_EMBEDDINGS_MISSING_MSG,
)
from core.index.index_base import IndexBase


class HNSWIndex(IndexBase):

    def __init__(
        self,
        index_name: Optional[str] = None,
        dim: Optional[int] = None,
        index_path: Optional[str] = None,
        index: Optional[hnswlib.Index] = None,
        space: str = "cosine",
        ef_construction: int = 200,
        m: int = 16,
    ):
        self.index_name = index_name
        self.space = space
        self.ef_construction = ef_construction
        self.m = m
        self.index = index
        self.dim = dim
        self.index_path = index_path

    def build_index(
        self, dim: int, max_elements: int, save_path: Optional[str] = None, **kwargs
    ) -> hnswlib.Index:

        self.dim = dim
        self.index = hnswlib.Index(space=self.space, dim=dim)
        self.index.init_index(
            max_elements=max_elements, ef_construction=self.ef_construction, M=self.m
        )
        self.index.set_ef(self.ef_construction)

        # Save index if path was given
        if save_path:
            self.index_path = save_path
            self.save_index(save_path)

        return self.index

    def insert_corpus(
        self,
        embeddings: Optional[np.ndarray] = None,
        corpus_embeddings: Optional[Union[Dict[str, np.ndarray], np.ndarray]] = None,
        start_position: int = 0,
        chunk_size: int = 100000,
        **kwargs,
    ):
        """
        Insert corpus embeddings in index.

        Args:
            embeddings: np.ndarray containing the document embeddings.
            corpus_embeddings: Either a dict or np.ndarray.
            start_position: Starting index for insertion.
            chunk_size: Number of embeddings per insertion batch.
        """
        if not self.index:
            if self.index_path:
                try:
                    self.load_index(self.index_path, dim=self.dim)
                except Exception as e:
                    raise ValueError(
                        INDEX_LOAD_ERROR_MSG.format(path=self.index_path, error=e)
                    )
            else:
                raise ValueError(INDEX_NOT_INITIALIZED_MSG)

        # Caso 1: recebemos embeddings como ndarray (útil para memmap)
        if isinstance(corpus_embeddings, np.ndarray):
            num_embeddings = len(corpus_embeddings)
            end_position = min(start_position + chunk_size, num_embeddings)
            embeddings_chunk = corpus_embeddings[start_position:end_position]

            ids = list(range(start_position, end_position))
            self.index.add_items(data=embeddings_chunk, ids=ids)

            print(
                f"Inserted {len(embeddings_chunk)} embeddings (np.ndarray) from position {start_position} to {end_position}"
            )

        # Caso 2: recebemos como dict {doc_id: embedding}
        elif isinstance(corpus_embeddings, dict):
            self.corpus_keymap = {}
            for i, key in enumerate(corpus_embeddings.keys()):
                self.corpus_keymap[i] = key

            self.index.add_items(
                data=list(corpus_embeddings.values()),
                ids=list(self.corpus_keymap.keys()),
            )

            print(f"Inserted {len(corpus_embeddings)} embeddings from corpus_embeddings dict")

        # Caso 3: embeddings padrão
        elif embeddings is not None and isinstance(embeddings, np.ndarray):
            num_embeddings = len(embeddings)
            end_position = min(start_position + chunk_size, num_embeddings)
            embeddings_chunk = embeddings[start_position:end_position]

            ids = list(range(start_position, end_position))
            self.index.add_items(data=embeddings_chunk, ids=ids)

            print(
                f"Inserted {len(embeddings_chunk)} embeddings from embeddings argument"
            )

        else:
            raise ValueError(CORPUS_EMBEDDINGS_MISSING_MSG)

        if self.index_path:
            self.save_index(self.index_path)

    def save_index(self, path: str):
        if self.index:
            self.index.save_index(path)
        else:
            raise ValueError(INDEX_NOT_FOUND_MSG)

    def load_index(self, path: str, dim: int):
        self.index = hnswlib.Index(space=self.space, dim=dim)
        self.index.load_index(path)

    def search(
        self,
        queries_embeddings: Dict[str, List[float]],
        k: int,
        embeddings: Optional[np.ndarray] = None,
        **kwargs,
    ) -> Dict[str, Dict[str, float]]:
        """
        Retrieve ranked documents from index

        Args:
            queries_embeddings: Dict[str, List[float]] containing embeddings from corpus.
                               Format: Dict[doc_id, doc_embedding]
        Returns:
            An instance of BiEncoderIndexBase, with the index created
        """
        self._ensure_index_loaded()

        if embeddings is not None and self._is_valid_embeddings(embeddings):
            return self._search_by_embeddings(embeddings, k)

        if queries_embeddings is not None:
            return self._search_by_queries(queries_embeddings, k)

        raise ValueError(QUERY_EMBEDDINGS_MISSING_MSG)

    def _ensure_index_loaded(self):
        """Ensure the index is loaded or raise an error."""
        if not self.index:
            if self.index_path:
                try:
                    self.load_index(self.index_path, dim=self.dim)
                except Exception as e:
                    raise ValueError(
                        INDEX_LOAD_ERROR_MSG.format(path=self.index_path, error=e)
                    )
            else:
                raise ValueError(INDEX_NOT_INITIALIZED_MSG)

    def _is_valid_embeddings(self, embeddings: np.ndarray) -> bool:
        """Check if embeddings are valid."""
        return isinstance(embeddings, np.ndarray) and embeddings.size != 0

    def _search_by_embeddings(
        self, embeddings: np.ndarray, k: int
    ) -> Dict[str, Dict[str, float]]:
        """Perform search when embeddings are provided."""
        results = {}
        for i, qembedding in enumerate(embeddings):
            labels, distances = self.index.knn_query(qembedding, k=k)
            results[str(i)] = {
                str(label): distance for label, distance in zip(labels[0], distances[0])
            }
        return results

    def _search_by_queries(
        self, queries_embeddings: Dict[str, List[float]], k: int
    ) -> Dict[str, List[Dict[str, float]]]:
        """Perform search when queries_embeddings are provided."""
        results = {}
        for qid, qembedding in queries_embeddings.items():
            labels, distances = self.index.knn_query(qembedding, k=k)
            results[qid] = [
                {self.corpus_keymap[label]: 1 - distance}
                for label, distance in zip(labels[0], distances[0])
            ]
        return results

    def search_embeddings(
        self,
        queries_embeddings: Dict[str, List[float]],
        top_k: int = 10,
        **kwargs,
    ) -> Dict[str, List[np.ndarray]]:

        self._ensure_index_loaded()

        results = {}
        for qid, qembedding in queries_embeddings.items():

            labels, _ = self.index.knn_query(qembedding, k=top_k)
            embeddings_result = self.get_items(labels, return_type="numpy")
            results[qid] = embeddings_result

        return results

    def __repr__(self):
        return "HNSWIndex()"
