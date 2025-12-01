from abc import ABC, abstractmethod
from typing import Dict, List

from core.messages import NOT_IMPLEMENTED_MSG


class IndexBase(ABC):

    @abstractmethod
    def build_index(self, **kwargs):
        """
        Build index used to store embeddings and retrieve documents

        Returns:
            The index created, with the index created
        """
        raise NotImplementedError(NOT_IMPLEMENTED_MSG)

    @abstractmethod
    def insert_corpus(
        self,
        corpus: Dict[str, str],
        corpus_embeddings: Dict[str, List[float]],
        **kwargs,
    ) -> bool:
        """
        Insert corpus and embeddings in index

        Args:
            corpus: Dict[str, str] containing documents from corpus.
                    Format: Dict[doc_id, document_text]
            corpus_embeddings: Dict[str, List[float]] containing embeddings from corpus.
                               Format: Dict[doc_id, doc_embedding]
        Returns:
            An instance of BiEncoderIndexBase, with the index created
        """
        raise NotImplementedError(NOT_IMPLEMENTED_MSG)

    @abstractmethod
    def search(
        self,
        queries: Dict[str, str],
        queries_embeddings: Dict[str, List[float]],
        k: int,
        **kwargs,
    ) -> bool:
        """
        Retrieve ranked documents from index

        Args:
            queries: Dict[str, str] containing queries to search.
                     Format: Dict[query_id, query_text]
            queries_embeddings: Dict[str, List[float]] containing embeddings from corpus.
                               Format: Dict[doc_id, doc_embedding]
        Returns:
            An instance of BiEncoderIndexBase, with the index created
        """
        raise NotImplementedError(NOT_IMPLEMENTED_MSG)

    def __repr__():
        return "IndexBase()"
