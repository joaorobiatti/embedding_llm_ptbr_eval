import logging
from typing import Any, Dict, List, Optional

import pytrec_eval


logger = logging.getLogger(__name__)


class EvaluateRetrieval:
    def __init__(
        self,
        retriever: Optional[Any] = None,
        k_values: Optional[List[int]] = None,
        score_metric: str = "cos_sim",
        use_index: bool = False,
    ):
        if k_values is None:
            k_values = [1, 3, 5, 10, 100, 1000]
        self.k_values = k_values
        self.top_k = max(k_values)
        self.retriever = retriever
        self.score_metric = score_metric
        self.use_index = use_index

    def set_retriever(self, retriever: Any) -> None:
        self.retriever = retriever

    def retrieve(
        self,
        corpus: Dict[str, Any],
        queries: Dict[str, Any],
        **kwargs,
    ) -> Dict[str, Dict[str, float]]:
        if not self.retriever:
            raise ValueError("Model/Technique has not been provided!")

        if self.use_index and hasattr(self.retriever, "index_search"):
            results = self.retriever.index_search(
                corpus=corpus,
                queries=queries,
                top_k=self.top_k,
                **kwargs,
            )
        elif hasattr(self.retriever, "exact_search"):
            results = self.retriever.exact_search(
                corpus=corpus,
                queries=queries,
                top_k=self.top_k,
                **kwargs,
            )
        elif hasattr(self.retriever, "run"):
            results = self.retriever.run(corpus, queries, self.top_k, **kwargs)
        else:
            raise ValueError(
                "Retriever does not implement index_search, exact_search or run."
            )

        return results

    def _normalize_results_for_pytrec(
        self, results: Dict[str, Any]
    ) -> Dict[str, Dict[str, float]]:
        normalized: Dict[str, Dict[str, float]] = {}
        for qid, value in results.items():
            if isinstance(value, dict):
                normalized[qid] = {str(docid): float(score) for docid, score in value.items()}
            elif isinstance(value, list):
                doc_scores: Dict[str, float] = {}
                for item in value:
                    docid = str(item.get("docid"))
                    score = float(item.get("score", 0.0))
                    doc_scores[docid] = score
                normalized[qid] = doc_scores
            else:
                raise ValueError(
                    "Results must be a dict of dicts or dict of lists for pytrec_eval."
                )
        return normalized

    def pytrec_evaluate(
        self,
        qrels: Dict[str, Dict[str, int]],
        results: Dict[str, Any],
    ):
        results = self._normalize_results_for_pytrec(results)

        ndcg = {}
        _map = {}
        recall = {}
        precision = {}
        k_values = self.k_values

        for k in k_values:
            ndcg[f"NDCG@{k}"] = 0.0
            _map[f"MAP@{k}"] = 0.0
            recall[f"Recall@{k}"] = 0.0
            precision[f"P@{k}"] = 0.0

        map_string = "map_cut." + ",".join([str(k) for k in k_values])
        ndcg_string = "ndcg_cut." + ",".join([str(k) for k in k_values])
        recall_string = "recall." + ",".join([str(k) for k in k_values])
        precision_string = "P." + ",".join([str(k) for k in k_values])

        evaluator = pytrec_eval.RelevanceEvaluator(
            qrels, {map_string, ndcg_string, recall_string, precision_string}
        )
        scores = evaluator.evaluate(results)

        for query_id in scores.keys():
            for k in k_values:
                ndcg[f"NDCG@{k}"] += scores[query_id][f"ndcg_cut_{k}"]
                _map[f"MAP@{k}"] += scores[query_id][f"map_cut_{k}"]
                recall[f"Recall@{k}"] += scores[query_id][f"recall_{k}"]
                precision[f"P@{k}"] += scores[query_id][f"P_{k}"]

        num_queries = len(scores) if scores else 1

        for k in k_values:
            ndcg[f"NDCG@{k}"] = round(ndcg[f"NDCG@{k}"] / num_queries, 5)
            _map[f"MAP@{k}"] = round(_map[f"MAP@{k}"] / num_queries, 5)
            recall[f"Recall@{k}"] = round(recall[f"Recall@{k}"] / num_queries, 5)
            precision[f"P@{k}"] = round(precision[f"P@{k}"] / num_queries, 5)

        for eval_dict in [ndcg, _map, recall, precision]:
            logger.info("\n")
            for k, v in eval_dict.items():
                logger.info("{}: {:.4f}".format(k, v))

        return ndcg, _map, recall, precision
