import os
import sys
import argparse
import yaml

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from utils import load_file_auto, load_qrels, save_results_to_jsonl, save_run_results
from core.models.sent_transformer import SentenceTransformersWrapper
from core.search.dense_retriever import DenseRetriever
from retrieval_evaluator import EvaluateRetrieval


def override_config(config, args):
    if args.model:
        config["model"]["name"] = args.model
    if args.device:
        config["model"]["device"] = args.device
    if args.k_values:
        config["retrieval"]["k_values"] = args.k_values
    if args.distance_metric:
        config["retrieval"]["distance_metric"] = args.distance_metric
    if args.save_embeddings is not None:
        config["model"]["save_embeddings"] = args.save_embeddings
    if args.embeddings_path:
        config["model"]["save_embeddings_path"] = args.embeddings_path

    if "embeddings" not in config:
        config["embeddings"] = {}

    if args.load_embeddings is not None:
        config["embeddings"]["load"] = args.load_embeddings
    if args.corpus_embeddings_path:
        config["embeddings"]["corpus_path"] = args.corpus_embeddings_path
    if args.query_embeddings_path:
        config["embeddings"]["queries_path"] = args.query_embeddings_path

    if args.docs_task:
        config["model"]["docs_task"] = args.docs_task
    if args.queries_task:
        config["model"]["queries_task"] = args.queries_task

    return config


def exact_search(config_path, args):
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    config = override_config(config, args)

    corpus = load_file_auto(
        config["paths"]["corpus"],
        config["corpus_fields"]["id"],
        config["corpus_fields"]["text"],
        id_regex_extract=config["corpus_fields"].get("id_regex_extract"),
    )

    queries = load_file_auto(
        config["paths"]["queries"],
        config["queries_fields"]["id"],
        config["queries_fields"]["text"],
        id_regex_extract=config["queries_fields"].get("id_regex_extract"),
    )

    qrels = load_qrels(
        qrels_file_path=config["paths"]["qrels"],
        query_id_col=config["qrels"]["query_id_col"],
        corpus_id_col=config["qrels"]["corpus_id_col"],
        relevance_col=config["qrels"]["relevance_col"],
        sep=config["qrels"].get("sep", ","),
        corpus_id_regex_extract=config["qrels"].get("corpus_id_regex_extract"),
        query_id_regex_extract=config["qrels"].get("query_id_regex_extract"),
    )

    model_cfg = config["model"]
    emb_cfg = config.get("embeddings", {})

    model = SentenceTransformersWrapper(
        model_name=model_cfg["name"],
        device=model_cfg.get("device"),
        docs_prompt_name=model_cfg.get("docs_task"),
        queries_prompt_name=model_cfg.get("queries_task"),
        task_description=model_cfg.get("task_description"),
    )

    retriever = DenseRetriever(
        distance_metric=config["retrieval"]["distance_metric"]
    )

    retriever.model = model
    retriever.export_corpus_as_dict = lambda x: x
    retriever.export_queries_as_dict = lambda x: x

    if emb_cfg.get("load"):
        corpus_emb_path = emb_cfg.get("corpus_path")
        queries_emb_path = emb_cfg.get("queries_path")
        if not corpus_emb_path or not queries_emb_path:
            raise ValueError("Embeddings load is enabled but 'corpus_path' or 'queries_path' is missing.")

        use_mmap = emb_cfg.get("use_mmap", False)
        multiple_files = emb_cfg.get("multiple_files", None)

        model.load_doc_embeddings_from_path(
            path=corpus_emb_path,
            use_mmap=use_mmap,
            multiple_files=multiple_files,
        )
        model.load_query_embeddings_from_path(
            path=queries_emb_path,
        )

        retriever.set_corpus_embeddings(model.embeddings["corpus"])
        retriever.set_query_embeddings(model.embeddings["queries"])
        model_cfg["save_embeddings"] = False

    evaluator = EvaluateRetrieval(
        retriever=retriever,
        k_values=config["retrieval"]["k_values"],
        use_index=False,
    )

    retrieval_kwargs = {}
    if model_cfg.get("save_embeddings") and not emb_cfg.get("load", False):
        save_path = model_cfg.get("save_embeddings_path")
        if not save_path:
            raise ValueError("save_embeddings is True but no save path was provided.")
        retrieval_kwargs["save_path"] = save_path

    results = evaluator.retrieve(corpus, queries, **retrieval_kwargs)
    ndcg, _map, recall, precision = evaluator.pytrec_evaluate(qrels, results)

    metrics = {
        "ndcg": ndcg,
        "map": _map,
        "recall": recall,
        "precision": precision,
    }

    return results, metrics, config, corpus, queries


def main():
    parser = argparse.ArgumentParser(description="SentenceTransformer Exact Search Runner")

    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--model", type=str)
    parser.add_argument("--device", type=str)
    parser.add_argument("--k_values", type=int, nargs="+")
    parser.add_argument("--distance_metric", type=str, choices=["cos_sim", "dot"])
    parser.add_argument("--save_embeddings", action="store_true")
    parser.add_argument("--embeddings_path", type=str)

    parser.add_argument("--load_embeddings", action="store_true")
    parser.add_argument("--corpus_embeddings_path", type=str)
    parser.add_argument("--query_embeddings_path", type=str)

    parser.add_argument("--docs_task", type=str)
    parser.add_argument("--queries_task", type=str)

    args = parser.parse_args()

    results, metrics, config, corpus, queries = exact_search(args.config, args)

    dataset_name = config.get("dataset_name", "unknown_dataset")
    model_name_full = config["model"]["name"]
    model_name = model_name_full.split("/")[-1]
    distance_metric = config["retrieval"]["distance_metric"]

    run_name = f"{dataset_name}_{model_name}_{distance_metric}"

    run_info = {
        "run_name": run_name,
        "dataset_name": dataset_name,
        "config_path": args.config,
        "model_name": model_name_full,
        "device": config["model"].get("device"),
        "distance_metric": distance_metric,
        "k_values": config["retrieval"]["k_values"],
        "use_index": False,
        "save_embeddings": config["model"].get("save_embeddings", False),
        "save_embeddings_path": config["model"].get("save_embeddings_path"),
        "load_embeddings": config.get("embeddings", {}).get("load", False),
        "corpus_embeddings_path": config.get("embeddings", {}).get("corpus_path"),
        "query_embeddings_path": config.get("embeddings", {}).get("queries_path"),
        "docs_task": config["model"].get("docs_task"),
        "queries_task": config["model"].get("queries_task"),
    }

    save_run_results(
        output_dir="output/runs",
        run_info=run_info,
        results=results,
        metrics=metrics,
    )

    results_jsonl_path = f"output/runs/{run_name}.jsonl"
    save_results_to_jsonl(
        results=results,
        file_path=results_jsonl_path,
        corpus=corpus,
        queries=queries,
    )

    print("Done!")
    print(metrics)


if __name__ == "__main__":
    main()
