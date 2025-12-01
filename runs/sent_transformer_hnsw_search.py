import os
import sys
import argparse
import json
import yaml

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from utils import load_file_auto, save_results_to_jsonl
from core.models.sent_transformer import SentenceTransformersWrapper
from core.index.hnsw import HNSWIndex


def override_config(config, args):
    if args.model:
        config["model"]["name"] = args.model
    if args.device:
        config["model"]["device"] = args.device
    if args.index_path:
        config.setdefault("index", {})
        config["index"]["path"] = args.index_path
    if args.top_k is not None:
        config.setdefault("retrieval", {})
        config["retrieval"]["k_values"] = [args.top_k]
    return config


def hnsw_search(config_path: str, args: argparse.Namespace):
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    config = override_config(config, args)

    paths = config["paths"]
    corpus_fields = config["corpus_fields"]
    queries_fields = config["queries_fields"]
    model_cfg = config["model"]
    index_cfg = config["index"]
    retrieval_cfg = config["retrieval"]

    index_path = index_cfg["path"]
    mapping_path = index_path + ".mapping.json"
    top_k = retrieval_cfg.get("k_values", [10])[-1]

    corpus = load_file_auto(
        paths["corpus"],
        corpus_fields["id"],
        corpus_fields["text"],
        id_regex_extract=corpus_fields.get("id_regex_extract"),
    )

    queries = load_file_auto(
        paths["queries"],
        queries_fields["id"],
        queries_fields["text"],
        id_regex_extract=queries_fields.get("id_regex_extract"),
    )

    print(f"Corpus: {len(corpus)} docs, Queries: {len(queries)} consultas.")

    model = SentenceTransformersWrapper(
        model_name=model_cfg["name"],
        device=model_cfg.get("device"),
        docs_prompt=model_cfg.get("docs_prompt"),
        queries_prompt=model_cfg.get("queries_prompt"),
        task_description=model_cfg.get("task_description"),
    )

    query_emb_dict = model.encode_queries(texts=queries)
    example_vec = next(iter(query_emb_dict.values()))
    dim = len(example_vec)

    hnsw = HNSWIndex(
        index_name=config.get("dataset_name", "dataset"),
        dim=dim,
        index_path=index_path,
        space=index_cfg.get("space", "cosine"),
        ef_construction=index_cfg.get("ef_construction", 200),
        m=index_cfg.get("m", 16),
    )
    hnsw.load_index(index_path, dim=dim)

    with open(mapping_path, "r", encoding="utf-8") as f:
        raw_map = json.load(f)
    hnsw.corpus_keymap = {int(k): v for k, v in raw_map.items()}

    print(f"Índice carregado de {index_path}. Top-k = {top_k}")

    raw_results = hnsw.search(
        queries_embeddings=query_emb_dict,
        k=top_k,
    )

    results_for_jsonl = {}
    for qid, doc_list in raw_results.items():
        doc_scores = {}
        for d in doc_list:
            for doc_id, score in d.items():
                doc_scores[doc_id] = float(score)
        results_for_jsonl[qid] = doc_scores

    dataset_name = config.get("dataset_name", "dataset")
    model_name_full = config["model"]["name"]
    model_name = model_name_full.split("/")[-1]

    run_name = f"{dataset_name}_{model_name}_hnsw_k{top_k}"
    output_dir = "output/runs"
    os.makedirs(output_dir, exist_ok=True)
    results_jsonl_path = os.path.join(output_dir, f"{run_name}.jsonl")

    save_results_to_jsonl(
        results=results_for_jsonl,
        file_path=results_jsonl_path,
        corpus=corpus,
        queries=queries,
    )

    print(f"Resultados salvos em: {results_jsonl_path}")


def main():
    parser = argparse.ArgumentParser(description="Search using HNSW index + SentenceTransformers embeddings")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--model", type=str, help="Override do nome do modelo")
    parser.add_argument("--device", type=str, help="cpu/cuda")
    parser.add_argument("--index_path", type=str, help="Override do caminho do índice HNSW")
    parser.add_argument("--top_k", type=int, help="Número de documentos retornados por consulta")

    args = parser.parse_args()
    hnsw_search(args.config, args)


if __name__ == "__main__":
    main()
