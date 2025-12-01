import os
import sys
import argparse
import yaml

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from utils import (
    load_qrels,
    parse_jsonl_to_pytrec_eval_format,
    save_run_results,
)
from retrieval_evaluator import EvaluateRetrieval


def override_config(config, args):
    if args.k_values:
        if "retrieval" not in config:
            config["retrieval"] = {}
        config["retrieval"]["k_values"] = args.k_values

    return config


def eval_from_jsonl(config_path: str, run_file: str, args):
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    config = override_config(config, args)

    qrels = load_qrels(
        qrels_file_path=config["paths"]["qrels"],
        query_id_col=config["qrels"]["query_id_col"],
        corpus_id_col=config["qrels"]["corpus_id_col"],
        relevance_col=config["qrels"]["relevance_col"],
        sep=config["qrels"].get("sep", ","),
        corpus_id_regex_extract=config["qrels"].get("corpus_id_regex_extract"),
        query_id_regex_extract=config["qrels"].get("query_id_regex_extract"),
    )

    results = parse_jsonl_to_pytrec_eval_format(
        file_path=run_file,
        top_k=args.top_k,  
    )

    k_values = config.get("retrieval", {}).get("k_values", [1, 3, 5, 10, 20, 50])

    evaluator = EvaluateRetrieval(
        retriever=None,         
        k_values=k_values,
        use_index=False,
    )

    ndcg, _map, recall, precision = evaluator.pytrec_evaluate(qrels, results)

    metrics = {
        "ndcg": ndcg,
        "map": _map,
        "recall": recall,
        "precision": precision,
    }

    return metrics, config


def main():
    parser = argparse.ArgumentParser(
        description="Avaliação offline de uma run em JSONL usando pytrec_eval"
    )

    parser.add_argument("--config", type=str, required=True,
                        help="Caminho para o YAML de config do dataset (mesmo dos outros runs)")
    parser.add_argument("--run_file", type=str, required=True,
                        help="Arquivo .jsonl de resultados (query_id, doc_id, score, ...)")
    parser.add_argument("--run_name", type=str,
                        help="Nome da run para salvamento. Se não informado, deriva do nome do arquivo")
    parser.add_argument("--k_values", type=int, nargs="+",
                        help="Lista de ks para as métricas (sobrescreve o config se passado)")
    parser.add_argument("--top_k", type=int,
                        help="Opcional: truncar a run para top_k documentos por consulta antes de avaliar")

    args = parser.parse_args()

    metrics, config = eval_from_jsonl(args.config, args.run_file, args)

    dataset_name = config.get("dataset_name", "unknown_dataset")

    if args.run_name:
        run_name = args.run_name
    else:
        base = os.path.basename(args.run_file)
        run_name = os.path.splitext(base)[0] 

    k_values = config.get("retrieval", {}).get("k_values", [1, 3, 5, 10, 20, 50])

    run_info = {
        "run_name": run_name,
        "dataset_name": dataset_name,
        "config_path": args.config,
        "source_run_file": args.run_file,
        "k_values": k_values,
        "top_k_truncation": args.top_k,
        "use_index": False,  
    }

    save_run_results(
        output_dir="output/runs",
        run_info=run_info,
        results=None,   
        metrics=metrics,
    )

    print("Done! Métricas da run:")
    print(metrics)


if __name__ == "__main__":
    main()
