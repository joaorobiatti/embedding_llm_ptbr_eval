import os
import sys
import argparse
import json
import yaml

import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from utils import load_file_auto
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
    if args.space:
        config.setdefault("index", {})
        config["index"]["space"] = args.space
    if args.ef_construction is not None:
        config.setdefault("index", {})
        config["index"]["ef_construction"] = args.ef_construction
    if args.m is not None:
        config.setdefault("index", {})
        config["index"]["m"] = args.m
    if args.max_elements is not None:
        config.setdefault("index", {})
        config["index"]["max_elements"] = args.max_elements
    return config


def build_index(config_path: str, args: argparse.Namespace):
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    config = override_config(config, args)

    paths = config["paths"]
    corpus_fields = config["corpus_fields"]
    model_cfg = config["model"]
    index_cfg = config["index"]

    index_path = index_cfg["path"]
    os.makedirs(os.path.dirname(index_path), exist_ok=True)

    corpus = load_file_auto(
        paths["corpus"],
        corpus_fields["id"],
        corpus_fields["text"],
        id_regex_extract=corpus_fields.get("id_regex_extract"),
    )
    print(f"Corpus carregado: {len(corpus)} documentos.")

    model = SentenceTransformersWrapper(
        model_name=model_cfg["name"],
        device=model_cfg.get("device"),
        docs_prompt=model_cfg.get("docs_prompt"),
        queries_prompt=model_cfg.get("queries_prompt"),
        task_description=model_cfg.get("task_description"),
    )

    corpus_emb_dict = model.encode_corpus(texts=corpus)
    doc_ids = list(corpus_emb_dict.keys())
    emb_matrix = np.vstack(list(corpus_emb_dict.values()))
    dim = emb_matrix.shape[1]

    print(f"Embeddings do corpus gerados: shape={emb_matrix.shape}")

    max_elements = index_cfg.get("max_elements", len(doc_ids))
    space = index_cfg.get("space", "cosine")
    ef_construction = index_cfg.get("ef_construction", 200)
    m = index_cfg.get("m", 16)

    hnsw = HNSWIndex(
        index_name=config.get("dataset_name", "dataset"),
        dim=dim,
        index_path=index_path,
        space=space,
        ef_construction=ef_construction,
        m=m,
    )

    hnsw.build_index(dim=dim, max_elements=max_elements)
    hnsw.insert_corpus(corpus_embeddings=corpus_emb_dict)

    mapping_path = index_path + ".mapping.json"
    with open(mapping_path, "w", encoding="utf-8") as f:
        json.dump(hnsw.corpus_keymap, f, ensure_ascii=False, indent=2)

    print(f"Índice salvo em: {index_path}")
    print(f"Mapeamento doc_ids salvo em: {mapping_path}")


def main():
    parser = argparse.ArgumentParser(description="Build HNSW index with SentenceTransformers embeddings")
    parser.add_argument("--config", type=str, required=True, help="Caminho do YAML de config")
    parser.add_argument("--model", type=str, help="Override do nome do modelo")
    parser.add_argument("--device", type=str, help="cpu/cuda")
    parser.add_argument("--index_path", type=str, help="Override do caminho do índice HNSW")
    parser.add_argument("--space", type=str, choices=["cosine", "l2", "ip"], help="Espaço de distância do HNSW")
    parser.add_argument("--ef_construction", type=int, help="Parâmetro ef_construction do HNSW")
    parser.add_argument("--m", type=int, help="Parâmetro M do HNSW")
    parser.add_argument("--max_elements", type=int, help="Número máximo de elementos no índice")

    args = parser.parse_args()
    build_index(args.config, args)


if __name__ == "__main__":
    main()
