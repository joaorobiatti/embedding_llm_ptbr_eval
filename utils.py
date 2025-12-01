import json
import os
import re
from typing import Any, Dict, List, Optional, Tuple, Union
from datetime import datetime

import numpy as np
import pandas as pd
from tqdm import tqdm


def load_file_auto(
    path: str,
    id_field: str,
    text_fields,
    id_regex_extract: Optional[str] = None,
):
    if path.endswith(".csv"):
        return read_csv_file(path, id_field, text_fields, id_regex_extract)
    elif path.endswith(".jsonl"):
        return read_jsonl_file(path, id_field, text_fields, id_regex_extract)
    else:
        raise ValueError(f"Unsupported file format: {path}")


def read_jsonl_file(
    file_path: str,
    id_field: str = "_id",
    text_field: Union[str, List[str]] = "text",
    metadata_field: str = "metadata",
    metadata_list_fields: Optional[List[str]] = None,
    id_regex_extract: Optional[str] = None,
) -> Dict[str, Union[str, Dict]]:
    data_dict: Dict[str, Union[str, Dict]] = {}

    with open(file_path, "r", encoding="utf-8") as file:
        for line in file:
            data = json.loads(line.strip())

            if id_field not in data:
                raise ValueError(f"Missing ID field '{id_field}' in JSONL line: {data}")

            raw_id = str(data[id_field])
            if id_regex_extract:
                m = re.search(id_regex_extract, raw_id)
                doc_id = m.group(1) if m else raw_id
            else:
                doc_id = raw_id

            if isinstance(text_field, str):
                if text_field not in data:
                    raise ValueError(f"Missing text field '{text_field}' in JSONL entry.")
                combined_text = data.get(text_field, "")
            else:
                missing = [col for col in text_field if col not in data]
                if missing:
                    raise ValueError(
                        f"Missing text fields {missing} in JSONL entry."
                    )
                combined_text = " ".join(data.get(col, "") for col in text_field)

            metadata = data.get(metadata_field, None)

            if metadata and isinstance(metadata, dict):
                if metadata_list_fields:
                    metadata = {
                        key: metadata.get(key)
                        for key in metadata_list_fields
                        if key in metadata
                    }
                data_dict[doc_id] = {
                    "text": combined_text,
                    "metadata": metadata,
                }
            else:
                data_dict[doc_id] = combined_text

    print(f"Loaded {len(data_dict)} documents from '{file_path}'.")

    return data_dict


def read_csv_file(
    file_path: str,
    id_field: str = "_id",
    text_fields: Union[str, List[str]] = "text",
    id_regex_extract: Optional[str] = None,
) -> Dict[str, str]:
    df = pd.read_csv(file_path, encoding="utf-8")

    if isinstance(text_fields, str):
        text_fields = [text_fields]

    missing = [col for col in [id_field] + text_fields if col not in df.columns]
    if missing:
        raise ValueError(
            f"CSV file must contain columns {missing}, but they are missing in {file_path}."
        )

    data_dict = {}

    for _, row in df.iterrows():
        raw_id = str(row[id_field])

        if id_regex_extract:
            m = re.search(id_regex_extract, raw_id)
            if m:
                doc_id = m.group(1)
            else:
                doc_id = raw_id
        else:
            doc_id = raw_id

        combined_text = " ".join(str(row[col]) for col in text_fields if pd.notna(row[col]))
        data_dict[doc_id] = combined_text

    print(f"Loaded {len(data_dict)} documents from {file_path}")
    return data_dict


def read_rank_file(rank_file_path):
    with open(rank_file_path, "r") as f:
        ranked_lines = f.readlines()
    cleaned_col = []

    for each in tqdm(ranked_lines, desc="-- Process Ranked List"):
        temp = each.strip().split("\t")
        cleaned_col.append(temp)

    full_collection = []
    temp_collection = []
    last_collection = []
    current_id = cleaned_col[0][0]

    for element in cleaned_col:
        if element[0] == current_id:
            temp_collection.append(element)
        else:
            current_id = element[0]
            full_collection.append(np.array(temp_collection))
            temp_collection = [element]
        if element[0] == cleaned_col[-1][0]:
            last_collection.append(element)

    full_collection.append(np.array(last_collection))
    return full_collection


def load_qrels(
    qrels_file_path: str,
    query_id_col: str,
    corpus_id_col: str,
    relevance_col: str,
    sep: str = "\t",
    corpus_id_regex_extract: Optional[str] = None,
    query_id_regex_extract: Optional[str] = None,
) -> Dict[str, Dict[str, int]]:
    df = pd.read_csv(qrels_file_path, sep=sep)

    required = [query_id_col, corpus_id_col, relevance_col]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(
            f"Qrels file must contain columns {missing}, but they are missing in {qrels_file_path}."
        )

    qrels: Dict[str, Dict[str, int]] = {}

    for _, row in df.iterrows():
        raw_qid = str(row[query_id_col])
        raw_docid = str(row[corpus_id_col])

        if query_id_regex_extract:
            m_q = re.search(query_id_regex_extract, raw_qid)
            qid = m_q.group(1) if m_q else raw_qid
        else:
            qid = raw_qid

        if corpus_id_regex_extract:
            m_d = re.search(corpus_id_regex_extract, raw_docid)
            docid = m_d.group(1) if m_d else raw_docid
        else:
            docid = raw_docid

        score = int(row[relevance_col])

        if qid not in qrels:
            qrels[qid] = {}
        qrels[qid][docid] = score

    print(f"Loaded qrels for {len(qrels)} queries from {qrels_file_path}")
    return qrels


def print_first_n_items(data_dict, n=5):
    for i, (key, value) in enumerate(data_dict.items()):
        if i >= n:
            break
        print(f"{key}: {value}\n")


def format_dict(
    data,
    dict_dict_to_dict_list=False,
    dict_list_to_dict_dict=False,
    dict_to_dict_list=False,
):
    converted_data = {}

    if isinstance(data, pd.DataFrame):
        grouped = data.groupby("query_id")
        for query_id, group in grouped:
            doc_dict = {
                row["doc_id"]: float(row["score"]) for _, row in group.iterrows()
            }
            converted_data[query_id] = doc_dict

    elif dict_dict_to_dict_list:
        for query_id, doc_scores in data.items():
            sorted_docs = [
                {doc_id: float(score)}
                for doc_id, score in sorted(
                    doc_scores.items(), key=lambda item: item[1], reverse=True
                )
            ]
            converted_data[query_id] = sorted_docs

    elif dict_list_to_dict_dict:
        for query_id, docs in data.items():
            doc_dict = {}
            for doc in docs:
                doc_dict.update(
                    {doc_id: float(score) for doc_id, score in doc.items()}
                )  # Normalização de score
            converted_data[query_id] = doc_dict

    elif dict_to_dict_list:
        for query_id, doc_scores in data.items():
            converted_data[query_id] = [
                {doc_id: float(score)} for doc_id, score in doc_scores.items()
            ]

    return converted_data


def convert_res_to_dict(res_file_path: str) -> Dict[str, Dict[str, float]]:
    results = {}

    with open(res_file_path, "r") as f:
        for line in f:
            segments = line.strip().split()
            qid = segments[0]
            docid = segments[2]
            score = float(segments[4])

            if qid not in results:
                results[qid] = {}
            results[qid][docid] = score

    return results


def parse_txt_to_pytrec_eval_format(file_path, top_k=None):
    results = {}

    with open(file_path, "r") as file:
        for line in file:
            parts = line.strip().split("\t")

            qid = parts[0]
            docid = parts[1]
            rank = int(parts[2])
            score = float(parts[3])

            if top_k is None or rank <= top_k:
                if qid not in results:
                    results[qid] = {}
                results[qid][docid] = score

    return results


def parse_jsonl_to_pytrec_eval_format(
    file_path: str,
    top_k: Optional[int] = None,
) -> Dict[str, Dict[str, float]]:
    results = {}

    with open(file_path, "r", encoding="utf-8") as file:
        for line in file:
            data = json.loads(line.strip())

            qid = str(data["query_id"])
            docid = str(data["doc_id"])
            score = float(data["score"])

            if qid not in results:
                results[qid] = {}

            results[qid][docid] = score

    if top_k is not None:
        for qid in results:
            sorted_docs = sorted(results[qid].items(), key=lambda x: x[1], reverse=True)
            results[qid] = dict(sorted_docs[:top_k])

    return results


def save_results_to_txt(results: Dict[str, Dict[str, float]], file_path: str):
    """
    Salva os resultados no formato esperado em um arquivo .txt.

    Formato esperado:
    query_id    doc_id    rank    score

    Args:
        results: Dicionário no formato {query_id: {doc_id: score, ...}}.
        file_path: Caminho do arquivo onde os resultados serão salvos.
    """
    os.makedirs(os.path.dirname(file_path), exist_ok=True)

    with open(file_path, "w") as f:
        for query_id, doc_ranking in results.items():
            sorted_docs = sorted(
                doc_ranking.items(), key=lambda item: item[1], reverse=True
            )

            for rank, (doc_id, score) in enumerate(sorted_docs, start=1):
                f.write(f"{query_id}\t{doc_id}\t{rank}\t{score:.6f}\n")

    print(f"Resultados salvos em: {file_path}")


def save_results_to_jsonl(
    results: Dict[str, Dict[str, float]],
    file_path: str,
    corpus: Dict[str, str] = None,
    queries: Dict[str, str] = None,
):
    os.makedirs(os.path.dirname(file_path), exist_ok=True)

    with open(file_path, "w", encoding="utf-8") as f:
        for qid, doc_ranking in results.items():
            query_text = queries.get(qid) if queries else None
            for doc_id, score in doc_ranking.items():
                doc_text = corpus.get(doc_id) if corpus else None
                record = {
                    "query_id": qid,
                    "doc_id": doc_id,
                    "score": score,
                }
                if query_text is not None:
                    record["query_text"] = query_text
                if doc_text is not None:
                    record["doc_text"] = doc_text
                f.write(json.dumps(record, ensure_ascii=False) + "\n")


def save_run_results(
    output_dir: str,
    run_info: Dict[str, Any],
    results: Dict[str, Any],
    metrics: Dict[str, Dict[str, float]],
    file_name: Optional[str] = None,
) -> str:
    os.makedirs(output_dir, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    if file_name is None:
        base_name = run_info.get("run_name") or run_info.get("dataset_name") or "run"
        file_name = f"{base_name}_report.json"

    output_path = os.path.join(output_dir, file_name)

    payload = {
        "run_info": {
            **run_info,
            "timestamp": timestamp,
        },
        "metrics": metrics,
    }

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    print(f"Saved run results to '{output_path}'.")

    return output_path
