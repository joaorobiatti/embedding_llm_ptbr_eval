import math
import os
from typing import Dict, List, Optional

import numpy as np
import torch
from npy_append_array import NpyAppendArray
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

from core.models.model_base import ModelBase


class SentenceTransformersWrapper(ModelBase):

    def __init__(
        self,
        model_name: str,
        device: Optional[str] = None,
        model: Optional[str] = None,
        docs_prompt_name: Optional[str] = None,
        queries_prompt_name: Optional[str] = None,
        docs_prompt: Optional[str] = None,
        queries_prompt: Optional[str] = None,
        task_description: Optional[str] = None,
        **kwargs,
    ):
        self.model_name = model_name
        self.device = device
        self.model = model
        self.prompt_name = {
            "documents": docs_prompt_name,
            "queries": queries_prompt_name,
        }
        self.prompt = {
            "documents": docs_prompt,
            "queries": queries_prompt,
        }
        self.embeddings = {"corpus": [], "queries": []}
        self.task_description = task_description

        self.load_model(**kwargs)

    def __get_detailed_instruct(self, task_description: str, query: str) -> str:
        return f"Instruct: {task_description}\nQuery: {query}"

    def load_model(self, **kwargs):
        print(f"Initializing loading of model: {self.model_name}")

        if not self.device:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        if isinstance(self.model_name, str):
            self.model = SentenceTransformer(
                self.model_name,
                device=self.device,
                trust_remote_code=True,
                **kwargs,
            )
            print(f"Model set to device: {self.device}")
        else:
            raise ValueError("model_name must be a string")

    def encode_corpus(self, texts: Dict[str, str], **kwargs) -> Dict[str, List[float]]:
        content = list(texts.values())

        docs_task = kwargs.pop("docs_task", None)
        effective_prompt_name = self.prompt_name["documents"]
        effective_prompt = self.prompt["documents"]

        if docs_task is not None:
            kwargs["task"] = docs_task
            if effective_prompt_name is None:
                effective_prompt_name = docs_task

        embeddings = self.encode_sentences(
            sentences=content,
            prompt_name=effective_prompt_name,
            prompt=effective_prompt,
            embeddings_origin="documents",
            **kwargs,
        )
        if embeddings:
            return {id: embeddings for id, embeddings in zip(texts.keys(), embeddings)}

    def encode_queries(self, texts: Dict[str, str], **kwargs) -> Dict[str, List[float]]:
        aux = texts.copy()

        if self.task_description:
            for qid, query in aux.items():
                aux[qid] = self.__get_detailed_instruct(
                    task_description=self.task_description, query=query
                )

        content = list(aux.values())

        queries_task = kwargs.pop("queries_task", None)
        effective_prompt_name = self.prompt_name["queries"]
        effective_prompt = self.prompt["queries"]

        if queries_task is not None:
            kwargs["task"] = queries_task
            if effective_prompt_name is None:
                effective_prompt_name = queries_task

        embeddings = self.encode_sentences(
            sentences=content,
            prompt_name=effective_prompt_name,
            prompt=effective_prompt,
            embeddings_origin="queries",
            **kwargs,
        )
        if embeddings:
            return {id: embeddings for id, embeddings in zip(texts.keys(), embeddings)}

    def encode_sentences(
        self,
        sentences: List[str],
        batch_size: int = 32,
        save_path: Optional[str] = None,
        num_save_points: int = 4,
        prompt_name: Optional[str] = None,
        prompt: Optional[str] = None,
        embeddings_origin: Optional[str] = None,
        **kwargs,
    ):
        file_path = None

        if save_path:
            if embeddings_origin:
                file_path = f"{save_path}/{embeddings_origin}-{self.model_name}.npy"
            else:
                file_path = f"{save_path}/{self.model_name}.npy"
            os.makedirs(os.path.dirname(file_path), exist_ok=True)

        if len(sentences) == 0:
            if file_path:
                print(f"All embeddings saved to {file_path}")
            return []

        total_batches = math.ceil(len(sentences) / batch_size)
        save_points = {
            int(total_batches * (i / num_save_points))
            for i in range(1, num_save_points + 1)
        }

        embeddings = []
        for i, start in tqdm(
            enumerate(range(0, len(sentences), batch_size), start=1),
            desc="Encoding sentences",
            total=total_batches,
        ):
            batch = sentences[start : start + batch_size]
            batch_embeddings = self.model.encode(
                batch,
                batch_size=batch_size,
                prompt=prompt,
                prompt_name=prompt_name,
                **kwargs,
            )

            if file_path:
                numpy_embeddings = np.array(batch_embeddings)

                with NpyAppendArray(file_path) as npaa:
                    npaa.append(numpy_embeddings)

                if i in save_points:
                    print(
                        f"Saving embeddings at {int(i / total_batches * 100)}% progress."
                    )
                embeddings.extend(batch_embeddings)
                torch.cuda.empty_cache()
            else:
                embeddings.extend(batch_embeddings)
                torch.cuda.empty_cache()

        if file_path:
            print(f"All embeddings saved to {file_path}")
            return embeddings
        else:
            return embeddings

    def __repr__(self):
        return f"SentenceTransformers({self.model_name})"

    def load_doc_embeddings_from_path(
        self,
        path: str,
        use_mmap: bool = False,
        multiple_files: int = None,
        dtype=np.float32,
    ):
        try:
            print(multiple_files)
            if multiple_files:
                embeddings_list = []
                for i in range(multiple_files):
                    file_path = f"{path}_{i}.npy"
                    print("file_path: ", file_path)
                    if use_mmap:
                        embeddings = np.load(file_path, mmap_mode="r").astype(dtype)
                    else:
                        embeddings = np.load(file_path).astype(dtype)
                    embeddings_list.extend(embeddings)
                self.embeddings["corpus"] = np.array(embeddings_list, dtype=dtype)
                print(f"Loaded corpus embeddings list from {file_path}...")
            else:
                if use_mmap:
                    embeddings = np.load(path, mmap_mode="r").astype(dtype)
                    self.embeddings["corpus"] = embeddings
                else:
                    embeddings = np.load(path, allow_pickle=True).astype(dtype)
                    self.embeddings["corpus"] = embeddings.tolist()
                print(f"Loaded corpus embeddings from {path}...")
        except Exception as e:
            print(f"Error to load corpus embeddings from path: {e}")

    def load_query_embeddings_from_path(self, path: str, dtype=np.float32):
        try:
            embeddings = np.load(path).astype(dtype)
            self.embeddings["queries"] = embeddings.tolist()
            print(f"Loaded query embeddings from {path}...")
        except Exception as e:
            print(f"Error to load query embeddings from path: {e}")
