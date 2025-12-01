import math
import os
from typing import Dict, List, Optional

import numpy as np
import torch
from npy_append_array import NpyAppendArray
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModel

from core.models.model_base import ModelBase


class VanillaTransformerWrapper(ModelBase):
    def __init__(
        self,
        model_name: str,
        device: Optional[str] = None,
        model: Optional[torch.nn.Module] = None,
        pooling: str = "cls",
        max_length: int = 512,
        **kwargs,
    ):
        self.model_name = model_name
        self.device = device
        self.model = model
        self.tokenizer = None
        self.embeddings = {"corpus": [], "queries": []}
        self.pooling = pooling
        self.max_length = max_length

        self.load_model(**kwargs)

    def load_model(self, **kwargs):
        print(f"Initializing loading of vanilla transformer encoder model: {self.model_name}")

        if not self.device:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        if isinstance(self.model_name, str):
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name, **kwargs)
            self.model = AutoModel.from_pretrained(self.model_name)
            self.model.to(self.device)
            self.model.eval()
            print(f"Model set to device: {self.device}")
        else:
            raise ValueError("model_name must be a string")

    def _encode_batch(self, sentences: List[str]) -> np.ndarray:
        encoded = self.tokenizer(
            sentences,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        ).to(self.device)

        with torch.no_grad():
            outputs = self.model(**encoded)
            last_hidden_state = outputs.last_hidden_state

        if self.pooling == "cls":
            embeddings = last_hidden_state[:, 0]
        elif self.pooling == "mean":
            mask = encoded["attention_mask"].unsqueeze(-1)
            summed = (last_hidden_state * mask).sum(dim=1)
            counts = mask.sum(dim=1).clamp(min=1e-9)
            embeddings = summed / counts
        else:
            raise ValueError(f"Unsupported pooling: {self.pooling}")

        return embeddings.cpu().numpy()

    def encode_corpus(self, texts: Dict[str, str], **kwargs) -> Dict[str, List[float]]:
        content = list(texts.values())
        embeddings = self.encode_sentences(
            sentences=content,
            embeddings_origin="documents",
            **kwargs,
        )
        if embeddings:
            return {id: emb for id, emb in zip(texts.keys(), embeddings)}

    def encode_queries(self, texts: Dict[str, str], **kwargs) -> Dict[str, List[float]]:
        content = list(texts.values())
        embeddings = self.encode_sentences(
            sentences=content,
            embeddings_origin="queries",
            **kwargs,
        )
        if embeddings:
            return {id: emb for id, emb in zip(texts.keys(), embeddings)}

    def encode_sentences(
        self,
        sentences: List[str],
        batch_size: int = 32,
        save_path: Optional[str] = None,
        num_save_points: int = 4,
        embeddings_origin: Optional[str] = None,
        **kwargs,
    ):
        file_path = None

        if save_path:
            model_safe_name = self.model_name.replace("/", "_")
            if embeddings_origin:
                file_path = f"{save_path}/{embeddings_origin}-{model_safe_name}.npy"
            else:
                file_path = f"{save_path}/{model_safe_name}.npy"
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

        embeddings: List[np.ndarray] = []

        for i, start in tqdm(
            enumerate(range(0, len(sentences), batch_size), start=1),
            desc="Encoding sentences (vanilla transformer encoder)",
            total=total_batches,
        ):
            batch = sentences[start : start + batch_size]
            batch_embeddings = self._encode_batch(batch)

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
        return f"VanillaTransformerWrapper({self.model_name})"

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
                    print("file_path:", file_path)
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
