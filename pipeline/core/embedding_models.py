"""Registry and wrappers for non-Qwen embedding models used in the precision experiment.

Each of these models has a different architecture/pooling convention than the
Qwen3-Embedding family wrapped by `MRLEmbedder` (decoder-only, last-token pooling).
This module implements the officially recommended usage for each one: pooling
strategy, optional text prefix, and the correct Matryoshka truncation order
(pool -> slice to `dimensao` -> L2-normalize the slice), per each model card.

NOTE: `MRLEmbedder.gerar_embeddings` (Qwen family) normalizes the FULL embedding
THEN slices it, so truncated Qwen vectors are NOT re-normalized to unit norm.
That quirk is kept as-is for backward-compatibility with the legacy (non-renormalized) runs. The models registered here instead
follow the standard MRL convention (slice, then re-normalize), matching what
each model's own documentation recommends.
"""

from __future__ import annotations

import os

os.environ.setdefault("HSA_OVERRIDE_GFX_VERSION", "10.3.0")
# expandable_segments:True raises a spurious hipErrorOutOfMemory on torch 2.12 + ROCm 7.2 (2026-11-23).

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer


@dataclass(frozen=True)
class EmbeddingModelSpec:
    model_name: str
    native_dim: int
    matryoshka_dims: list[int]
    pooling: str  # 'mean' | 'cls' | 'mean_layernorm' | 'jina_encode'
    prefix: str | None = None
    trust_remote_code: bool = False
    model_kwargs: dict[str, Any] = field(default_factory=dict)
    note: str = ""
    # False for the baselines: same truncation protocol, but no Matryoshka training.
    mrl_trained: bool = True
    batch_size_cuda: int = 8


# Native dims / matryoshka levels per each model's card. Pooling/prefix chosen
# to match each model's official usage example for a symmetric (non-retrieval)
# clustering task.
MODEL_REGISTRY: dict[str, EmbeddingModelSpec] = {
    "jinaai/jina-embeddings-v3": EmbeddingModelSpec(
        model_name="jinaai/jina-embeddings-v3",
        native_dim=1024,
        matryoshka_dims=[32, 64, 128, 256, 512, 768, 1024],
        pooling="jina_encode",
        trust_remote_code=True,
        note="CC BY-NC 4.0 (non-commercial license) -- fine for this thesis, not for commercial reuse.",
    ),
    "nomic-ai/nomic-embed-text-v1.5": EmbeddingModelSpec(
        model_name="nomic-ai/nomic-embed-text-v1.5",
        native_dim=768,
        matryoshka_dims=[64, 128, 256, 512, 768],
        pooling="mean_layernorm",
        prefix="clustering: ",
        trust_remote_code=True,
        note="Prefix 'clustering: ' is the model's documented task instruction for topic/cluster discovery.",
    ),
    "ibm-granite/granite-embedding-311m-multilingual-r2": EmbeddingModelSpec(
        model_name="ibm-granite/granite-embedding-311m-multilingual-r2",
        native_dim=768,
        matryoshka_dims=[128, 256, 384, 512, 768],
        pooling="cls",
        note="Multilingual (52 enhanced languages, incl. Portuguese).",
    ),
    "Snowflake/snowflake-arctic-embed-m-v1.5": EmbeddingModelSpec(
        model_name="Snowflake/snowflake-arctic-embed-m-v1.5",
        native_dim=768,
        matryoshka_dims=[256, 768],
        pooling="cls",
        model_kwargs={"add_pooling_layer": False},
        note="Query prefix intentionally omitted: we embed all documents symmetrically for clustering.",
    ),
    "mixedbread-ai/mxbai-embed-large-v1": EmbeddingModelSpec(
        model_name="mixedbread-ai/mxbai-embed-large-v1",
        native_dim=1024,
        matryoshka_dims=[64, 128, 256, 512, 1024],
        pooling="cls",
        note="English-only model, included per explicit request; expect weaker results on pt-BR text.",
    ),
    # ---- Baselines: no Matryoshka training. Truncation (slice + re-normalize) is applied
    # exactly as for the MRL models, so any gap isolates the effect of MRL training. ----
    "Qwen/Qwen3-0.6B": EmbeddingModelSpec(
        model_name="Qwen/Qwen3-0.6B",
        native_dim=1024,
        matryoshka_dims=[],
        pooling="mean",
        mrl_trained=False,
        note="Raw LLM, same backbone size as Qwen3-Embedding-0.6B but no embedding/MRL training. Mean pooling.",
    ),
    "Qwen/Qwen3-4B": EmbeddingModelSpec(
        model_name="Qwen/Qwen3-4B",
        native_dim=2560,
        matryoshka_dims=[],
        pooling="mean",
        mrl_trained=False,
        batch_size_cuda=2,
        note="Raw LLM, same backbone size as Qwen3-Embedding-4B but no embedding/MRL training. Mean pooling.",
    ),
    "BAAI/bge-m3": EmbeddingModelSpec(
        model_name="BAAI/bge-m3",
        native_dim=1024,
        matryoshka_dims=[],
        pooling="cls",
        mrl_trained=False,
        note="568M multilingual dense retriever; ~size of Qwen3-Embedding-0.6B / jina-v3. CLS pooling (official dense mode).",
    ),
    "intfloat/multilingual-e5-large": EmbeddingModelSpec(
        model_name="intfloat/multilingual-e5-large",
        native_dim=1024,
        matryoshka_dims=[],
        pooling="mean",
        prefix="query: ",
        mrl_trained=False,
        note="560M; 'query: ' is the documented prefix for symmetric tasks (clustering).",
    ),
    "intfloat/multilingual-e5-base": EmbeddingModelSpec(
        model_name="intfloat/multilingual-e5-base",
        native_dim=768,
        matryoshka_dims=[],
        pooling="mean",
        prefix="query: ",
        mrl_trained=False,
        note="278M multilingual; closest well-known size to granite-311m.",
    ),
    "nomic-ai/nomic-embed-text-v1": EmbeddingModelSpec(
        model_name="nomic-ai/nomic-embed-text-v1",
        native_dim=768,
        matryoshka_dims=[],
        pooling="mean",
        prefix="clustering: ",
        trust_remote_code=True,
        mrl_trained=False,
        note="Predecessor of nomic-embed-text-v1.5 (same architecture, trained without MRL). Mean pooling + L2.",
    ),
    "Snowflake/snowflake-arctic-embed-m": EmbeddingModelSpec(
        model_name="Snowflake/snowflake-arctic-embed-m",
        native_dim=768,
        matryoshka_dims=[],
        pooling="cls",
        model_kwargs={"add_pooling_layer": False},
        mrl_trained=False,
        note="Predecessor of arctic-embed-m-v1.5 (same architecture, no MRL).",
    ),
    "BAAI/bge-large-en-v1.5": EmbeddingModelSpec(
        model_name="BAAI/bge-large-en-v1.5",
        native_dim=1024,
        matryoshka_dims=[],
        pooling="cls",
        mrl_trained=False,
        note="335M English-only; same size/language class as mxbai-embed-large-v1.",
    ),
}


def _mean_pool(last_hidden_state: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    mask = attention_mask.unsqueeze(-1).expand(last_hidden_state.size()).float()
    summed = torch.sum(last_hidden_state * mask, dim=1)
    counts = torch.clamp(mask.sum(dim=1), min=1e-9)
    return summed / counts


_JINA_COMPAT_PATCH_APPLIED = False


def _apply_jina_compat_patch() -> None:
    """jina-embeddings-v3's remote code predates transformers' `all_tied_weights_keys`
    attribute (introduced in newer transformers versions), causing an AttributeError
    inside `_move_missing_keys_from_meta_to_device` during `from_pretrained`. Default
    it to an empty dict (no tied weights) right before that method runs -- safe for
    an encoder-only embedding model with no LM head.
    """
    global _JINA_COMPAT_PATCH_APPLIED
    if _JINA_COMPAT_PATCH_APPLIED:
        return
    import transformers.modeling_utils as hf_modeling_utils

    original = hf_modeling_utils.PreTrainedModel._move_missing_keys_from_meta_to_device

    def patched(self, *args, **kwargs):
        if not hasattr(self, "all_tied_weights_keys"):
            self.all_tied_weights_keys = {}
        return original(self, *args, **kwargs)

    hf_modeling_utils.PreTrainedModel._move_missing_keys_from_meta_to_device = patched
    _JINA_COMPAT_PATCH_APPLIED = True


class GenericEmbedder:
    """Interface-compatible with MRLEmbedder: exposes `.model_name` and
    `.gerar_embeddings(textos, dimensao)`. Wraps any model in MODEL_REGISTRY,
    applying that model's own pooling/prefix/truncation convention.
    """

    def __init__(
        self,
        model_name: str,
        max_length: int = 512,
        batch_size_cuda: int | None = None,
        batch_size_cpu: int = 16,
    ):
        if model_name not in MODEL_REGISTRY:
            raise ValueError(f"Unknown model '{model_name}'. Known: {list(MODEL_REGISTRY)}")
        self.spec = MODEL_REGISTRY[model_name]
        batch_size_cuda = batch_size_cuda or self.spec.batch_size_cuda
        self.model_name = model_name
        self.max_length = max_length
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model_dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        self.batch_size = batch_size_cuda if self.device.type == "cuda" else batch_size_cpu

        load_kwargs = dict(self.spec.model_kwargs)
        if self.spec.pooling == "jina_encode":
            _apply_jina_compat_patch()
        self.model = AutoModel.from_pretrained(
            model_name,
            trust_remote_code=self.spec.trust_remote_code,
            dtype=self.model_dtype,
            **load_kwargs,
        ).to(self.device)
        self.model.eval()

        self.tokenizer = None
        if self.spec.pooling != "jina_encode":
            self.tokenizer = AutoTokenizer.from_pretrained(
                model_name, trust_remote_code=self.spec.trust_remote_code
            )

    def gerar_embeddings(self, textos: list, dimensao: int = 768) -> np.ndarray:
        print(f"[{self.model_name}] Gerando embeddings na dimensão {dimensao}...")

        if self.spec.pooling == "jina_encode":
            return self._gerar_embeddings_jina(textos, dimensao)

        textos = [f"{self.spec.prefix}{t}" for t in textos] if self.spec.prefix else list(textos)
        all_embeddings = []

        for start in range(0, len(textos), self.batch_size):
            batch = textos[start:start + self.batch_size]
            enc = self.tokenizer(
                batch, padding=True, truncation=True, max_length=self.max_length, return_tensors="pt",
            ).to(self.device)

            with torch.inference_mode():
                outputs = self.model(**enc)

            if self.spec.pooling == "cls":
                pooled = outputs.last_hidden_state[:, 0]
            elif self.spec.pooling == "mean":
                pooled = _mean_pool(outputs.last_hidden_state, enc["attention_mask"])
            elif self.spec.pooling == "mean_layernorm":
                pooled = _mean_pool(outputs.last_hidden_state, enc["attention_mask"])
                pooled = F.layer_norm(pooled, normalized_shape=(pooled.shape[-1],))
            else:
                raise ValueError(f"Unknown pooling strategy: {self.spec.pooling}")

            truncated = F.normalize(pooled[:, :dimensao], p=2, dim=1)
            all_embeddings.append(truncated.float().cpu().numpy())

        return np.concatenate(all_embeddings, axis=0)

    def _gerar_embeddings_jina(self, textos: list, dimensao: int) -> np.ndarray:
        all_embeddings = []
        for start in range(0, len(textos), self.batch_size):
            batch = textos[start:start + self.batch_size]
            with torch.inference_mode():
                emb = self.model.encode(
                    batch, task="separation", truncate_dim=dimensao, max_length=self.max_length
                )
            all_embeddings.append(np.asarray(emb))
        return np.concatenate(all_embeddings, axis=0)


def build_embedder(model_name: str):
    """Factory: models in MODEL_REGISTRY use GenericEmbedder, other Qwen models use MRLEmbedder."""
    if model_name in MODEL_REGISTRY:
        return GenericEmbedder(model_name)
    if model_name.startswith("Qwen/"):
        try:
            from .mrl_embedding import MRLEmbedder
        except ImportError:
            from core.mrl_embedding import MRLEmbedder
        return MRLEmbedder(model_name)
    return GenericEmbedder(model_name)
