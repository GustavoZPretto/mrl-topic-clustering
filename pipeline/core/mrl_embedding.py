import os

os.environ.setdefault("HSA_OVERRIDE_GFX_VERSION", "10.3.0")
# expandable_segments:True raises a spurious hipErrorOutOfMemory on torch 2.12 + ROCm 7.2 (2026-11-23).

import numpy as np
import torch
import torch.nn.functional as F

from torch import Tensor
from transformers import AutoModel, AutoTokenizer

class MRLEmbedder:
    def __init__(
        self,
        model_name: str = 'Qwen/Qwen3-Embedding-0.6B',
        max_length: int = 512,
        batch_size_cuda: int = 1,
        batch_size_cpu: int = 8,
    ):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model_dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        self.model_name = model_name
        self.max_length = max_length
        self.batch_size = batch_size_cuda if self.device.type == "cuda" else batch_size_cpu
        self.instruction: str | None = None  # format from the Qwen3-Embedding model card

        self.tokenizer = AutoTokenizer.from_pretrained(model_name, padding_side='left')
        self.model = AutoModel.from_pretrained(
            model_name,
            dtype=self.model_dtype,
        ).to(self.device)
        self.model.eval()

    @staticmethod
    def last_token_pool(last_hidden_states: Tensor, attention_mask: Tensor) -> Tensor:
        left_padding = (attention_mask[:, -1].sum() == attention_mask.shape[0])
        if left_padding:
            return last_hidden_states[:, -1]

        sequence_lengths = attention_mask.sum(dim=1) - 1
        batch_size = last_hidden_states.shape[0]
        return last_hidden_states[torch.arange(batch_size, device=last_hidden_states.device), sequence_lengths]
    
    def gerar_embeddings(self, textos: list, dimensao: int = 768) -> np.ndarray:
        """
        Gera embeddings com o modelo Qwen e os trunca para a dimensão desejada.
        Processa em batches para melhor eficiência de memória.
        """
        print(f"Gerando embeddings na dimensão {dimensao}...")
        if self.instruction:
            textos = [f"Instruct: {self.instruction}\nQuery:{t}" for t in textos]
        all_embeddings = []

        for start_index in range(0, len(textos), self.batch_size):
            batch_textos = textos[start_index:start_index + self.batch_size]
            batch_dict = self.tokenizer(
                batch_textos,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            ).to(self.device)

            with torch.inference_mode():
                outputs = self.model(**batch_dict)

            batch_embeddings = self.last_token_pool(outputs.last_hidden_state, batch_dict['attention_mask'])
            batch_embeddings = F.normalize(batch_embeddings, p=2, dim=1)
            all_embeddings.append(batch_embeddings[:, :dimensao].cpu().numpy())

        return np.concatenate(all_embeddings, axis=0)