# genrec/models/MegaByteRec/model.py

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, Dict

import torch
import torch.nn as nn
import torch.nn.functional as F

from .megabyte import MEGABYTE


class MegaByteRec(nn.Module):
  """v0: next-item prediction as autoregressive LM over item IDs using MegaByte."""

  def __init__(self, config: Dict[Any, Any], raw_dataset, tokenizer):
    super().__init__()
    self.config = config
    self.raw_dataset = raw_dataset
    self.tokenizer = tokenizer

    vocab_size = int(tokenizer.vocab_size)

    dim = tuple(config.get("dim", [256, 128]))
    depth = tuple(config.get("depth", [4, 2]))
    max_seq_len = tuple(config.get("max_seq_len", [16, 4]))

    heads = int(config.get("heads", 8))
    dim_head = int(config.get("dim_head", 64))
    dropout = float(config.get("dropout", 0.1))

    self.backbone = MEGABYTE(
      num_tokens=vocab_size,
      dim=dim,
      depth=depth,
      max_seq_len=max_seq_len,
      heads=heads,
      dim_head=dim_head,
      attn_dropout=dropout,
      ff_dropout=dropout,
      pad_id=int(getattr(self.tokenizer, "pad_id", config.get("pad_id", 0))),
    )

  def forward(self, batch: Dict[str, torch.Tensor]):
    """
    batch:
      input_ids: (B, T)
      labels: (B, 1)  true next item
    """
    x = batch["input_ids"]
    y = batch["labels"][:, 0]  # (B,)

    logits = self.backbone(x)  # (B, T, V)
    last_logits = logits[:, -1, :]  # (B, V)

    loss = F.cross_entropy(last_logits, y, reduction="mean")
    return SimpleNamespace(loss=loss, logits=logits)

  @torch.no_grad()
  def generate(self, batch: Dict[str, torch.Tensor], n_return_sequences: int = 10):
    """
    Returns preds shaped (B, K, 1) for compatibility with Evaluator.
    """
    x = batch["input_ids"]
    logits = self.backbone(x)
    last_logits = logits[:, -1, :]

    topk = torch.topk(last_logits, k=n_return_sequences, dim=-1).indices  # (B, K)
    return topk.unsqueeze(-1)  # (B, K, 1)

  @property
  def n_parameters(self) -> str:
    emb = 0
    non_emb = 0
    for n, p in self.named_parameters():
      if not p.requires_grad:
        continue
      if "emb" in n or "token_emb" in n:
        emb += p.numel()
      else:
        non_emb += p.numel()
    total = emb + non_emb
    return f"#Embedding parameters: {emb}\n#Non-embedding parameters: {non_emb}\n#Total trainable parameters: {total}"

