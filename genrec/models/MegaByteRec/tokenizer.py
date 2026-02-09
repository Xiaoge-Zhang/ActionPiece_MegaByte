# genrec/models/MegaByteRec/tokenizer.py

from __future__ import annotations

from typing import Any, Dict

import torch
from torch.nn.utils.rnn import pad_sequence

from genrec.tokenizer import AbstractTokenizer


class MegaByteRecTokenizer(AbstractTokenizer):
  """v0 tokenizer: item-id next-item prediction."""

  def __init__(self, config: Dict[Any, Any], raw_dataset):
    super().__init__(config)
    self.raw_dataset = raw_dataset

    self.pad_id = int(config.get("pad_id", 0))
    self.max_item_seq_len = int(config.get("max_item_seq_len", 64))

    # Important: evaluator truncates labels at eos_token if present.
    # Use a value that will never appear.
    self.eos_token = -1

    # Build / fetch item2id mapping (AmazonReviews2014 stores it in id_mapping)
    if hasattr(raw_dataset, "id_mapping") and isinstance(raw_dataset.id_mapping, dict) and "item2id" in raw_dataset.id_mapping:
      self.item2id = raw_dataset.id_mapping["item2id"]   # ASIN -> int id (PAD=0 reserved)
    elif hasattr(raw_dataset, "item2id") and isinstance(raw_dataset.item2id, dict):
      self.item2id = raw_dataset.item2id
    elif hasattr(raw_dataset, "item2id_map") and isinstance(raw_dataset.item2id_map, dict):
      self.item2id = raw_dataset.item2id_map
    else:
      # fallback: build mapping on the fly (works, but less stable)
      self.item2id = {}

    # collate functions consumed by Pipeline
    self.collate_fn = {
        "train": self._collate,
        "val": self._collate,
        "test": self._collate,
    }

  @property
  def padding_token(self):
    return self.pad_id

  @property
  def max_token_seq_len(self):
    return self.max_item_seq_len

  @property
  def vocab_size(self):
    # +1 because IDs start at 1, 0 is pad
    return len(self.item2id) + 1

  def tokenize(self, split_datasets):
    """
    v0.5:
      - Train: expand each user sequence into multiple (prefix -> next item) examples
      - Val/Test: keep last-item only (same as v0) so evaluation is unchanged
    """

    max_len = self.max_item_seq_len

    def last_step(example):
      seq = self._to_ids(example["item_seq"])

      if len(seq) < 2:
        prefix = seq[-1:] if len(seq) == 1 else [self.pad_id]
        nxt = seq[-1] if len(seq) == 1 else self.pad_id
      else:
        prefix = seq[max(0, len(seq) - 1 - max_len):-1]
        nxt = seq[-1]

      return {"input_ids": prefix, "labels": [nxt]}

    def expand_train(batch):
      # batch["item_seq"] is a list of sequences
      input_ids_all = []
      labels_all = []

      for seq_raw in batch["item_seq"]:
        seq = self._to_ids(seq_raw)

        # need at least 2 items to form (prefix -> next)
        if len(seq) < 2:
          continue

        # generate examples for t = 1..len(seq)-1 :
        # prefix = seq[max(0, t-max_len):t], label = seq[t]
        for t in range(1, len(seq)):
          start = max(0, t - max_len)
          prefix = seq[start:t]
          nxt = seq[t]
          input_ids_all.append(prefix)
          labels_all.append([nxt])

      return {"input_ids": input_ids_all, "labels": labels_all}

    out = {}

    # Train: expanded
    out["train"] = split_datasets["train"].map(
      expand_train,
      batched=True,
      remove_columns=split_datasets["train"].column_names,
    )

    # Val/Test: last item only (same as before)
    for split in ["val", "test"]:
      out[split] = split_datasets[split].map(
        last_step,
        batched=False,
        remove_columns=split_datasets[split].column_names,
      )

    return out

  def _collate(self, batch):

    # batch: list[dict] with variable-length input_ids and labels length-1
    input_ids = [torch.tensor(x["input_ids"], dtype=torch.long) for x in batch]
    labels = torch.tensor([x["labels"][0] for x in batch], dtype=torch.long)  # (B,)

    input_ids = pad_sequence(input_ids, batch_first=True, padding_value=self.pad_id)
    if input_ids.size(1) > self.max_item_seq_len:
      input_ids = input_ids[:, -self.max_item_seq_len:]

    attention_mask = (input_ids != self.pad_id).long()

    # evaluator expects (B, L); we use L=1
    labels = labels.unsqueeze(1)

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
    }

  def _to_ids(self, seq):
    # seq is list of ASIN strings or ints
    out = []
    for x in seq:
      if isinstance(x, (int,)):
        out.append(int(x))
      else:
        # string ASIN
        if x not in self.item2id:
          # unseen item -> map to pad (or you can choose a dedicated UNK id)
          out.append(self.pad_id)
          continue
        out.append(self.item2id[x])
    return out

