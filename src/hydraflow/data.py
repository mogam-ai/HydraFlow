"""Data loading and tokenization."""

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from fairseq import options, tasks
from fairseq.data.data_utils import collate_tokens


def load_dictionary(dict_dir: str):
    parser = options.get_generation_parser(default_task="masked_lm_span")
    args = options.parse_args_and_arch(parser, [dict_dir])
    task = tasks.setup_task(args)
    return task.source_dictionary


def tokenize(seq: str, dictionary) -> torch.Tensor:
    chars = "<s> " + " ".join(list(seq))
    return dictionary.encode_line(chars, add_if_not_exist=False).long()


class RNADataset(Dataset):
    """5'UTR sequence dataset with optional per-row conditioning values."""

    def __init__(self, dictionary, sequences, conditions=None):
        self.dictionary = dictionary
        self.sequences = sequences    # list[str]
        self.conditions = conditions  # None or list of [K] floats per row

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, idx):
        tokens = tokenize(self.sequences[idx], self.dictionary)
        if self.conditions is not None:
            cond = torch.tensor(self.conditions[idx], dtype=torch.float32)
        else:
            cond = torch.tensor([], dtype=torch.float32)
        return tokens, cond


def _normalize_series(s: pd.Series) -> pd.Series:
    """Uppercase + RNA(U) -> DNA(T) to match the tokenizer alphabet."""
    return s.astype(str).str.upper().str.replace("U", "T", regex=False)


def build_dataloaders(
    csv_path, dictionary, batch_size, val_ratio, seed,
    cond_cols=None, max_len=None, num_workers=0,
    left_pad=False, binarize_cond=None, fixed_length=None,
):
    """Build train/val dataloaders from a CSV with a ``sequence`` column.

    Args:
        max_len: optional max sequence length (nucleotides) filter. Longer
            sequences are dropped (token budget = max_len + BOS/EOS).
        fixed_length: if set, pad every batch out to exactly this token width
            (e.g. max_len + 2 for BOS/EOS) on the same side as ``left_pad``.
            ``collate_tokens`` alone pads only to each batch's own local max,
            so a batch of short sequences would otherwise stay narrower.
            Batches already at or above this width are left as-is.
        num_workers: DataLoader worker processes. >0 parallelizes the per-item
            tokenization.
        left_pad: if True, right-align sequences (pad on the left) so the
            3'-end-adjacent region sits at a fixed relative position across
            lengths. Default False matches base-model training.
        binarize_cond: optional {column_name: threshold} mapping, replacing
            that cond_cols column with 1{value >= threshold}. Lets a
            CFG-conditional model train on the same binary class event the
            class-conditional guidance heads use, so every method targets the
            same event.
    """
    df = pd.read_csv(csv_path)

    # Sequence length is invariant under uppercase / U->T, so compute it on the
    # raw strings before normalization.
    lengths_all = df["sequence"].str.len().to_numpy()

    # Filter before normalization so we never normalize the rows we discard.
    if max_len is not None:
        keep = lengths_all <= max_len
        print(f"  length <= {max_len} nt: {int(keep.sum())} ({int((~keep).sum())} dropped)")
        df = df[keep].reset_index(drop=True)

    df["sequence"] = _normalize_series(df["sequence"])

    if cond_cols and binarize_cond:
        for col, threshold in binarize_cond.items():
            if col not in cond_cols:
                raise ValueError(f"binarize_cond column {col!r} must be one of cond_cols {cond_cols}.")
            df[col] = (df[col] >= threshold).astype(np.float32)

    conditions = df[cond_cols].values.tolist() if cond_cols else None  # list of [K] per row
    sequences = df["sequence"].tolist()

    rng = np.random.RandomState(seed)
    indices = rng.permutation(len(sequences))
    split = int(len(sequences) * (1 - val_ratio))
    tr_idx, va_idx = indices[:split], indices[split:]

    def _subset(data, idxs):
        return [data[i] for i in idxs] if data is not None else None

    train_ds = RNADataset(dictionary, _subset(sequences, tr_idx), _subset(conditions, tr_idx))
    val_ds = RNADataset(dictionary, _subset(sequences, va_idx), _subset(conditions, va_idx))

    pad_idx = dictionary.pad()
    eos_idx = dictionary.eos()

    def collate(batch):
        tokens = [b[0] for b in batch]
        conds = torch.stack([b[1] for b in batch])
        token_batch = collate_tokens(tokens, pad_idx=pad_idx, eos_idx=eos_idx, left_pad=left_pad).long()
        if fixed_length is not None and token_batch.shape[1] < fixed_length:
            pad_width = fixed_length - token_batch.shape[1]
            pad_block = token_batch.new_full((token_batch.shape[0], pad_width), pad_idx)
            token_batch = torch.cat(
                [pad_block, token_batch] if left_pad else [token_batch, pad_block], dim=1
            )
        return token_batch, conds

    dl_kwargs = dict(
        collate_fn=collate,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=num_workers > 0,
    )
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, **dl_kwargs)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, **dl_kwargs)

    print(f"Train: {len(train_ds)}, Val: {len(val_ds)}")
    return train_loader, val_loader
