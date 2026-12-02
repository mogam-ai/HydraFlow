"""BiGRU predictor (sequence -> scalar MRL/TE regression), used as the
evaluation oracle for generated 5'UTRs. Trained with MSE (see train_gru.py).
"""

import numpy as np
import torch
import torch.nn as nn


def seq_to_onehot(seq: str, maxlen: int = 100):
    """DNA/RNA → [maxlen, 4] one-hot. Left-truncate (keep 3' end), right-pad with 0.
    Returns (array, length)."""
    nt_map = {"A": 0, "C": 1, "G": 2, "T": 3, "U": 3}
    encoded = [nt_map.get(c, 0) for c in seq.upper() if c in nt_map][-maxlen:]
    L = len(encoded)
    arr = np.zeros((maxlen, 4), dtype=np.float32)
    if L > 0:
        arr[:L] = np.eye(4, dtype=np.float32)[encoded]
    return arr, L


class BiGRUMRLPredictor(nn.Module):
    """BiGRU over [B, L, 4] nucleotide channels -> scalar RL.

    The input may be a hard one-hot encoding or a soft probability
    distribution over {A, C, G, U}; both are valid [B, L, 4] float tensors,
    so the same module serves training (one-hot) and differentiable
    constrained sampling (soft).
    """

    def __init__(self, hidden_size: int = 64, num_layers: int = 2, dropout: float = 0.2):
        super().__init__()
        self.gru = nn.GRU(
            4, hidden_size, num_layers,
            batch_first=True, bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_size * 2, 1)

    def forward(self, seq: torch.Tensor, lengths: torch.Tensor = None) -> torch.Tensor:
        """seq: [B, L, 4] right-padded channels, lengths: [B] (optional).

        Returns predicted RL [B] in raw units.
        """
        if lengths is None:
            lengths = (seq.sum(-1) != 0).sum(1)
        packed = nn.utils.rnn.pack_padded_sequence(
            seq, lengths.cpu().clamp(min=1), batch_first=True, enforce_sorted=False
        )
        out, _ = self.gru(packed)
        out, _ = nn.utils.rnn.pad_packed_sequence(out, batch_first=True)
        # Bidirectional: forward hidden at last valid step + backward hidden at first step
        hs = self.gru.hidden_size
        forward_last = out[torch.arange(len(lengths), device=out.device), (lengths.long() - 1).clamp(min=0), :hs]
        backward_first = out[:, 0, hs:]
        h = torch.cat([forward_last, backward_first], dim=1)
        h = self.drop(h)
        return self.fc(h).squeeze(-1)
