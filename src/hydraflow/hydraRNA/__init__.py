"""
Vendored copy of HydraRNA (https://github.com/GuipengLi/HydraRNA).

Copyright (c) 2025, Guipeng Li. Licensed under the MIT license; see the
LICENSE file in this directory for the full text.

Modifications made for this work:
  - model.py: added AdaLNZero and the adaLN-zero conditioning path used to
    inject the flow-matching time/condition embedding into the encoder.
  - trimmed to the modules this project needs (encoder, MHA, Hydra, ops);
    the upstream training/task code and the bidirectional Mamba kernels are
    not included.
"""
from .model import (
    HydraAttRNAModel,
    HydraAttRNAEncoder,
    HydraAttRNALMHead,
    AdaLNZero,
    base_architecture,
    xlm_architecture,
)
from .mha import MHA, FeedforwardNN
from .hydra import Hydra

from argparse import Namespace
import torch


def build_hydraRNA(
    weight_path: str | None = None,
    n_layer: int = 12,
    embed_dim: int = 1024,
    att_layers: list[int] | None = None,
    max_positions: int = 10242,
    vocab_size: int = 20,
    padding_idx: int = 1,
    adaln: bool = False,
    cond_dim: int | None = None,
) -> HydraAttRNAEncoder:
    """Build a standalone HydraAttRNAEncoder and optionally load pretrained weights.

    The returned encoder has the same structure as the original fairseq model's
    ``encoder`` attribute, so ``state_dict`` keys are directly compatible with
    the official checkpoint (after stripping the ``encoder.`` prefix).

    Args:
        weight_path: path to the official ``HydraRNA_model.pt`` checkpoint,
            or a flow-training checkpoint saved with ``adaln=True``.
            If *None*, returns a randomly-initialised encoder.
        adaln: if True, each layer's LayerNorm is wrapped with AdaLNZero.
            Pretrained (non-adaln) checkpoints are auto-mapped on load.
    """
    if att_layers is None:
        att_layers = [5, 11]

    # Build a minimal args namespace that mirrors xlm_architecture defaults
    args = Namespace(
        n_layer=n_layer,
        Att_layers=att_layers,
        encoder_embed_dim=embed_dim,
        max_positions=max_positions,
        tokens_per_sample=max_positions,
        encoder_layers_to_keep=None,
    )
    base_architecture(args)

    # Lightweight dictionary stub so HydraAttRNAEncoder can be constructed
    # without a real fairseq Dictionary object.
    class _DictStub:
        _SYMBOLS = ['<s>','<pad>','</s>','<unk>','A','T','G','C','N','R','Y','K','M','W','S','D','H','V','B','<mask>']
        def __init__(self, n, pad):
            self._n = n
            self._pad = pad
            self.symbols = self._SYMBOLS[:n]
        def __len__(self):
            return self._n
        def pad(self):
            return self._pad
        def index(self, sym):
            return self.symbols.index(sym)

    encoder = HydraAttRNAEncoder(args, _DictStub(vocab_size, padding_idx), adaln=adaln, cond_dim=cond_dim)

    if weight_path is not None:
        # weights_only=True so a downloaded checkpoint cannot execute code on
        # load. The upstream file is a fairseq checkpoint whose cfg holds an
        # argparse.Namespace, which the safe unpickler rejects by default;
        # Namespace only sets attributes, so allowlisting it is still safe.
        # Only ckpt["model"] is read below.
        torch.serialization.add_safe_globals([Namespace])
        ckpt = torch.load(weight_path, map_location="cpu", weights_only=True)
        state = ckpt.get("model", ckpt)
        # Strip "encoder." prefix that the fairseq wrapper adds
        enc_state = {}
        for k, v in state.items():
            if k.startswith("encoder."):
                enc_state[k[len("encoder."):]] = v
        if not enc_state:
            enc_state = state
        else:
            # Keys that are NOT the encoder's belong to the wrapper (HydraDenoiser's
            # time_mlp/cond_mlp). Dropping them silently leaves those modules at
            # their zero init -- a time-agnostic denoiser that still runs. Callers
            # loading a full training checkpoint must follow up with
            # denoiser.load_state_dict(...); say so loudly if that applies.
            dropped = [k for k in state if not k.startswith("encoder.")]
            if dropped:
                print(f"[build_hydraRNA] NOTE {len(dropped)} non-encoder keys in the "
                      f"checkpoint are NOT loaded here: {dropped[:4]}"
                      f"{' ...' if len(dropped) > 4 else ''}")
                print("[build_hydraRNA]      load them with denoiser.load_state_dict(ckpt['model']) "
                      "or the denoiser stays time-agnostic.")

        # Auto-map: pretrained (non-adaln) keys → adaln keys
        # Only remap the per-layer norm, NOT mixer-internal norms.
        # e.g. backbone.layers.0.norm.weight → backbone.layers.0.norm.norm.weight
        import re
        if adaln and not any("adaLN_modulation" in k for k in enc_state):
            _layer_norm_re = re.compile(r"^(backbone\.layers\.\d+)\.norm\.(.+)$")
            mapped = {}
            for k, v in enc_state.items():
                m = _layer_norm_re.match(k)
                if m:
                    mapped[f"{m.group(1)}.norm.norm.{m.group(2)}"] = v
                else:
                    mapped[k] = v
            enc_state = mapped

        result = encoder.load_state_dict(enc_state, strict=False)
        # adaLN_modulation keys are expected to be missing when loading pretrained weights
        expected_missing = {k for k in result.missing_keys if "adaLN_modulation" in k}
        real_missing = [k for k in result.missing_keys if k not in expected_missing]
        if expected_missing:
            print(f"[build_hydraRNA] adaLN modulation params zero-initialised ({len(expected_missing)} keys)")
        if real_missing:
            print(f"[build_hydraRNA] WARNING missing keys ({len(real_missing)}):")
            for k in real_missing:
                print(f"  {k}")
        if result.unexpected_keys:
            print(f"[build_hydraRNA] WARNING unexpected keys ({len(result.unexpected_keys)}):")
            for k in result.unexpected_keys:
                print(f"  {k}")

    return encoder
