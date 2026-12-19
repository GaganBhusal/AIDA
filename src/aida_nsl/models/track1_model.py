"""Track 1 Continuous Sign Language Translation: Encoder + Aux CTC + 2-Layer Causal Decoder."""

from __future__ import annotations

import math
from pathlib import Path

import torch
import torch.nn as nn

from aida_nsl.config import ModelConfig
from aida_nsl.models.layers import grad_reverse
from aida_nsl.models.track2_model import build_encoder


class Track1Translator(nn.Module):
    """Unified Squeezeformer Encoder + Auxiliary CTC Head + 2-Layer Causal Transformer Decoder."""

    pos_emb: torch.Tensor

    def __init__(
        self,
        in_dim: int,
        vocab_size: int,
        cfg: ModelConfig,
        pad_id: int = 0,
        num_signers: int = 0,
    ) -> None:
        super().__init__()
        self.d_model = cfg.d_model
        self.vocab_size = vocab_size
        self.pad_id = pad_id

        self.encoder = build_encoder(in_dim, cfg)
        self.mem_norm = nn.LayerNorm(cfg.d_model)
        self.ctc_head = nn.Linear(cfg.d_model, vocab_size)

        self.tok_emb = nn.Embedding(vocab_size, cfg.d_model, padding_idx=pad_id)
        init_pe_len = max(512, cfg.max_decode_len + 64)
        self.register_buffer(
            "pos_emb",
            self._build_sinusoidal_pe(init_pe_len, cfg.d_model),
            persistent=False,
        )
        self.emb_drop = nn.Dropout(0.1)
        self.history_dropout = cfg.decoder_history_dropout

        dec_layer = nn.TransformerDecoderLayer(
            d_model=cfg.d_model,
            nhead=cfg.num_heads,
            dim_feedforward=cfg.d_model * 2,
            dropout=cfg.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.decoder = nn.TransformerDecoder(dec_layer, num_layers=cfg.decoder_layers)
        self.dec_norm = nn.LayerNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, vocab_size, bias=True)

        self.signer_head: nn.Module | None = None
        if num_signers > 1:
            self.signer_head = nn.Sequential(
                nn.Linear(cfg.d_model, 64),
                nn.SiLU(),
                nn.Dropout(0.2),
                nn.Linear(64, num_signers),
            )

    @staticmethod
    def _build_sinusoidal_pe(max_len: int, d_model: int, device: torch.device | None = None) -> torch.Tensor:
        pe = torch.zeros(max_len, d_model, device=device)
        pos = torch.arange(0, max_len, dtype=torch.float32, device=device).unsqueeze(1)
        div = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32, device=device) * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        return pe.unsqueeze(0)

    def _get_pos_emb(self, length: int, device: torch.device) -> torch.Tensor:
        if length > self.pos_emb.shape[1] or self.pos_emb.device != device:
            new_len = max(length + 32, self.pos_emb.shape[1])
            self.pos_emb = self._build_sinusoidal_pe(new_len, self.d_model, device=device)
        return self.pos_emb[:, :length, :]

    def load_pretrained_encoder(self, ckpt_path: str | Path, strict: bool = False) -> None:
        state = torch.load(ckpt_path, map_location="cpu")
        sd = state.get("model_state_dict", state)
        enc_sd = {k.replace("encoder.", "", 1): v for k, v in sd.items() if k.startswith("encoder.")}
        if enc_sd:
            self.encoder.load_state_dict(enc_sd, strict=strict)

    def encode(
        self, x: torch.Tensor, mask: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
        raw_mem, mem_mask = self.encoder(x, mask)
        # Normalize encoder states and inject temporal positional encoding so cross-attention is order-aware!
        mem = self.mem_norm(raw_mem) + self._get_pos_emb(raw_mem.shape[1], raw_mem.device).to(raw_mem.dtype)
        if mem_mask is not None:
            mem = mem * mem_mask.unsqueeze(-1).to(mem.dtype)
            enc_lengths = mem_mask.sum(dim=1).clamp(min=1)
        else:
            enc_lengths = torch.full((x.shape[0],), mem.shape[1], dtype=torch.long, device=x.device)
        ctc_logits = self.ctc_head(mem)
        return mem, mem_mask, ctc_logits

    def decode_step(
        self,
        tgt_in: torch.Tensor,
        mem: torch.Tensor,
        mem_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        L = tgt_in.shape[1]
        pe = self._get_pos_emb(L, tgt_in.device).to(mem.dtype)
        tokens = self.tok_emb(tgt_in)
        if self.training and self.history_dropout > 0:
            # Hide whole previous tokens while retaining BOS and positional information.
            hide = torch.rand_like(tgt_in, dtype=torch.float32) < self.history_dropout
            hide[:, 0] = False
            tokens = tokens.masked_fill(hide.unsqueeze(-1), 0)
        tgt_emb = self.emb_drop(tokens * math.sqrt(self.d_model) + pe)
        causal_mask = nn.Transformer.generate_square_subsequent_mask(L, device=tgt_in.device, dtype=torch.bool)
        tgt_pad_mask = tgt_in == self.pad_id
        mem_pad_mask = (~mem_mask) if mem_mask is not None else None
        dec_out = self.decoder(
            tgt=tgt_emb,
            memory=mem,
            tgt_mask=causal_mask,
            tgt_key_padding_mask=tgt_pad_mask,
            memory_key_padding_mask=mem_pad_mask,
        )
        return self.lm_head(self.dec_norm(dec_out))

    @staticmethod
    def pool_memory(mem: torch.Tensor, mem_mask: torch.Tensor | None) -> torch.Tensor:
        if mem_mask is None:
            return mem.mean(dim=1)
        w = mem_mask.unsqueeze(-1).to(mem.dtype)
        return (mem * w).sum(dim=1) / w.sum(dim=1).clamp(min=1.0)

    def embed(self, x: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
        mem, mem_mask, _ = self.encode(x, mask)
        return self.pool_memory(mem, mem_mask)

    def forward_ext(
        self,
        x: torch.Tensor,
        enc_mask: torch.Tensor | None,
        tgt_in: torch.Tensor,
        grl_lambda: float = 1.0,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
        mem, mem_mask, ctc_logits = self.encode(x, enc_mask)
        dec_logits = self.decode_step(tgt_in, mem, mem_mask)
        enc_lengths = (
            mem_mask.sum(dim=1).clamp(min=1)
            if mem_mask is not None
            else torch.full((x.shape[0],), mem.shape[1], dtype=torch.long, device=x.device)
        )
        pooled = self.pool_memory(mem, mem_mask)
        signer_logits = (
            self.signer_head(grad_reverse(pooled, grl_lambda)) if self.signer_head is not None else None
        )
        return dec_logits, ctc_logits, enc_lengths, pooled, signer_logits

    def forward(
        self,
        x: torch.Tensor,
        enc_mask: torch.Tensor | None,
        tgt_in: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mem, mem_mask, ctc_logits = self.encode(x, enc_mask)
        dec_logits = self.decode_step(tgt_in, mem, mem_mask)
        enc_lengths = (
            mem_mask.sum(dim=1).clamp(min=1)
            if mem_mask is not None
            else torch.full((x.shape[0],), mem.shape[1], dtype=torch.long, device=x.device)
        )
        return dec_logits, ctc_logits, enc_lengths

    @staticmethod
    def _suppress_stutter_1d(
        logits_1d: torch.Tensor,
        seq: list[int],
        special_ids: set[int],
    ) -> None:
        """Prevent consecutive degenerate stuttering without penalizing valid Nepali vowel matras."""
        if not seq:
            return
        # 1. Block immediate identical token stutter (a -> a)
        last = seq[-1]
        if last not in special_ids:
            logits_1d[last] = -1e4
        # 2. Block immediate 2-token oscillation stutter (a b a -> b)
        if len(seq) >= 3 and seq[-1] == seq[-3]:
            cand = seq[-2]
            if cand not in special_ids:
                logits_1d[cand] = -1e4
        # 3. Block immediate 3-token loop stutter (a b c a b -> c)
        if len(seq) >= 5 and seq[-1] == seq[-4] and seq[-2] == seq[-5]:
            cand = seq[-3]
            if cand not in special_ids:
                logits_1d[cand] = -1e4

    @torch.no_grad()
    def greedy_decode(
        self,
        x: torch.Tensor,
        enc_mask: torch.Tensor | None,
        bos_id: int = 1,
        eos_id: int = 2,
        max_len: int = 48,
    ) -> list[list[int]]:
        self.eval()
        mem, mem_mask, _ = self.encode(x, enc_mask)
        B = x.shape[0]
        ys = torch.full((B, 1), bos_id, dtype=torch.long, device=x.device)
        finished = torch.zeros(B, dtype=torch.bool, device=x.device)
        special = {bos_id, eos_id, self.pad_id}

        for step in range(max_len - 1):
            logits = self.decode_step(ys, mem, mem_mask)[:, -1, :].clone()
            if step == 0:
                logits[:, eos_id] = -1e4  # never emit empty sentence on step 0
            for b in range(B):
                if not finished[b]:
                    self._suppress_stutter_1d(logits[b], ys[b].tolist(), special)
            next_tok = logits.argmax(dim=-1)
            next_tok = torch.where(finished, torch.full_like(next_tok, self.pad_id), next_tok)
            ys = torch.cat([ys, next_tok.unsqueeze(1)], dim=1)
            finished = finished | (next_tok == eos_id)
            if finished.all():
                break
        return ys.cpu().tolist()

    @torch.no_grad()
    def beam_search_decode(
        self,
        x: torch.Tensor,
        enc_mask: torch.Tensor | None,
        bos_id: int = 1,
        eos_id: int = 2,
        max_len: int = 48,
        beam_size: int = 3,
        length_penalty: float = 0.2,
    ) -> list[list[int]]:
        self.eval()
        mem, mem_mask, _ = self.encode(x, enc_mask)
        special = {bos_id, eos_id, self.pad_id}
        results: list[list[int]] = []
        for b in range(x.shape[0]):
            m_b = mem[b : b + 1]
            mm_b = mem_mask[b : b + 1] if mem_mask is not None else None
            beams: list[tuple[float, list[int], bool]] = [(0.0, [bos_id], False)]
            for step in range(max_len - 1):
                candidates: list[tuple[float, list[int], bool]] = []
                for score, seq, done in beams:
                    if done:
                        candidates.append((score, seq, True))
                        continue
                    ys = torch.tensor([seq], dtype=torch.long, device=x.device)
                    step_logits = self.decode_step(ys, m_b, mm_b)[0, -1, :].clone()
                    if step == 0:
                        step_logits[eos_id] = -1e4
                    self._suppress_stutter_1d(step_logits, seq, special)
                    log_probs = torch.log_softmax(step_logits, dim=-1)
                    topk_vals, topk_ids = torch.topk(log_probs, k=min(beam_size * 2, log_probs.numel()))
                    for val, tid in zip(topk_vals.tolist(), topk_ids.tolist()):
                        candidates.append((score + val, seq + [tid], tid == eos_id))
                candidates.sort(key=lambda item: item[0] / max(1.0, (len(item[1]) - 1) ** length_penalty), reverse=True)
                beams = candidates[:beam_size]
                if all(item[2] for item in beams):
                    break
            results.append(beams[0][1])
        return results

    @staticmethod
    @torch.no_grad()
    def joint_ensemble_decode(
        models: list["Track1Translator"],
        x: torch.Tensor,
        enc_mask: torch.Tensor | None,
        bos_id: int = 1,
        eos_id: int = 2,
        max_len: int = 48,
    ) -> list[list[int]]:
        """Step-by-step greedy ensemble decoding averaging log-probabilities across shared-vocab models."""
        assert len(models) >= 1, "Provide at least one Track1Translator model"
        encoded = []
        for m in models:
            m.eval()
            mem, mem_mask, _ = m.encode(x, enc_mask)
            encoded.append((m, mem, mem_mask))

        B = x.shape[0]
        pad_id = models[0].pad_id
        ys = torch.full((B, 1), bos_id, dtype=torch.long, device=x.device)
        finished = torch.zeros(B, dtype=torch.bool, device=x.device)
        special = {bos_id, eos_id, pad_id}

        for step in range(max_len - 1):
            avg_lp: torch.Tensor | None = None
            for m, mem, mem_mask in encoded:
                step_logits = m.decode_step(ys, mem, mem_mask)[:, -1, :]
                lp = torch.log_softmax(step_logits.float(), dim=-1)
                avg_lp = lp if avg_lp is None else (avg_lp + lp)
            assert avg_lp is not None
            avg_lp = avg_lp / float(len(encoded))
            if step == 0:
                avg_lp[:, eos_id] = -1e4
            for b in range(B):
                if not finished[b]:
                    Track1Translator._suppress_stutter_1d(avg_lp[b], ys[b].tolist(), special)
            next_tok = avg_lp.argmax(dim=-1)
            next_tok = torch.where(finished, torch.full_like(next_tok, pad_id), next_tok)
            ys = torch.cat([ys, next_tok.unsqueeze(1)], dim=1)
            finished = finished | (next_tok == eos_id)
            if finished.all():
                break
        return ys.cpu().tolist()
