import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.utils.rnn as rnn_utils

from evo2 import Evo2


class LocalPatchEncoder(nn.Module):
    """
    patch embedding sequence -> CNN -> BiLSTM -> attention pooling

    input:
        patch_x: [patch_len, d_model]

    output:
        rep: [d_model]
    """

    def __init__(self, d_model=256, dropout=0.1):
        super().__init__()

        self.conv = nn.Conv1d(
            in_channels=d_model,
            out_channels=d_model,
            kernel_size=3,
            padding=1
        )

        self.norm = nn.LayerNorm(d_model)

        self.bilstm = nn.LSTM(
            input_size=d_model,
            hidden_size=d_model // 2,
            num_layers=1,
            batch_first=True,
            bidirectional=True
        )

        self.attn = nn.Linear(d_model, 1)
        self.dropout = nn.Dropout(dropout)

    def forward(self, patch_x):
        """
        patch_x: [patch_len, d_model]
        """

        # Single-token patch: return the original representation
        if patch_x.size(0) == 1:
            return patch_x.squeeze(0)

        # [patch_len, d_model] -> [1, patch_len, d_model]
        x = patch_x.unsqueeze(0)

        # CNN: [1, patch_len, d_model] -> [1, d_model, patch_len]
        x = x.transpose(1, 2)
        x = F.gelu(self.conv(x))

        # [1, d_model, patch_len] -> [1, patch_len, d_model]
        x = x.transpose(1, 2)
        x = self.norm(x)

        # BiLSTM
        x, _ = self.bilstm(x)  # [1, patch_len, d_model]
        x = self.dropout(x)

        # Attention pooling
        attn_score = self.attn(x).squeeze(-1)  # [1, patch_len]
        attn_weight = torch.softmax(attn_score, dim=-1)

        rep = torch.sum(attn_weight.unsqueeze(-1) * x, dim=1)  # [1, d_model]

        return rep.squeeze(0)  # [d_model]


class EvoEntropyPatchModel(nn.Module):
    """
    Evo2 + dynamic entropy-based patch splitting + two-level encoder

        sequence
        -> Evo2 tokenizer
        -> Evo2 logits + hidden embeddings
        -> next-token entropy
        -> dynamic entropy-based patch splitting
        -> local patch encoder
        -> patch-level Transformer
        -> classification
    """

    def __init__(
        self,
        model_name="evo2_7b",
        device="cuda",
        layer_name="blocks.28.mlp.l3",

        d_model=256,
        n_global_layers=4,
        n_heads=8,
        ff_dim=512,
        dropout=0.1,

        max_length=201,
        max_patches=128,
        freeze_evo2=True,

        # entropy mode
        entropy_mode="full_vocab",     # "full_vocab" or "acgt_only"

        # boundary mode
        boundary_mode="hybrid",        # "global", "diff", or "hybrid"

        # Fixed threshold
        global_threshold=0.7,
        delta_threshold=0.1,

        # Dynamic segmentation parameters
        dynamic_threshold=True,
        dynamic_method="mean_std",     # "mean_std" or "quantile"

        # Mean–standard deviation coefficients
        global_alpha=0.5,
        delta_alpha=1.0,

        # Quantile levels
        global_quantile=0.75,
        delta_quantile=0.75,

        # patch size constraints
        min_patch_size=2,
        max_patch_size=12
    ):
        super().__init__()

        self.device = device
        self.layer_name = layer_name
        self.max_length = max_length
        self.freeze_evo2 = freeze_evo2

        self.entropy_mode = entropy_mode
        self.boundary_mode = boundary_mode

        self.global_threshold = global_threshold
        self.delta_threshold = delta_threshold

        self.dynamic_threshold = dynamic_threshold
        self.dynamic_method = dynamic_method

        self.global_alpha = global_alpha
        self.delta_alpha = delta_alpha

        self.global_quantile = global_quantile
        self.delta_quantile = delta_quantile

        self.min_patch_size = min_patch_size
        self.max_patch_size = max_patch_size
        self.max_patches = max_patches

        # ==============================
        # Evo2 backbone
        # ==============================
        self.evo2 = Evo2(model_name)
        self.tokenizer = self.evo2.tokenizer

        # Map Evo2 hidden representations to d_model
        self.proj = nn.LazyLinear(d_model)

        # ==============================
        # Local patch encoder
        # ==============================
        self.local_encoder = LocalPatchEncoder(
            d_model=d_model,
            dropout=dropout
        )

        # ==============================
        # Global patch-level Transformer
        # ==============================
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=ff_dim,
            dropout=dropout,
            batch_first=True,
            norm_first=True
        )

        self.global_encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=n_global_layers
        )

        # Learnable CLS token
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
        nn.init.trunc_normal_(self.cls_token, std=0.02)

        # Patch-level position embedding
        self.pos_embed = nn.Embedding(max_patches + 1, d_model)

        # ==============================
        # Classification head
        # ==============================
        self.classifier = nn.Sequential(
            nn.Linear(d_model, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(dropout),

            nn.Linear(128, 32),
            nn.LayerNorm(32),
            nn.GELU(),
            nn.Dropout(dropout),

            nn.Linear(32, 1),
            nn.Sigmoid()
        )

    # ==========================================================
    # 1. Batch tokenization
    # ==========================================================
    def _batch_tokenize(self, sequences, max_length=None):
        """
        # Tokenize batch sequences and pad to a uniform length

        return:
            input_ids: [B, L]
            valid_lengths: [B]
        """

        if max_length is None:
            max_length = self.max_length

        token_tensors = []
        valid_lengths = []

        for seq in sequences:
            seq = seq[:max_length]

            token_ids = self.tokenizer.tokenize(seq)
            token_tensor = torch.tensor(token_ids, dtype=torch.long)

            token_tensors.append(token_tensor)
            valid_lengths.append(len(token_ids))

        input_ids = rnn_utils.pad_sequence(
            token_tensors,
            batch_first=True,
            padding_value=0
        ).to(self.device)

        valid_lengths = torch.tensor(
            valid_lengths,
            dtype=torch.long,
            device=self.device
        )

        return input_ids, valid_lengths

    # ==========================================================
    # 2. Extract logits from Evo2 outputs
    # ==========================================================
    def _extract_logits(self, outputs):
        """
        Handle different output formats returned by Evo2.

        Goal:
            Extract next-token logits with shape [B, L, V].
        """

        if isinstance(outputs, torch.Tensor):
            return outputs

        if isinstance(outputs, (tuple, list)):
            for x in outputs:
                if isinstance(x, torch.Tensor) and x.ndim == 3:
                    return x

        if isinstance(outputs, dict):
            for key in ["logits", "lm_logits", "output", "outputs"]:
                if key in outputs and isinstance(outputs[key], torch.Tensor):
                    return outputs[key]

        raise ValueError(
            "Failed to extract logits from Evo2 output. "
            "Please inspect the type and structure of outputs and update _extract_logits()."
        )

    def _run_evo2(self, input_ids):
        """
        Run Evo2 to obtain:
            logits: [B, L, V]
            hidden: [B, L, d_model]
        """

        if self.freeze_evo2:
            with torch.no_grad():
                outputs, embeddings = self.evo2(
                    input_ids,
                    return_embeddings=True,
                    layer_names=[self.layer_name]
                )
        else:
            outputs, embeddings = self.evo2(
                input_ids,
                return_embeddings=True,
                layer_names=[self.layer_name]
            )

        logits = self._extract_logits(outputs)  # [B, L, V]

        hidden = embeddings[self.layer_name].to(torch.float32)  # [B, L, H]
        hidden = self.proj(hidden)  # [B, L, d_model]

        return logits, hidden

    # ==========================================================
    # 3. Entropy computation
    # ==========================================================
    def _safe_entropy(self, probs, dim=-1, eps=1e-12):
        """
        Calculate entropy:
            H(p) = -sum p log(p)
        """

        return -(probs * torch.log(probs + eps)).sum(dim=dim)

    def _get_acgt_token_ids(self):
        """
        Return token IDs corresponding to single-character A/C/G/T tokens
        if supported by the tokenizer.

        Returns None when single-character encoding is unavailable.
        """

        bases = ["A", "C", "G", "T"]
        ids = []

        for b in bases:
            t = self.tokenizer.tokenize(b)

            if not isinstance(t, (list, tuple)) or len(t) != 1:
                return None

            ids.append(int(t[0]))

        return ids

    def _compute_next_token_entropy(self, logits, valid_lengths):
        """
        Compute next-token entropy from Evo2 logits.

        Args:
            logits: Tensor of shape [B, L, V].
            valid_lengths: Tensor of shape [B].

        Returns:
            Entropy tensor of shape [B, L].

        Notes:
            For a causal LM, logits[:, t, :] are typically used to predict
            x[t+1]. Thus, entropy[t] approximates the model uncertainty of
            predicting the next token after position t.
        """

        B, L, V = logits.shape

        probs = torch.softmax(logits, dim=-1)  # [B, L, V]

        if self.entropy_mode == "acgt_only":
            acgt_ids = self._get_acgt_token_ids()

            if acgt_ids is not None:
                idx = torch.tensor(
                    acgt_ids,
                    device=logits.device,
                    dtype=torch.long
                )

                probs = probs.index_select(dim=-1, index=idx)
                probs = probs / (probs.sum(dim=-1, keepdim=True) + 1e-12)

        entropy = self._safe_entropy(probs, dim=-1)  # [B, L]

        # mask padding
        pos = torch.arange(L, device=logits.device).unsqueeze(0)  # [1, L]
        valid_mask = pos < valid_lengths.unsqueeze(1)  # [B, L]

        entropy = entropy * valid_mask.float()

        return entropy

    # ==========================================================
    # 4. Dynamic entropy-based patch splitting
    # ==========================================================
    def _compute_dynamic_thresholds(self, ent):
        """
        Compute dynamic thresholds from the entropy distribution of the input sequence.

        Args:
            ent: Entropy values of shape [L].

        Returns:
            global_thr: Dynamic threshold for identifying high-entropy regions.
            delta_thr: Dynamic threshold for detecting entropy changes.
        """

        ent = ent.detach()

        if ent.numel() <= 1:
            return self.global_threshold, self.delta_threshold

        # ------------------------------
        # 1. dynamic global entropy threshold
        # ------------------------------
        if self.dynamic_method == "quantile":
            global_thr = torch.quantile(ent, self.global_quantile)
        elif self.dynamic_method == "mean_std":
            ent_mean = ent.mean()
            ent_std = ent.std(unbiased=False)
            global_thr = ent_mean + self.global_alpha * ent_std
        else:
            raise ValueError(
                f"Unsupported dynamic_method: {self.dynamic_method}. "
                "Please use 'mean_std' or 'quantile'."
            )

        # ------------------------------
        # 2. dynamic entropy difference threshold
        # ------------------------------
        diff = ent[1:] - ent[:-1]
        pos_diff = diff[diff > 0]

        if pos_diff.numel() == 0:
            delta_thr = torch.tensor(
                float("inf"),
                device=ent.device,
                dtype=ent.dtype
            )
        else:
            if self.dynamic_method == "quantile":
                delta_thr = torch.quantile(pos_diff, self.delta_quantile)
            else:
                diff_mean = pos_diff.mean()
                diff_std = pos_diff.std(unbiased=False)
                delta_thr = diff_mean + self.delta_alpha * diff_std

        return float(global_thr.item()), float(delta_thr.item())

    def _filter_close_boundaries(self, boundary_scores, L):
        """
        Remove redundant nearby boundaries to prevent excessive patch fragmentation.

        Args:
            boundary_scores: Dictionary mapping boundary positions to their scores.
            L: Length of the current sequence.
        """

        if len(boundary_scores) == 0:
            return []

        # Sort boundaries by score (high to low)
        sorted_items = sorted(
            boundary_scores.items(),
            key=lambda x: x[1],
            reverse=True
        )

        selected = []

        for b, score in sorted_items:
            if b <= 0 or b >= L:
                continue

            too_close = False

            for exist_b in selected:
                if abs(b - exist_b) < self.min_patch_size:
                    too_close = True
                    break

            if not too_close:
                selected.append(b)

        return sorted(selected)

    def _merge_small_patches(self, spans):
        """
        Merge patches that are shorter than the minimum allowed size.

        Args:
            spans: List of patch spans represented as [(s, e), ...].

        Notes:
            Patches shorter than min_patch_size are merged into the previous
            patch whenever possible.
        """

        if len(spans) <= 1:
            return spans

        merged = []

        for s, e in spans:
            cur_len = e - s

            if cur_len < self.min_patch_size and len(merged) > 0:
                prev_s, prev_e = merged[-1]
                merged[-1] = (prev_s, e)
            else:
                merged.append((s, e))

        # Merge the first patch with the second if it remains too short
        if len(merged) > 1:
            first_s, first_e = merged[0]
            if first_e - first_s < self.min_patch_size:
                second_s, second_e = merged[1]
                merged = [(first_s, second_e)] + merged[2:]

        return merged

    def _split_large_patches(self, spans):
        """
        Evenly split patches that exceed the maximum length to prevent
        the generation of very short trailing patches.
        """

        import math

        new_spans = []

        for s, e in spans:
            length = e - s

            if length <= self.max_patch_size:
                new_spans.append((s, e))
                continue

            num_chunks = math.ceil(length / self.max_patch_size)
            base_size = length // num_chunks
            extra = length % num_chunks

            cur = s
            for i in range(num_chunks):
                cur_size = base_size + (1 if i < extra else 0)
                nxt = cur + cur_size
                new_spans.append((cur, nxt))
                cur = nxt

        return new_spans

    def _entropy_to_patch_spans(self, entropy_1d, valid_len):
        """
        Convert the entropy map of a single sequence into patch spans.

        Args:
            entropy_1d: Entropy values of shape [L].
            valid_len: Valid sequence length.

        Returns:
            spans: List of (start, end) intervals using left-closed,
            right-open indexing.
        """

        L = int(valid_len)

        if L <= 1:
            return [(0, L)]

        ent = entropy_1d[:L].detach()

        # ------------------------------
        # 1. Compute sequence-specific dynamic thresholds.
        # ------------------------------
        if self.dynamic_threshold:
            cur_global_threshold, cur_delta_threshold = self._compute_dynamic_thresholds(ent)
        else:
            cur_global_threshold = self.global_threshold
            cur_delta_threshold = self.delta_threshold

        boundary_scores = {}

        # ------------------------------
        # 2. global entropy boundary
        # ------------------------------
        if self.boundary_mode in ["global", "hybrid"]:
            idx = torch.where(ent > cur_global_threshold)[0].tolist()

            for i in idx:

                b = i + 1

                if 0 < b < L:
                    score = float(ent[i].item() - cur_global_threshold)
                    boundary_scores[b] = max(
                        boundary_scores.get(b, 0.0),
                        score
                    )

        # ------------------------------
        # 3. entropy difference boundary
        # ------------------------------
        if self.boundary_mode in ["diff", "hybrid"]:
            diff = ent[1:] - ent[:-1]
            idx = torch.where(diff > cur_delta_threshold)[0].tolist()

            for i in idx:
                # diff[i] = ent[i+1] - ent[i]

                b = i + 1

                if 0 < b < L:
                    score = float(diff[i].item() - cur_delta_threshold)
                    boundary_scores[b] = max(
                        boundary_scores.get(b, 0.0),
                        score
                    )

        # ------------------------------
        # 4. Remove redundant nearby boundaries.
        # ------------------------------
        boundaries = self._filter_close_boundaries(boundary_scores, L)

        # ------------------------------
        # 5.  Generate patch spans
        # ------------------------------
        cut_points = [0] + boundaries + [L]

        spans = []

        for i in range(len(cut_points) - 1):
            s, e = cut_points[i], cut_points[i + 1]

            if e > s:
                spans.append((s, e))

        if len(spans) == 0:
            spans = [(0, L)]

        # ------------------------------
        # 6. Merge short patches and split long patches.
        # ------------------------------
        spans = self._merge_small_patches(spans)
        spans = self._split_large_patches(spans)

        if len(spans) == 0:
            spans = [(0, L)]

        return spans

    def _build_patch_list(self, entropy_map, valid_lengths):
        """
        Apply dynamic entropy-based segmentation independently to each sequence
        within the batch.

        Inputs:
            entropy_map: [B, L]
            valid_lengths: [B]

        Outputs:
            all_spans:
                List[List[(s, e)]]
"""

        all_spans = []

        B = entropy_map.size(0)

        for b in range(B):
            spans = self._entropy_to_patch_spans(
                entropy_map[b],
                int(valid_lengths[b].item())
            )

            all_spans.append(spans)

        return all_spans

    # ==========================================================
    # 5. Encode patches
    # ==========================================================
    def _encode_patches(self, hidden, patch_spans_batch):
        """
        Encode token-level hidden embeddings into patch-level embeddings.

        Inputs:
            hidden: [B, L, d_model]
            patch_spans_batch: List[List[(s, e)]]

        Outputs:
            patch_tensor: [B, P, d_model]
            patch_mask: [B, P]
                True indicates a valid patch.
                False indicates a padding patch.
        """

        B, L, D = hidden.shape

        batch_patch_reps = []
        max_patch_num = 0

        for b in range(B):
            spans = patch_spans_batch[b]
            patch_reps = []

            for s, e in spans:
                patch_x = hidden[b, s:e, :]  # [patch_len, d_model]
                rep = self.local_encoder(patch_x)  # [d_model]
                patch_reps.append(rep)

            if len(patch_reps) == 0:
                patch_reps = [hidden[b, 0, :]]

            patch_reps = torch.stack(patch_reps, dim=0)  # [num_patch, d_model]

            batch_patch_reps.append(patch_reps)
            max_patch_num = max(max_patch_num, patch_reps.size(0))

        # Limit the maximum number of patches per batch
        max_patch_num = min(max_patch_num, self.max_patches)

        padded_patches = []
        patch_masks = []

        for reps in batch_patch_reps:
            if reps.size(0) > max_patch_num:
                reps = reps[:max_patch_num]

            n = reps.size(0)
            pad_n = max_patch_num - n

            if pad_n > 0:
                pad = torch.zeros(
                    pad_n,
                    D,
                    device=reps.device,
                    dtype=reps.dtype
                )

                reps = torch.cat([reps, pad], dim=0)

            mask = torch.zeros(
                max_patch_num,
                device=reps.device,
                dtype=torch.bool
            )

            mask[:n] = True

            padded_patches.append(reps)
            patch_masks.append(mask)

        patch_tensor = torch.stack(padded_patches, dim=0)  # [B, P, D]
        patch_mask = torch.stack(patch_masks, dim=0)  # [B, P]

        return patch_tensor, patch_mask

    # ==========================================================
    # 6. Add CLS and position embedding
    # ==========================================================
    def _add_cls_and_position(self, patch_tensor, patch_mask):
        """
        Add a CLS token and positional embeddings to the patch-level sequence.

        Inputs:
            patch_tensor: [B, P, D]
            patch_mask: [B, P]

        Outputs:
            x: [B, 1 + P, D]
            mask: [B, 1 + P]
        """

        B, P, D = patch_tensor.shape

        cls = self.cls_token.expand(B, 1, D)  # [B, 1, D]

        x = torch.cat([cls, patch_tensor], dim=1)  # [B, 1 + P, D]

        cls_mask = torch.ones(
            B,
            1,
            device=patch_mask.device,
            dtype=torch.bool
        )

        mask = torch.cat([cls_mask, patch_mask], dim=1)  # [B, 1 + P]

        pos_ids = torch.arange(
            P + 1,
            device=x.device
        ).unsqueeze(0).expand(B, P + 1)

        x = x + self.pos_embed(pos_ids)

        return x, mask

    # ==========================================================
    # 7. Forward
    # ==========================================================
    def forward(self, sequences, max_length=None, return_aux=False, record_tokens=False):

        # ------------------------------
        # 1. Unify input formats
        # ------------------------------
        if isinstance(sequences, str):
            sequences = [sequences]
        elif isinstance(sequences, tuple):
            sequences = list(sequences)

        # ------------------------------
        # 2. Tokenization
        # ------------------------------
        input_ids, valid_lengths = self._batch_tokenize(
            sequences,
            max_length=max_length
        )

        # ------------------------------
        # 3. Evo2 feature extraction
        # ------------------------------
        logits, hidden = self._run_evo2(input_ids)

        # ------------------------------
        # 4. Entropy map
        # ------------------------------
        entropy_map = self._compute_next_token_entropy(
            logits,
            valid_lengths
        )  # [B, L]

        # ------------------------------
        # 5. Dynamic entropy-based patch splitting
        # ------------------------------
        patch_spans_batch = self._build_patch_list(
            entropy_map,
            valid_lengths
        )

        # ------------------------------
        # 6. Local patch encoding
        # ------------------------------
        patch_tensor, patch_mask = self._encode_patches(
            hidden,
            patch_spans_batch
        )  # [B, P, D], [B, P]

        # ------------------------------
        # 7. Add CLS and position embedding
        # ------------------------------
        x, mask = self._add_cls_and_position(
            patch_tensor,
            patch_mask
        )

        # ------------------------------
        # 8. Token statistics
        # ------------------------------
        # original_tokens: Actual token count after Evo2 tokenization (excluding padding).
        # patch_tokens: Actual patch count after entropy-based segmentation (excluding padding).
        # global_tokens: Tokens input to the global Transformer, including CLS and patch tokens.
        original_tokens = valid_lengths.float()          # [B]
        patch_tokens = patch_mask.sum(dim=1).float()     # [B]
        global_tokens = mask.sum(dim=1).float()          # [B]

        token_stats = {
            "original_tokens": original_tokens.detach(),
            "patch_tokens": patch_tokens.detach(),
            "global_tokens": global_tokens.detach(),
        }

        # TransformerEncoder padding mask: True positions are ignored (masked)
        key_padding_mask = ~mask  # [B, 1 + P]

        # ------------------------------
        # 9. Global Transformer encoding
        # ------------------------------
        x = self.global_encoder(
            x,
            src_key_padding_mask=key_padding_mask
        )  # [B, 1 + P, D]

        # ------------------------------
        # 10. Classification
        # ------------------------------
        cls_out = x[:, 0, :]  # [B, D]

        pred = self.classifier(cls_out).squeeze(-1)  # [B]

        # When only recording token statistics, return pred and token_stats
        # evaluate() / train() are unaffected by default because record_tokens=False
        if record_tokens and not return_aux:
            return pred, token_stats

        if return_aux:
            return {
                "pred": pred,
                "entropy_map": entropy_map,
                "patch_spans": patch_spans_batch,
                "patch_embeddings": patch_tensor,
                "patch_mask": patch_mask,
                "valid_lengths": valid_lengths,
                "token_stats": token_stats,
            }

        return pred


if __name__ == "__main__":
    os.environ["CUDA_VISIBLE_DEVICES"] = "3"

    device = "cuda" if torch.cuda.is_available() else "cpu"

    print("Using device:", device)

    model = EvoEntropyPatchModel(
        model_name="evo2_7b",
        device=device,
        layer_name="blocks.28.mlp.l3",

        d_model=256,
        n_global_layers=4,
        n_heads=8,
        ff_dim=512,
        dropout=0.1,

        max_length=201,
        max_patches=128,
        freeze_evo2=True,

        # Entropy calculation mode
        entropy_mode="full_vocab",

        # Boundary segmentation mode
        boundary_mode="hybrid",

        # Whether to enable dynamic thresholding
        dynamic_threshold=True,

        # Dynamic threshold calculation method (recommended: mean_std)
        dynamic_method="mean_std",

        # Dynamic threshold control parameters
        global_alpha=0.5,
        delta_alpha=1.0,

        # Fixed thresholds as fallback
        global_threshold=1.5,
        delta_threshold=0.3,

        # Patch length constraints
        min_patch_size=2,
        max_patch_size=12
    ).to(device)

    sequences = [
        "ACGTGCTAGCTAGCTAGCTAGCTAGCTAACGTTAGC",
        "TTTACGCGCGATATATAGCGCGTTATATAGCGCTA",
        "GCGTATATATACCCGGGTTTAACCGGATATATATA"
    ]

    model.eval()

    with torch.no_grad():
        out = model(sequences, return_aux=True)

    print("Prediction:", out["pred"])
    print("Patch spans:", out["patch_spans"])
    print("Entropy shape:", out["entropy_map"].shape)
    print("Patch embeddings shape:", out["patch_embeddings"].shape)
    print("Patch mask shape:", out["patch_mask"].shape)