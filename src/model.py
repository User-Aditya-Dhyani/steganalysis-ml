# model.py

import torch
import torch.nn as nn


class TENetV13(nn.Module):
    """
    TENet (V13) from:
      "TENet: leveraging transformer encoders for steganalysis of QIM steganography
       in VoIP speech streams" (Multimedia Tools and Applications, 2024).

    Input shape: (batch, T, 15)   # T frames of G.729 codewords per sample
      Codeword order per frame must be:
        [L0, L1, L2, L3, P1, P0, C1, S1, GA1, GB1, P2, C2, S2, GA2, GB2]
    Output: logits of shape (batch,) – use with BCEWithLogitsLoss.
    """

    def __init__(self,
                 embed_dim: int = 5,
                 n_heads: int = 5,
                 ff_dim: int = 2048):
        super().__init__()

        self.embed_dim = embed_dim

        # Embedding sizes from G.729 bit-widths (Table 1 in paper)
        # bits: [1, 7, 5, 5, 8, 1, 13, 4, 3, 3, 5, 13, 4, 4, 4]
        # size = 2^bits
        sizes = [2, 128, 32, 32, 256, 2, 8192, 16, 8, 8, 32, 8192, 16, 16, 16]

        # 15 independent codeword embedding tables (codeword-specific)
        self.code_embeddings = nn.ModuleList(
            nn.Embedding(num_embeddings=s, embedding_dim=embed_dim)
            for s in sizes
        )

        # Absolute position embeddings over 15 codeword positions per frame
        # (same dim as codeword embeddings, as in Section 3.1)
        self.pos_embedding = nn.Embedding(15, embed_dim)
        # Fixed codeword position indices [0..14], registered as buffer so it moves with the model
        self.register_buffer("code_positions",
                             torch.arange(15, dtype=torch.long),
                             persistent=False)

        # Group indices (usage-based, Hypothesis 3, Table 4)
        # LICs: LSP index codewords
        self.lic_indices = [0, 1, 2, 3]          # L0, L1, L2, L3
        # PDCs: pitch delay codewords
        self.pdc_indices = [4, 5, 10]           # P1, P0, P2
        # CICs: code index codewords
        self.cic_indices = [6, 7, 11, 12]       # C1, S1, C2, S2
        # GCs: gain codewords
        self.gc_indices = [8, 9, 13, 14]        # GA1, GB1, GA2, GB2

        # Per-branch feature dimensions
        pd_dim = len(self.pdc_indices) * embed_dim   # 3 * 5 = 15
        ci_dim = len(self.cic_indices) * embed_dim   # 4 * 5 = 20
        gc_dim = len(self.gc_indices) * embed_dim    # 4 * 5 = 20
        li_dim = len(self.lic_indices) * embed_dim   # 4 * 5 = 20

        # Codeword-usage-specific transformer encoders (PDCTE, CICTE, GCTE, LICTE)
        self.pdte = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                d_model=pd_dim,
                nhead=n_heads,
                dim_feedforward=ff_dim,
                batch_first=True,
            ),
            num_layers=1,
        )
        self.cicte = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                d_model=ci_dim,
                nhead=n_heads,
                dim_feedforward=ff_dim,
                batch_first=True,
            ),
            num_layers=1,
        )
        self.gcte = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                d_model=gc_dim,
                nhead=n_heads,
                dim_feedforward=ff_dim,
                batch_first=True,
            ),
            num_layers=1,
        )
        self.licte = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                d_model=li_dim,
                nhead=n_heads,
                dim_feedforward=ff_dim,
                batch_first=True,
            ),
            num_layers=1,
        )

        # Feature Fusion Transformer Encoder (FFTE) – d_model = 15+20+20+20 = 75
        fusion_dim = pd_dim + ci_dim + gc_dim + li_dim  # 75
        self.ffte = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                d_model=fusion_dim,
                nhead=n_heads,
                dim_feedforward=ff_dim,
                batch_first=True,
            ),
            num_layers=1,
        )

        # Classification head (Fig. 8)
        self.fc1 = nn.Linear(fusion_dim, 64)
        self.bn1 = nn.BatchNorm1d(64)
        self.fc2 = nn.Linear(64, 1)

    def _build_embeddings(self, x: torch.Tensor):
        """
        x: (B, T, 15) integer codewords.
        Returns: list[15] of tensors each (B, T, embed_dim),
        with codeword + position embedding already summed.
        """
        B, T, C = x.shape
        assert C == 15, f"Expected 15 codewords per frame, got {C}"

        if x.dtype != torch.long:
            x = x.long()

        # code_positions: (15,), pos_embedding -> (15, embed_dim)
        pos_vecs = self.pos_embedding(self.code_positions)  # (15, D)

        embeds = []
        for idx in range(15):
            # (B, T, D)
            ce = self.code_embeddings[idx](x[:, :, idx])
            # (D,) -> broadcast to (B, T, D)
            pe = pos_vecs[idx]
            embeds.append(ce + pe)

        return embeds  # list of 15 tensors (B, T, D)

    def _select_group(self, embeds, indices):
        """
        embeds: list[15] of (B, T, D)
        indices: list[int]
        returns: (B, T, len(indices) * D)
        """
        group = [embeds[i] for i in indices]
        return torch.cat(group, dim=-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (batch, T, 15) integer codewords.
        Returns logits: (batch,)
        """
        # 1) Codeword + position embeddings
        embeds = self._build_embeddings(x)

        # 2) Usage-based groups (PDC, CIC, GC, LIC) – each still (B, T, *)
        pdc = self._select_group(embeds, self.pdc_indices)  # (B, T, 15)
        cic = self._select_group(embeds, self.cic_indices)  # (B, T, 20)
        gc  = self._select_group(embeds, self.gc_indices)   # (B, T, 20)
        lic = self._select_group(embeds, self.lic_indices)  # (B, T, 20)

        # 3) Codeword-usage-specific transformer encoders
        pdc_out = self.pdte(pdc)  # (B, T, 15)
        cic_out = self.cicte(cic) # (B, T, 20)
        gc_out  = self.gcte(gc)   # (B, T, 20)
        lic_out = self.licte(lic) # (B, T, 20)

        # 4) Concatenate along feature dim -> (B, T, 75)
        fused_seq = torch.cat([pdc_out, cic_out, gc_out, lic_out], dim=-1)

        # 5) Feature Fusion Transformer Encoder (FFTE)
        fused_out = self.ffte(fused_seq)  # (B, T, 75)

        # 6) Global average pooling over frames -> (B, 75)
        fused_vec = fused_out.mean(dim=1)

        # 7) Classification head
        h = self.fc1(fused_vec)      # (B, 64)
        h = self.bn1(h)
        h = torch.relu(h)
        logit = self.fc2(h).squeeze(-1)  # (B,)

        # NOTE: return logits; use BCEWithLogitsLoss during training.
        return logit
