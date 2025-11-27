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

        # Per-branch feature dimensions    #change embed_dim to embed_dim * 2 if using residual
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

        #Attention Pooling
        self.att_w1 = nn.Linear(fusion_dim, 64)
        self.att_w2 = nn.Linear(64, 1)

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

    def _build_embeddings_with_residuals(self, x: torch.Tensor):
        # base embeddings
        embeds = self._build_embeddings(x)  # list of 15 tensors (B,T,D)
    
        B, T, D = embeds[0].shape
    
        residuals = []
        for e in embeds:
            # e: (B,T,D)
            # residual = e_t - e_(t-1), with zero pad for first frame
            r = e[:, 1:, :] - e[:, :-1, :]
            r = torch.cat([torch.zeros(B, 1, D, device=e.device), r], dim=1)
            residuals.append(r)
    
        # fused embedding = concat(original, residual)
        fused = [torch.cat([e, r], dim=-1) for e, r in zip(embeds, residuals)]
        return fused  # list of 15 tensors (B,T,2D)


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
        fused_vec = self.attention_pool(fused_out)

        # 7) Classification head
        h = self.fc1(fused_vec)      # (B, 64)
        h = self.bn1(h)
        h = torch.relu(h)
        logit = self.fc2(h).squeeze(-1)  # (B,)

        # NOTE: return logits; use BCEWithLogitsLoss during training.
        return logit
    
    def attention_pool(self, h):
        # h: (B, T, 75)
        a = torch.tanh(self.att_w1(h))      # (B,T,64)
        a = self.att_w2(a).squeeze(-1)      # (B,T)
        w = torch.softmax(a, dim=1)         # (B,T)
        return (h * w.unsqueeze(-1)).sum(dim=1)  # (B,75)


class TENetV13_MultiTask(TENetV13):
    """
    Multi-task V13:
       - Main head: steganalysis (cover vs stego)
       - Aux head: algorithm type (QIM vs PMS) on *stego* samples only
       - Soft-conditioning: algo embedding concatenated into final classifier
    """

    def __init__(self,
                 embed_dim: int = 5,
                 n_heads: int = 5,
                 ff_dim: int = 2048,
                 algo_emb_dim: int = 8):
        super().__init__(embed_dim, n_heads, ff_dim)

        fusion_dim = 75

        # Algorithm prediction head (QIM vs PMS)
        self.algo_head = nn.Linear(fusion_dim, 2)

        # Project p=[p_QIM,p_PMS] → algo_emb (8-D)
        self.algo_project = nn.Linear(2, algo_emb_dim)

        # Final stego classifier takes [fusion + algo_emb]
        self.fc1 = nn.Linear(fusion_dim + algo_emb_dim, 64)
        self.bn1 = nn.BatchNorm1d(64)
        self.fc2 = nn.Linear(64, 1)

    def forward(self, x):
        """
        Returns:
            stego_logits:  (B,)
            algo_logits:   (B, 2)
        """
        # Use parent embedding + branch extraction + FFTE
        embeds = self._build_embeddings_with_residuals(x)
        pdc = self._select_group(embeds, self.pdc_indices)
        cic = self._select_group(embeds, self.cic_indices)
        gc  = self._select_group(embeds, self.gc_indices)
        lic = self._select_group(embeds, self.lic_indices)

        pdc_out = self.pdte(pdc)
        cic_out = self.cicte(cic)
        gc_out  = self.gcte(gc)
        lic_out = self.licte(lic)

        fused_seq = torch.cat([pdc_out, cic_out, gc_out, lic_out], dim=-1)
        fused_out = self.ffte(fused_seq)
        fused_vec = self.attention_pool(fused_out)

        # Algorithm prediction head
        algo_logits = self.algo_head(fused_vec)  # (B, 2)
        algo_probs = torch.softmax(algo_logits, dim=-1)  # (B, 2)

        # Soft-conditioning embedding
        algo_emb = torch.relu(self.algo_project(algo_probs))  # (B, algo_emb_dim)

        # Final classifier combines fused features + algo embedding
        final_vec = torch.cat([fused_vec, algo_emb], dim=-1)  # (B, 75+algo_emb)

        h = torch.relu(self.bn1(self.fc1(final_vec)))
        stego_logits = self.fc2(h).squeeze(-1)

        return stego_logits, algo_logits

class TENetV13_MultiTaskPure(TENetV13):
    """
    Pure Multi-task version of TENetV13.
    - Main head: steganalysis (cover vs stego)
    - Aux head: QIM vs PMS (only for stego samples)
    - No soft-conditioning, no feature concatenation.
    - Shared encoder (embeddings + 4 TEs + FFTE) unchanged.
    """

    def __init__(self, embed_dim=5, n_heads=5, ff_dim=2048):
        super().__init__(embed_dim, n_heads, ff_dim)

        # Add a simple algorithm classifier (2 classes: QIM, PMS)
        self.algo_head = nn.Linear(150, 2)  # uses fused_vec

    def forward(self, x):
        """
        Returns:
            stego_logits: (B,)
            algo_logits:  (B, 2)
        """

        # Reuse parent forward up to fused_vec
        embeds = self._build_embeddings_with_residuals(x)

        # Extract grouped codewords
        pdc = self._select_group(embeds, self.pdc_indices)
        cic = self._select_group(embeds, self.cic_indices)
        gc  = self._select_group(embeds, self.gc_indices)
        lic = self._select_group(embeds, self.lic_indices)

        # Branch transformers
        pdc_out = self.pdte(pdc)
        cic_out = self.cicte(cic)
        gc_out  = self.gcte(gc)
        lic_out = self.licte(lic)

        # Fusion
        fused_seq = torch.cat([pdc_out, cic_out, gc_out, lic_out], dim=-1)
        fused_out = self.ffte(fused_seq)
        fused_vec = self.attention_pool(fused_out)

        # Main stego classifier (same as TENetV13)
        h = torch.relu(self.bn1(self.fc1(fused_vec)))
        stego_logits = self.fc2(h).squeeze(-1)  # (B,)

        # Algorithm classifier
        algo_logits = self.algo_head(fused_vec)  # (B,2)

        return stego_logits, algo_logits


class TENetV13_MoE(TENetV13):
    """
    TENet V13 with Mixture-of-Experts fusion:
      - Shared embeddings + 4 branch encoders (PDC, CIC, GC, LIC) from TENetV13
      - Two separate fusion encoders: one "QIM-like", one "PMS-like"
      - A gating network that blends the two expert outputs per sample
    Output: logits of shape (batch,)
    """

    def __init__(self,
                 embed_dim: int = 5,
                 n_heads: int = 5,
                 ff_dim: int = 2048,
                 gate_hidden_dim: int = 32):
        super().__init__(embed_dim, n_heads, ff_dim)

        # Infer fusion_dim from existing classifier input to stay consistent
        fusion_dim = self.fc1.in_features  # e.g. 150 with your residual setup

        # Expert 1: QIM-like fusion transformer
        self.ffte_qim = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                d_model=fusion_dim,
                nhead=n_heads,
                dim_feedforward=ff_dim,
                batch_first=True,
            ),
            num_layers=1,
        )

        # Expert 2: PMS-like fusion transformer
        self.ffte_pms = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                d_model=fusion_dim,
                nhead=n_heads,
                dim_feedforward=ff_dim,
                batch_first=True,
            ),
            num_layers=1,
        )

        # Gating network: decides how much to trust QIM vs PMS expert
        self.gate_fc1 = nn.Linear(fusion_dim, gate_hidden_dim)
        self.gate_fc2 = nn.Linear(gate_hidden_dim, 2)  # 2 experts → 2 gate weights

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (batch, T, 15)
        Returns:
            logits: (batch,)
        """
        # 1) Build residual-augmented embeddings
        embeds = self._build_embeddings_with_residuals(x)

        # 2) Group by codeword usage
        pdc = self._select_group(embeds, self.pdc_indices)
        cic = self._select_group(embeds, self.cic_indices)
        gc  = self._select_group(embeds, self.gc_indices)
        lic = self._select_group(embeds, self.lic_indices)

        # 3) Branch-specific encoders (shared across experts)
        pdc_out = self.pdte(pdc)
        cic_out = self.cicte(cic)
        gc_out  = self.gcte(gc)
        lic_out = self.licte(lic)

        # 4) Concatenate into fused sequence: (B, T, fusion_dim)
        fused_seq = torch.cat([pdc_out, cic_out, gc_out, lic_out], dim=-1)

        # 5) Expert fusion encoders
        qim_seq = self.ffte_qim(fused_seq)   # (B, T, fusion_dim)
        pms_seq = self.ffte_pms(fused_seq)   # (B, T, fusion_dim)

        # 6) Attention pooling for each expert → (B, fusion_dim)
        qim_vec = self.attention_pool(qim_seq)
        pms_vec = self.attention_pool(pms_seq)

        # 7) Gating network (on a shared summary)
        #    Here we use the mean of the shared fused_seq as gate input
        gate_input = fused_seq.mean(dim=1)              # (B, fusion_dim)
        g = torch.relu(self.gate_fc1(gate_input))       # (B, gate_hidden_dim)
        gate_logits = self.gate_fc2(g)                  # (B, 2)
        gate = torch.softmax(gate_logits, dim=-1)       # (B, 2)

        # 8) Blend experts according to gate
        gate_qim = gate[:, 0].unsqueeze(-1)             # (B, 1)
        gate_pms = gate[:, 1].unsqueeze(-1)             # (B, 1)
        fused_vec = gate_qim * qim_vec + gate_pms * pms_vec  # (B, fusion_dim)

        # 9) Final classifier (reuses TENetV13 head)
        h = self.fc1(fused_vec)
        h = self.bn1(h)
        h = torch.relu(h)
        logit = self.fc2(h).squeeze(-1)                 # (B,)

        return logit

