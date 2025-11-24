# src/model_tenet_v13.py

from typing import List
import torch
import torch.nn as nn
import torch.nn.functional as F

# Must match preprocess_tenet.py
CODEWORD_BITS = [
    1, 7, 5, 5,   # L0-3
    8, 1,         # P1, P0
    13, 4,        # C1, S1
    3, 4,         # GA1, GB1
    5,            # P2
    13, 4,        # C2, S2
    3, 4,         # GA2, GB2
]

# Indices of codewords in the frame, in the same order:
# [L0, L1, L2, L3, P1, P0, C1, S1, GA1, GB1, P2, C2, S2, GA2, GB2]
IDX_L0, IDX_L1, IDX_L2, IDX_L3 = 0, 1, 2, 3
IDX_P1, IDX_P0 = 4, 5
IDX_C1, IDX_S1 = 6, 7
IDX_GA1, IDX_GB1 = 8, 9
IDX_P2 = 10
IDX_C2, IDX_S2 = 11, 12
IDX_GA2, IDX_GB2 = 13, 14

PDC_IDX = [IDX_P1, IDX_P0, IDX_P2]  # P1, P0, P2
GC_IDX  = [IDX_GA1, IDX_GB1, IDX_GA2, IDX_GB2]
CIC_IDX = [IDX_C1, IDX_S1, IDX_C2, IDX_S2]
LIC_IDX = [IDX_L0, IDX_L1, IDX_L2, IDX_L3]


class CodewordEmbedding(nn.Module):
    """
    15 independent embedding tables, one per codeword type,
    as described in the paper (Table 1 + Section 3.1).
    """

    def __init__(self, d_ce: int = 5):
        super().__init__()

        sizes: List[int] = [2 ** b for b in CODEWORD_BITS]
        self.embs = nn.ModuleList(
            [nn.Embedding(num_embeddings=s, embedding_dim=d_ce) for s in sizes]
        )
        self.d_ce = d_ce
        self.num_codewords = len(CODEWORD_BITS)

        # Codeword-position embeddings (index within the frame: 0..14)
        self.codeword_pos = nn.Embedding(self.num_codewords, d_ce)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: [B, T, 15] integer codewords
        Returns:
            E: [B, T, 15, d_ce] embedding (codeword + position)
        """
        B, T, J = x.shape
        assert J == self.num_codewords

        # codeword embeddings
        cw_embs = []
        for j in range(J):
            # x[..., j] -> [B, T]
            emb = self.embs[j](x[:, :, j])  # [B, T, d_ce]
            cw_embs.append(emb.unsqueeze(2))  # [B, T, 1, d_ce]

        E_cw = torch.cat(cw_embs, dim=2)  # [B, T, 15, d_ce]

        # codeword-position embeddings: same for every time step
        idx = torch.arange(J, device=x.device)  # [15]
        pos = self.codeword_pos(idx)           # [15, d_ce]
        pos = pos.view(1, 1, J, self.d_ce)     # [1,1,15,d_ce]
        pos = pos.expand(B, T, J, self.d_ce)   # [B,T,15,d_ce]

        E = E_cw + pos
        return E  # [B, T, 15, d_ce]


class GroupTransformerEncoder(nn.Module):
    """
    A small transformer encoder over time (frames) for one codeword group (PDC / GC / CIC / LIC).
    """

    def __init__(
        self,
        num_group_codewords: int,
        d_ce: int = 5,
        n_heads: int = 5,
        ff_dim: int = 2048,
        num_layers: int = 1,
        max_frames: int = 100,
    ):
        super().__init__()
        self.num_group_codewords = num_group_codewords
        self.d_ce = d_ce
        self.d_model = num_group_codewords * d_ce

        # Temporal position embedding for frames (0..max_frames-1)
        self.frame_pos = nn.Embedding(max_frames, self.d_model)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.d_model,
            nhead=n_heads,
            dim_feedforward=ff_dim,
            activation="gelu",
            batch_first=True,  # input [B, T, D]
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

    def forward(self, group_emb: torch.Tensor) -> torch.Tensor:
        """
        group_emb: [B, T, K, d_ce] for this group (K=num_group_codewords)
        Returns:
            pooled: [B, d_model] (mean-pooled over time)
        """
        B, T, K, d = group_emb.shape
        assert K == self.num_group_codewords
        assert d == self.d_ce

        x = group_emb.reshape(B, T, K * d)  # [B,T,d_model]

        # add temporal position embedding
        pos_idx = torch.arange(T, device=x.device)
        pos = self.frame_pos(pos_idx)[None, :, :]  # [1,T,d_model]
        x = x + pos

        out = self.encoder(x)  # [B,T,d_model]

        # global average pooling over time
        pooled = out.mean(dim=1)  # [B,d_model]
        return pooled


class FFTE(nn.Module):
    """
    Feature fusion transformer encoder (FFTE) over the four group-level representations.
    """

    def __init__(self, in_dims, d_ffte: int = 20, n_heads: int = 5, ff_dim: int = 2048, num_layers: int = 1):
        """
        in_dims: list of input dimensions [d_pd, d_gc, d_cic, d_lic]
        """
        super().__init__()
        assert len(in_dims) == 4

        self.proj = nn.ModuleList(
            [nn.Linear(d_in, d_ffte) for d_in in in_dims]
        )

        # 4 tokens: PD, GC, CIC, LIC
        self.token_pos = nn.Embedding(4, d_ffte)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_ffte,
            nhead=n_heads,
            dim_feedforward=ff_dim,
            activation="gelu",
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

    def forward(self, pd, gc, cic, lic):
        """
        pd, gc, cic, lic: [B, d_pd/d_gc/d_cic/d_lic]
        Returns:
            fused: [B, d_ffte]
        """
        B = pd.shape[0]

        tokens = []
        for i, vec in enumerate([pd, gc, cic, lic]):
            tokens.append(self.proj[i](vec).unsqueeze(1))  # [B,1,d_ffte]

        x = torch.cat(tokens, dim=1)  # [B,4,d_ffte]

        # add token position embedding (which group)
        idx = torch.arange(4, device=x.device)
        pos = self.token_pos(idx)[None, :, :]  # [1,4,d_ffte]
        x = x + pos

        out = self.encoder(x)  # [B,4,d_ffte]
        fused = out.mean(dim=1)  # [B,d_ffte]
        return fused


class TenetV13(nn.Module):
    """
    TENet-like architecture based on V13 (codeword-usage-specific transformer encoders + FFTE).

    Input: x [B, T, 15] integer codewords from .g729a segments.
    Output: logits [B, 2] (cover/stego).
    """

    def __init__(self,
                 d_ce: int = 5,
                 n_heads: int = 5,
                 ff_dim: int = 2048,
                 group_layers: int = 1,
                 ffte_layers: int = 1,
                 max_frames: int = 100):
        super().__init__()

        self.embedding = CodewordEmbedding(d_ce=d_ce)

        # group encoders
        self.pd_encoder = GroupTransformerEncoder(
            num_group_codewords=len(PDC_IDX),
            d_ce=d_ce,
            n_heads=n_heads,
            ff_dim=ff_dim,
            num_layers=group_layers,
            max_frames=max_frames,
        )
        self.gc_encoder = GroupTransformerEncoder(
            num_group_codewords=len(GC_IDX),
            d_ce=d_ce,
            n_heads=n_heads,
            ff_dim=ff_dim,
            num_layers=group_layers,
            max_frames=max_frames,
        )
        self.cic_encoder = GroupTransformerEncoder(
            num_group_codewords=len(CIC_IDX),
            d_ce=d_ce,
            n_heads=n_heads,
            ff_dim=ff_dim,
            num_layers=group_layers,
            max_frames=max_frames,
        )
        self.lic_encoder = GroupTransformerEncoder(
            num_group_codewords=len(LIC_IDX),
            d_ce=d_ce,
            n_heads=n_heads,
            ff_dim=ff_dim,
            num_layers=group_layers,
            max_frames=max_frames,
        )

        d_pd = len(PDC_IDX) * d_ce
        d_gc = len(GC_IDX) * d_ce
        d_cic = len(CIC_IDX) * d_ce
        d_lic = len(LIC_IDX) * d_ce

        # FFTE: fuse 4 group-level representations
        self.ffte = FFTE(
            in_dims=[d_pd, d_gc, d_cic, d_lic],
            d_ffte=20,       # matches 4 * 5 for non-PD groups; small and fast
            n_heads=n_heads,
            ff_dim=ff_dim,
            num_layers=ffte_layers,
        )

        # classifier head
        self.fc1 = nn.Linear(20, 32)
        self.dropout1 = nn.Dropout(p=0.3)
        self.fc2 = nn.Linear(32, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: [B, T, 15] int64
        """
        # [B, T, 15, d_ce]
        E = self.embedding(x)

        # group selection
        # PDCs: P1, P0, P2
        E_pd = E[:, :, PDC_IDX, :]   # [B,T,3,d_ce]
        E_gc = E[:, :, GC_IDX, :]    # [B,T,4,d_ce]
        E_cic = E[:, :, CIC_IDX, :]  # [B,T,4,d_ce]
        E_lic = E[:, :, LIC_IDX, :]  # [B,T,4,d_ce]

        pd_repr = self.pd_encoder(E_pd)    # [B, 3*d_ce]
        gc_repr = self.gc_encoder(E_gc)    # [B, 4*d_ce]
        cic_repr = self.cic_encoder(E_cic) # [B, 4*d_ce]
        lic_repr = self.lic_encoder(E_lic) # [B, 4*d_ce]

        fused = self.ffte(pd_repr, gc_repr, cic_repr, lic_repr)  # [B,20]

        h = F.relu(self.fc1(fused))
        h = self.dropout1(h)
        logits = self.fc2(h)
        return logits
