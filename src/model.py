# File: src/model.py
import torch
import torch.nn as nn

class TENet(nn.Module):
    def __init__(self):
        super().__init__()
        # Embedding sizes (based on bit widths from Table 1:contentReference[oaicite:9]{index=9})
        # Bits: L0(1),L1(7),L2(5),L3(5), P1(8),P0(1), C1(13),S1(4), GA1(3),GB1(3), P2(5), C2(13),S2(4), GA2(4),GB2(4)
        sizes = [2, 128, 32, 32, 256, 2, 8192, 16, 8, 8, 32, 8192, 16, 16, 16]
        embed_dim = 20  # choose such that group dims divisible by 5 heads
        self.embed_layers = nn.ModuleList(
            nn.Embedding(s, embed_dim) for s in sizes
        )
        # Transformer encoder branches for each group
        # PDCTE: codewords [P1,P0,P2] indices [4,5,10] -> dim = 3*20 = 60
        # GCTE: [GA1,GB1,GA2,GB2] -> 4*20 = 80
        # CICTE: [C1,S1,C2,S2] -> 4*20 = 80
        # LICTE: [L0,L1,L2,L3] -> 4*20 = 80
        heads = 5
        self.pdte = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(d_model=60, nhead=heads), num_layers=2)
        self.gcte = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(d_model=80, nhead=heads), num_layers=2)
        self.cicte = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(d_model=80, nhead=heads), num_layers=2)
        self.licte = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(d_model=80, nhead=heads), num_layers=2)
        # Fusion MLP: FC -> BN -> Sigmoid
        # Input dim = 60+80+80+80 = 300
        self.fc1 = nn.Linear(300, 64)
        self.bn1 = nn.BatchNorm1d(64)
        self.fc2 = nn.Linear(64, 1)  # single logit

    def forward(self, x):
        # x: (batch, 100, 15) of codeword indices (uint16)
        bsz = x.size(0)
        # Embed each of the 15 codewords
        # After embedding: list of (batch,100,embed_dim)
        embeds = []
        for i, emb in enumerate(self.embed_layers):
            emb_x = emb(x[:,:,i])  # (batch,100,embed_dim)
            embeds.append(emb_x)
        # Gather groups by concatenating embeddings for codes in group:
        # PD group indices [4,5,10]
        pd = torch.cat([embeds[4], embeds[5], embeds[10]], dim=2)  # (batch,100,60)
        gc = torch.cat([embeds[8], embeds[9], embeds[13], embeds[14]], dim=2)  # (batch,100,80)
        ci = torch.cat([embeds[6], embeds[7], embeds[11], embeds[12]], dim=2)  # (batch,100,80)
        li = torch.cat([embeds[0], embeds[1], embeds[2], embeds[3]], dim=2)   # (batch,100,80)
        # Transformer encoders expect shape (seq_len, batch, dim)
        pd_out = self.pdte(pd.transpose(0,1)).transpose(0,1)  # (batch,100,60)
        gc_out = self.gcte(gc.transpose(0,1)).transpose(0,1)  # (batch,100,80)
        ci_out = self.cicte(ci.transpose(0,1)).transpose(0,1)  # (batch,100,80)
        li_out = self.licte(li.transpose(0,1)).transpose(0,1)  # (batch,100,80)
        # Average pooling over frames (100) -> (batch, dim)
        pd_vec = pd_out.mean(dim=1)
        gc_vec = gc_out.mean(dim=1)
        ci_vec = ci_out.mean(dim=1)
        li_vec = li_out.mean(dim=1)
        # Concatenate and fuse
        x_cat = torch.cat([pd_vec, gc_vec, ci_vec, li_vec], dim=1)  # (batch,300)
        h = torch.relu(self.bn1(self.fc1(x_cat)))
        logit = self.fc2(h).squeeze(1)  # (batch)
        return torch.sigmoid(logit)   # output cover-stego probability
