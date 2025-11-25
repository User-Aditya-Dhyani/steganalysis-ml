import torch
import torch.nn as nn

class TENet(nn.Module):
    def __init__(self):
        super().__init__()
        # Embedding sizes based on bit widths
        sizes = [2, 128, 32, 32, 256, 2, 8192, 16, 8, 8, 32, 8192, 16, 16, 16]
        embed_dim = 20  # suitable for 5-head transformers
        self.embed_layers = nn.ModuleList(
            nn.Embedding(s, embed_dim) for s in sizes
        )

        # Transformer encoder branches
        heads = 5
        self.pdte = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(d_model=60, nhead=heads, batch_first=True), num_layers=2)
        self.gcte = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(d_model=80, nhead=heads, batch_first=True), num_layers=2)
        self.cicte = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(d_model=80, nhead=heads, batch_first=True), num_layers=2)
        self.licte = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(d_model=80, nhead=heads, batch_first=True), num_layers=2)

        # Fusion MLP
        self.fc1 = nn.Linear(300, 64)
        self.bn1 = nn.BatchNorm1d(64)
        self.fc2 = nn.Linear(64, 1)

    def forward(self, x):
        # x: (batch, 100, 15)
        embeds = [emb(x[:,:,i]) for i, emb in enumerate(self.embed_layers)]

        pd = torch.cat([embeds[4], embeds[5], embeds[10]], dim=2)  # (batch, 100, 60)
        gc = torch.cat([embeds[8], embeds[9], embeds[13], embeds[14]], dim=2)  # (batch, 100, 80)
        ci = torch.cat([embeds[6], embeds[7], embeds[11], embeds[12]], dim=2)  # (batch, 100, 80)
        li = torch.cat([embeds[0], embeds[1], embeds[2], embeds[3]], dim=2)  # (batch, 100, 80)

        pd_out = self.pdte(pd)  # (batch, 100, 60)
        gc_out = self.gcte(gc)
        ci_out = self.cicte(ci)
        li_out = self.licte(li)

        pd_vec = pd_out.mean(dim=1)
        gc_vec = gc_out.mean(dim=1)
        ci_vec = ci_out.mean(dim=1)
        li_vec = li_out.mean(dim=1)

        x_cat = torch.cat([pd_vec, gc_vec, ci_vec, li_vec], dim=1)  # (batch, 300)
        h = torch.relu(self.bn1(self.fc1(x_cat)))
        logit = self.fc2(h).squeeze(1)
        return torch.sigmoid(logit)
