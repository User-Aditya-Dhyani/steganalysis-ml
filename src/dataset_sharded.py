import torch
from torch.utils.data import Dataset
from pathlib import Path
import random

class VStegoShardedDataset(Dataset):
    """
    Loads sharded VStego800K dataset.

    Directory structure:
        data_shards/train/shard_00001.pt
        data_shards/train/shard_00002.pt
        ...
        data_shards/test/shard_00001.pt
        ...

    Each shard file is a dict containing:
        - "x": [N, C, 100, 80]  tensor
        - "label": [N]         tensor
        - "algorithm": list[str]
        - "embedding_rate": [N] tensor
        - "language": list[str]
        - "filename": list[str]
    """

    def __init__(self, root: Path, split: str):
        """
        Args:
            root: Path to data_shards directory
            split: "train" or "test"
        """
        self.split = split
        self.dir = Path(root) / split
        if not self.dir.exists():
            raise FileNotFoundError(f"Shard directory not found: {self.dir}")

        # List all shard files
        self.shards = sorted(self.dir.glob("shard_*.pt"))
        if not self.shards:
            raise FileNotFoundError(f"No shard files found in {self.dir}")

        # For fast indexing
        # Build a list of (shard_idx, inside_index)
        self.index_map = []
        for s_idx, shard_path in enumerate(self.shards):
            shard = torch.load(shard_path, map_location="cpu")
            N = shard["x"].shape[0]
            # map global index → which shard + inside index
            for i in range(N):
                self.index_map.append((s_idx, i))

        print(f"[VStegoShardedDataset] Split={split}, Shards={len(self.shards)}, Samples={len(self.index_map)}")

        # Runtime shard cache
        self.cache = {}  # shard_idx → data dict

    def __len__(self):
        return len(self.index_map)

    def _load_shard(self, s_idx):
        """
        Load a shard into CPU memory if not already cached.
        Keeps only 1 shard in cache at any time to reduce RAM.
        """
        if s_idx in self.cache:
            return self.cache[s_idx]

        # Clear old cache (keep RAM tiny)
        self.cache = {}

        shard_path = self.shards[s_idx]
        shard_data = torch.load(shard_path, map_location="cpu")
        self.cache[s_idx] = shard_data
        return shard_data

    def __getitem__(self, idx):
        """
        Returns:
            {
                "x": tensor[C,100,80],
                "label": int,
                "algorithm": str,
                "rate": float,
                "language": str,
                "filename": str
            }
        """
        shard_idx, inside_idx = self.index_map[idx]
        shard = self._load_shard(shard_idx)

        return {
            "x": shard["x"][inside_idx],  # [C,100,80]
            "label": int(shard["label"][inside_idx].item()),
            "algorithm": shard["algorithm"][inside_idx],
            "rate": float(shard["embedding_rate"][inside_idx].item()),
            "language": shard["language"][inside_idx],
            "filename": shard["filename"][inside_idx],
        }
