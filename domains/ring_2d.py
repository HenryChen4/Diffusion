from torch.utils.data import Dataset
import numpy as np
import torch

class Ring2D_Dataset(Dataset):
    def __init__(self, n=10000, radius=1.0, noise=0.05):
        super().__init__()

        theta = np.random.rand(n) * 2 * np.pi
        r = radius + noise * np.random.randn(n)

        x = r * np.cos(theta)
        y = r * np.sin(theta)

        points = np.stack([x, y], axis=1)

        self.points = torch.tensor(points, dtype=torch.float32)

    def __len__(self):
        return len(self.points)

    def __getitem__(self, idx):
        return self.points[idx]