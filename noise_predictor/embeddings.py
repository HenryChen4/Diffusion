import torch
import math

def sin_embedding(t, dim):
    device = t.device

    half_dim = dim // 2
    emb = torch.exp(
        torch.arange(half_dim, device=device) * (-math.log(10000.0) / (half_dim - 1))
    )
    emb = t.float().unsqueeze(1) * emb.unsqueeze(0)  
    emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=1)  
    return emb