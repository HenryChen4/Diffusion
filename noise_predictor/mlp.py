import math
import torch
import torch.nn as nn

from embeddings import sin_embedding

class MLP(nn.Module):
    def __init__(self, 
                 layers, 
                 activation,
                 t_emb="sin",
                 t_emb_dim=32,
                 ):
        super().__init__()
        self.t_emb = t_emb
        self.t_emb_dim = t_emb_dim

        modules = []
        for i, (in_d, out_d) in enumerate(layers):
            if i == 0:
                modules.append(nn.Linear(in_d + t_emb_dim, out_d))
            else:
                modules.append(nn.Linear(in_d, out_d))

            if i < len(layers) - 1:
                modules.append(activation())

        self.model = nn.Sequential(*modules)

    def forward(self, x, t):
        if t_emb == "sin":
            t_emb = sin_embedding(t, self.t_dim)
        else:
            raise(f"{t_emb} not yet implemented!")
        
        x_input = torch.cat([x, t_emb], dim=1)
        return self.model(x_input)