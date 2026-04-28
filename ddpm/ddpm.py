import torch
import torch.nn as nn
import torch.nn.functional as F

from tqdm import trange

class DDPM_Model(nn.Module):
    def __init__(self,
                 max_T,
                 beta_0,
                 beta_T,
                 sample_shape,
                 noise_predictor):
        super().__init__()
        self.max_T = max_T
        self.beta_0 = beta_0
        self.beta_T = beta_T

        self.noise_predictor = noise_predictor
        self.sample_shape = sample_shape

        # non model parameters
        self.register_buffer(
            "beta_scheduler",
            torch.linspace(self.beta_0, self.beta_T, steps=self.max_T)
        )
        self.register_buffer("a", 1.0 - self.beta_scheduler)
        self.register_buffer("a_bar", torch.cumprod(self.a, dim=0))

    def _forward_diffuse(self, 
                         x0,
                         t,
                         norm=None):
        if norm is not None:
            x0 = norm(x0)

        eta_t = torch.randn_like(x0)

        a_bar_t = self.a_bar[t]
        while a_bar_t.dim() < x0.dim():
            a_bar_t = a_bar_t.unsqueeze(-1)

        x_t = torch.sqrt(a_bar_t) * x0 + torch.sqrt(1.0 - a_bar_t) * eta_t

        return x_t, eta_t
    
    def forward(self,
                x,
                norm=None):
        b = x.size()[0]
        t = torch.randint(0, self.max_T, (b,), device=x.device)

        x_t, eta_t = self._forward_diffuse(x, t, norm)
        eta_pred = self.noise_predictor(x_t, t)

        return eta_pred, eta_t

    @torch.no_grad()
    def sample(self, n):
        self.eval()
        device = next(self.parameters()).device
        x_t = torch.randn(size=(n, *self.sample_shape), device=device)
        reshape_shape = (n,) + (1,) * (x_t.dim() - 1)

        for t_step in reversed(range(self.max_T)):
            t = torch.full(size=(n, ),
                           fill_value=t_step,
                           dtype=torch.long,
                           device=device)
            
            b_t = self.beta_scheduler[t].view(reshape_shape)
            a_t = self.a[t].view(reshape_shape)
            a_bar_t = self.a_bar[t].view(reshape_shape)

            eta_p = self.noise_predictor(x_t, t)
            z = torch.randn_like(x_t) if t_step > 0 else torch.zeros_like(x_t)
            x_t = (1 / torch.sqrt(a_t)) * (x_t - ((1 - a_t) / torch.sqrt(1 - a_bar_t)) * eta_p) + torch.sqrt(b_t) * z

        return x_t.cpu()

def ddpm_criterion(eta_p, eta):
    return F.mse_loss(eta_p, eta)