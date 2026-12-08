"""Published training LSQ, including scale-gradient normalization; stable inverse softplus."""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

class LSQPlusQuantizer(nn.Module):
    def __init__(
        self,
        n_bits: int = 8,
        per_channel: bool = False,
        ch_axis: int = -1,
        init_scale: float = 0.02,
    ):
        super().__init__()

        self.n_bits = n_bits
        self.per_channel = per_channel
        self.ch_axis = ch_axis
        self.init_scale_value = init_scale

        self.Qn = -(2 ** (n_bits - 1))
        self.Qp = 2 ** (n_bits - 1) - 1

        self.scale_param = nn.Parameter(torch.tensor(0.0))
        self.zp_param = nn.Parameter(torch.tensor(0.0))

        self.register_buffer("initialized", torch.tensor(False, dtype=torch.bool))
        self.register_buffer("ch_dim_size", torch.tensor(0, dtype=torch.long))

        self._scale_hook_registered = False

    @torch.no_grad()
    def _init_from_x(self, x: torch.Tensor):
        device = x.device
        dtype = x.dtype

        ch_axis = self.ch_axis if self.ch_axis >= 0 else x.ndim + self.ch_axis

        if self.per_channel:
            C = x.shape[ch_axis]
            self.ch_dim_size.data = torch.tensor(C, dtype=torch.long, device=device)

            scale_param = torch.zeros(C, device=device, dtype=dtype)
            zp_param = torch.zeros(C, device=device, dtype=dtype)

            x_perm = x.transpose(ch_axis, -1)
            x_flat = x_perm.reshape(-1, C)
            x_min = x_flat.min(dim=0)[0]
            x_max = x_flat.max(dim=0)[0]

            rng = (x_max - x_min).clamp(min=1e-5)
            scale_init = rng / (self.Qp - self.Qn)

            scale_init = torch.where(
                rng > 1e-5,
                scale_init,
                torch.full_like(scale_init, self.init_scale_value),
            )

            zp_init = (-x_min / scale_init + self.Qn).clamp(self.Qn, self.Qp)

            scale_param.copy_(torch.log(torch.expm1(scale_init)))
            zp_param.copy_(zp_init)

            self.scale_param = nn.Parameter(scale_param)
            self.zp_param = nn.Parameter(zp_param)

        else:
            self.ch_dim_size.data = torch.tensor(1, dtype=torch.long, device=device)

            x_min = x.min()
            x_max = x.max()
            rng = (x_max - x_min).clamp(min=1e-5)
            scale_init = rng / (self.Qp - self.Qn)
            if rng <= 1e-5:
                scale_init = torch.tensor(self.init_scale_value, device=device, dtype=dtype)

            zp_init = (-x_min / scale_init + self.Qn).clamp(self.Qn, self.Qp)

            scale_param = torch.log(torch.expm1(scale_init))
            zp_param = zp_init.to(dtype)

            self.scale_param = nn.Parameter(scale_param.to(device=device, dtype=dtype))
            self.zp_param = nn.Parameter(zp_param.to(device=device, dtype=dtype))

        self.initialized.data = torch.tensor(True, dtype=torch.bool, device=device)

    def _get_scale_zp(self, x: torch.Tensor):
        if (not self.initialized.item()) or (self.per_channel and self.ch_dim_size.item() == 0):
            self._init_from_x(x)

        scale = F.softplus(self.scale_param)
        zp = self.zp_param

        if self.per_channel:
            ch_axis = self.ch_axis if self.ch_axis >= 0 else x.ndim + self.ch_axis
            shape = [1] * x.ndim
            shape[ch_axis] = -1
            scale = scale.view(shape)
            zp = zp.view(shape)

        return scale, zp

    def _register_scale_hook_if_needed(self, x: torch.Tensor, scale: torch.Tensor):
        if self._scale_hook_registered or (not self.scale_param.requires_grad):
            return

        if self.per_channel:
            C = self.ch_dim_size.item()
            N_total = x.numel()
            N = N_total / max(C, 1)
        else:
            N = x.numel()

        g = 1.0 / math.sqrt(N * self.Qp)

        def scale_grad_hook(grad):
            return grad * g

        self.scale_param.register_hook(scale_grad_hook)
        self._scale_hook_registered = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        scale, zp = self._get_scale_zp(x)

        self._register_scale_hook_if_needed(x, scale)

        x_scaled = x / scale + zp
        x_clamped = x_scaled.clamp(self.Qn, self.Qp)
        x_rounded = torch.round(x_clamped)

        x_q = x_clamped + (x_rounded - x_clamped).detach()

        x_hat = (x_q - zp) * scale

        return x_hat

class AttnOutputApproxLSQ(nn.Module):
    def __init__(self, dim: int = 4096, hidden_dim: int = 1024, n_bits: int = 8):
        super().__init__()
        self.in_proj = nn.Linear(dim, hidden_dim, bias=True)
        self.act = nn.SiLU()
        self.lsq = LSQPlusQuantizer(n_bits=n_bits, per_channel=True, ch_axis=-1)
        self.out_proj = nn.Linear(hidden_dim, dim, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.lsq = self.lsq.float()
        x_norm = F.normalize(x, dim=-1)
        h = self.in_proj(x_norm)
        h = self.act(h)
        h_q = self.lsq(h.float()).to(h.dtype)
        out = self.out_proj(h_q)

        return x + out
