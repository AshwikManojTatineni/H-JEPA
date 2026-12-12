"""SIGReg: sketched isotropic-Gaussian regularizer (LeJEPA [6], paper §K).

For embeddings Z (n x D) we draw M random unit directions u_m, project h_m = Z u_m and average
the Epps-Pulley normality statistic over the projections. The statistic compares the empirical
characteristic function (ECF) of h_m with exp(-t^2/2) on t in [0, 3] with 17 trapezoid knots
(the integrand is even, so the half-domain weights are doubled).

Distributed (§K.3): the ECF is a mean over samples, so with equal shards we all-reduce the local
real and imaginary ECFs before the quadrature and use the global sample count in the prefactor.
That makes the statistic exactly invariant to how a batch is sharded.
"""
import torch
import torch.distributed as dist


class SIGReg(torch.nn.Module):
    def __init__(self, num_proj=1024, t_max=3.0, knots=17):
        super().__init__()
        self.num_proj = num_proj
        t = torch.linspace(0.0, t_max, knots)
        dt = t_max / (knots - 1)
        w = torch.full((knots,), 2 * dt)
        w[0] = w[-1] = dt
        phi = torch.exp(-0.5 * t**2)
        self.register_buffer("t", t, persistent=False)
        self.register_buffer("phi", phi, persistent=False)
        self.register_buffer("weights", w * phi, persistent=False)  # trapezoid x Gaussian window

    def directions(self, dim, device, seed):
        # Every rank must use the same directions: draw them from a generator seeded by the step.
        g = torch.Generator(device="cpu").manual_seed(int(seed))
        u = torch.randn(dim, self.num_proj, generator=g)
        return (u / u.norm(dim=0, keepdim=True)).to(device)

    def forward(self, z, seed=0):
        """z: (T, N, D) -> one normality test per timestep over the N sequences, averaged.
        A (N, D) input is treated as T=1."""
        if z.dim() == 2:
            z = z.unsqueeze(0)
        z = z.float()
        u = self.directions(z.shape[-1], z.device, seed)
        h = z @ u                                        # (T, N, M)
        xt = h.unsqueeze(-1) * self.t                    # (T, N, M, K)
        n = torch.tensor(float(z.shape[1]), device=z.device)
        re = torch.cos(xt).mean(1)                       # (T, M, K)
        im = torch.sin(xt).mean(1)
        if dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
            ws = dist.get_world_size()
            re = AllReduceMean.apply(re)
            im = AllReduceMean.apply(im)
            n = n * ws
        err = (re - self.phi) ** 2 + im**2               # (T, M, K)
        stat = (err @ self.weights) * n                  # (T, M)
        return stat.mean()


class AllReduceMean(torch.autograd.Function):
    """Mean over ranks whose backward passes the gradient through (each rank's local ECF
    contributes 1/W to the global ECF)."""

    @staticmethod
    def forward(ctx, x):
        y = x.clone()
        dist.all_reduce(y, op=dist.ReduceOp.SUM)
        return y / dist.get_world_size()

    @staticmethod
    def backward(ctx, g):
        g = g.clone()
        dist.all_reduce(g, op=dist.ReduceOp.SUM)
        return g / dist.get_world_size()
