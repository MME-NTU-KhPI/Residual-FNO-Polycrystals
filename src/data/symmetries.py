"""The 48 symmetries of the cube as torch operations on fields (B, C, n, n, n): the augmentation of every training run, and the standardization statistics averaged over channel orbits."""
import numpy as np
import torch

from src.data.microstructure import channel_maps, mandel_rotation, octahedral_group, spatial_action


class Octahedral:
    """The 48 cube symmetries on batches of fields (B, C, n, n, n).

    Fields are transformed raw, before the standardization, because the standardization is not equivariant. Its statistics are averaged over the channel orbits of the group, so that
    the standardized field transforms in the same way.
    `head` picks the action on the target channels: "a36", the localization tensor, A' = R A R^T, or "ustar", a nodal field of 18 channels (channel 6 i + k is component i under load k),
    whose matrix on the channels is Q kron R. `orbits21` and `orbits_y` hold the channel orbits of the stiffness and of the target.
    """

    def __init__(self, dev="cuda", head="a36"):
        if head not in ("a36", "ustar"):
            raise ValueError(f"head {head!r} is not a36 or ustar")
        self.ops = []
        for Q in octahedral_group():
            inv, flips = spatial_action(Q)
            M21, MY = channel_maps(Q)
            if head == "ustar":
                MY = np.kron(Q, mandel_rotation(Q))
            self.ops.append((inv, flips, torch.tensor(M21, dtype=torch.float32, device=dev), torch.tensor(MY, dtype=torch.float32, device=dev)))
        self.orbits21 = self._orbits([o[2].cpu().numpy() for o in self.ops])
        self.orbits_y = self._orbits([o[3].cpu().numpy() for o in self.ops])

    @staticmethod
    def _orbits(mats):
        k = mats[0].shape[0]
        adj = np.zeros((k, k), dtype=bool)
        for M in mats:
            adj |= np.abs(M) > 1e-9
        seen, orbits = set(), []
        for i in range(k):
            if i in seen:
                continue
            stack, orb = [i], set()
            while stack:
                a = stack.pop()
                if a in orb:
                    continue
                orb.add(a)
                stack.extend(np.nonzero(adj[a] | adj[:, a])[0].tolist())
            seen |= orb
            orbits.append(sorted(orb))
        return orbits

    @staticmethod
    def orbit_stats(x, orbits):
        """The mean and the standard deviation of every channel of x (V, C, n, n, n), equalized within each orbit: both are (1, C, 1, 1, 1)."""
        mu = x.mean((0, 2, 3, 4))
        var = x.var((0, 2, 3, 4))
        for orb in orbits:
            mu[orb] = mu[orb].mean()
            var[orb] = var[orb].mean()
        return mu.view(1, -1, 1, 1, 1), var.sqrt().view(1, -1, 1, 1, 1) + 1e-8

    def apply(self, X, Y, g):
        """The symmetry number g on the input X and the target Y; Y may be None (a batch without ground truth)."""
        inv, flips, M21, MY = self.ops[g]
        ax = [2 + k for k in flips]
        perm = [0, 1] + [2 + k for k in inv]

        def act(F, M):
            if ax:
                F = torch.flip(F, ax)
            F = F.permute(perm).contiguous()
            return torch.einsum("ij,bjxyz->bixyz", M.to(F.dtype), F)
        return act(X, M21), (None if Y is None else act(Y, MY))
