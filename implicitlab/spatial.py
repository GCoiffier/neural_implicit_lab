import torch
import math
import itertools
from mouette.geometry import AABB


class RadiusNeighborsGrid:
    """Uniform grid for fixed-radius neighbor queries. Built and queried with tensor operations only, so that it runs on the GPU.

    Points are sorted by cell. Each cell stores the index of its first point and its number of points.
    """

    def __init__(self, points: torch.Tensor, cell_size: float, domain: AABB = None):
        """
        Args:
            points (torch.Tensor): (N, d) points to index. The grid is stored on their device.
            cell_size (float): side length of a grid cell.
            domain (AABB, optional): domain covered by the grid. Points outside of the domain are put in the closest boundary cell. If not provided, the grid covers the bounding box of the points. Defaults to None.
        """
        self.cell_size: float = float(cell_size)
        self.dim: int = points.shape[1]
        self.device: torch.device = points.device
        points = points.detach()

        if domain is None or not isinstance(domain, AABB):
            self.grid_min = points.min(dim=0).values
            self.grid_max = points.max(dim=0).values
        else:
            self.grid_min = torch.tensor(domain.mini, dtype=points.dtype, device=self.device)
            self.grid_max = torch.tensor(domain.maxi, dtype=points.dtype, device=self.device)
        self.res = torch.floor((self.grid_max - self.grid_min) / self.cell_size).long() + 1 # (dim,) number of cells along each axis

        # Row-major strides: cell (i,j,k) has linear index i*s0 + j*s1 + k*s2
        self.strides = torch.ones(self.dim, dtype=torch.long, device=self.device)
        for i in range(self.dim - 2, -1, -1):
            self.strides[i] = self.strides[i + 1] * self.res[i + 1]
        n_cells = int(torch.prod(self.res).item())

        # Sort the points by cell, so that the points of a cell are contiguous in self.points.
        # self.perm maps a sorted position back to the original point index.
        cell = self._cell_coords(points).clamp_(min=torch.zeros_like(self.res), max=self.res - 1)
        sorted_cell_ids, self.perm = torch.sort((cell * self.strides).sum(dim=1), stable=True)
        self.points = points[self.perm].contiguous()

        # The points of cell c are self.points[cell_start[c] : cell_start[c] + cell_count[c]]
        counts = torch.bincount(sorted_cell_ids, minlength=n_cells)
        self.cell_count = counts.to(torch.int32)
        self.cell_start = (torch.cumsum(counts, 0) - counts).to(torch.int32)

    def _cell_coords(self, x):
        # Integer cell coordinates of the positions x. Can be outside of the grid (negative or >= res).
        return torch.floor((x - self.grid_min) / self.cell_size).long()

    @torch.no_grad()
    def query_ball(self, x: torch.Tensor, radius: float):
        """Finds all the points at distance < radius of the query points x.

        Args:
            x (torch.Tensor): (N, d) query points.
            radius (float): radius of the query.

        Returns:
            torch.Tensor, torch.Tensor: pairs (query index, point index) of all queries and points at distance < radius from each other.
        """
        # Points within radius of x are at most k cells away from the cell of x along each axis
        k = max(1, math.ceil(radius / self.cell_size - 1e-6))
        stencil = torch.tensor(list(itertools.product(range(-k, k + 1), repeat=self.dim)), dtype=torch.int32, device=self.device)
        n_cells_in_stencil, n_queries = stencil.shape[0], x.shape[0]

        # A slot is a pair (query, cell in its stencil)
        neighbor_cells = self._cell_coords(x)[:, None, :] + stencil[None] # (n_queries, n_cells_in_stencil, dim)
        valid = ((neighbor_cells >= 0) & (neighbor_cells < self.res)).all(dim=-1) # cells outside of the grid are invalid
        cell_ids = torch.where(valid, (neighbor_cells * self.strides).sum(dim=-1), 0).reshape(-1) # (n_queries * n_cells_in_stencil,)
        counts = torch.where(valid.reshape(-1), self.cell_count[cell_ids], 0) # number of points in each slot
        start = self.cell_start[cell_ids]

        # Expand each slot into the list of its points: the j-th pair comes from slot_of_pair[j],
        # and is the (j - number of pairs of the previous slots)-th point of this slot.
        cumulative_counts = torch.cumsum(counts, 0)
        n_pairs = int(cumulative_counts[-1].item()) if cumulative_counts.numel() > 0 else 0
        slot_of_pair = torch.repeat_interleave(torch.arange(n_queries * n_cells_in_stencil, device=self.device), counts, output_size=n_pairs)
        offset_in_slot = torch.arange(n_pairs, device=self.device) - (cumulative_counts - counts)[slot_of_pair]
        point_ids = start[slot_of_pair].long() + offset_in_slot
        query_ids = torch.div(slot_of_pair, n_cells_in_stencil, rounding_mode="floor")

        # The stencil is a box: only keep the points inside the ball
        keep = torch.sum((x[query_ids] - self.points[point_ids]) ** 2, dim=1) < radius * radius
        return query_ids[keep], self.perm[point_ids[keep]]
