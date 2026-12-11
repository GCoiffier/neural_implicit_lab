import math
import numpy as np
import mouette as M
from mouette.geometry import AABB

import torch
from torch import nn

from ...data import fields
from ..implicit_model import ImplicitModel


def wendland_c2(r):
    """Wendland C2 kernel. Equals 1 at r=0 and vanishes for r >= 1."""
    return (1 - r) ** 4 * (4 * r + 1)


def squared_distance_to_box(points, box_min, box_size):
    """Squared euclidean distance from points to axis-aligned boxes. Points inside a box are at distance 0."""
    below = (box_min - points).clamp(min=0)
    above = (points - box_min - box_size).clamp(min=0)
    gap = below + above
    return torch.sum(gap * gap, dim=-1)


class _RBFLevel(nn.Module):
    """
    One level of RBF encoding. All kernels share the same radius and their centers are placed on a (possibly jittered) regular grid covering the domain.
    When the grid would have too many centers, only the ones closest to the geometry are kept.

    For fast evaluation, the domain is divided into cells and we precompute for each cell the list of centers whose support intersects it.
    """

    def __init__(
        self,
        geometry: M.mesh.Mesh,
        domain: AABB,
        radius: float,
        log2_n_centers_per_level: int,
        feature_size: int,
        target_mean_number_of_neighbors: int = 16,
        feature_init_scale: float = 1e-4,
        center_jitter_magnitude: float = 0.,
    ):
        """
        Args:
            geometry (M.mesh.Mesh): the geometry. Used to select which centers to keep when the grid has too many of them.
            domain (AABB): domain covered by the centers.
            radius (float): radius of the kernels. Will be slightly adjusted to fit an integer number of grid cells over the domain.
            log2_n_centers_per_level (int): maximal number of centers, in log2 scale.
            feature_size (int): number of features per center.
            target_mean_number_of_neighbors (int, optional): average number of kernels that cover a given point. Defaults to 16.
            feature_init_scale (float, optional): features are initialized uniformly in [-feature_init_scale, feature_init_scale]. Defaults to 1e-4.
            center_jitter_magnitude (float, optional): random perturbation of the centers, as a fraction of a grid cell. Defaults to 0.
        """
        super().__init__()
        self.dim: int = geometry.dim
        self.domain: AABB = domain
        self.feature_size: int = feature_size
        self.res, self.radius = self._compute_resolution(float(radius), target_mean_number_of_neighbors)

        # Generate centers
        max_n_centers = 2 ** log2_n_centers_per_level
        if self.res ** self.dim <= max_n_centers:
            centers = self._generate_centers_on_grid(center_jitter_magnitude)
        else:
            centers = self._generate_centers_near_geometry(geometry, center_jitter_magnitude, max_n_centers)
        centers = torch.as_tensor(centers, dtype=torch.float32)
        n_centers = centers.shape[0]

        # Grid of cells used for neighbor lookup. Same resolution as the grid of centers.
        cell_size = np.asarray(self.domain.span, dtype=np.float64) / self.res
        strides = [self.res ** (self.dim - 1 - i) for i in range(self.dim)]
        self.register_buffer("domain_min", torch.as_tensor(np.asarray(self.domain.mini), dtype=torch.float32))
        self.register_buffer("cell_size", torch.as_tensor(cell_size, dtype=torch.float32))
        self.register_buffer("strides", torch.as_tensor(strides, dtype=torch.long))
        self.register_buffer("max_cell_coords", torch.full((self.dim,), self.res - 1, dtype=torch.long))

        # Neighbor table is built on the gpu if available, then stored on the cpu like the rest of the module
        build_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        neighbor_table, cell_to_row = self._build_neighbor_table(centers.to(build_device))
        self.register_buffer("neighbor_table", neighbor_table.cpu()) # (n_rows, width): centers reaching each cell
        self.register_buffer("cell_to_row", cell_to_row.cpu()) # (res^dim,): row of the table for each cell

        # A dummy center (index n_centers) far away from the domain is used to pad the neighbor table.
        # Its kernel value is always 0, so it never contributes.
        span = float(self.domain.span.max())
        dummy_center = torch.as_tensor(np.asarray(domain.mini) - 1e3 * max(span, 1.), dtype=torch.float32)[None]
        self.register_buffer("centers", torch.cat([centers, dummy_center]).contiguous()) # centers are not trained

        features = torch.zeros((n_centers + 1, self.feature_size), dtype=torch.float32)
        features[:n_centers].uniform_(-feature_init_scale, feature_init_scale)
        self.features = nn.Parameter(features)

    def _compute_resolution(self, radius: float, target_mean_number_of_neighbors: int):
        """Computes the number of grid cells per axis such that a ball of the given radius contains on average `target_mean_number_of_neighbors` centers,
        that is vol(ball(radius)) / cell_size^dim = target_mean_number_of_neighbors. The radius is then adjusted to the rounded resolution.

        Returns:
            (int, float): the resolution and the adjusted radius.
        """
        span = float(self.domain.span.max())
        unit_ball_volume = math.pi ** (self.dim / 2) / math.gamma(self.dim / 2 + 1)
        cell_size = (unit_ball_volume * radius ** self.dim / target_mean_number_of_neighbors) ** (1 / self.dim)
        res = max(1, round(span / cell_size))
        cell_size = span / res
        radius = (target_mean_number_of_neighbors * cell_size ** self.dim / unit_ball_volume) ** (1 / self.dim)
        return res, radius

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        # The centers are randomly jittered, so the neighbor table built in the constructor
        # may not have the same shape as the saved one. We resize it before loading.
        key = prefix + "neighbor_table"
        if key in state_dict:
            self.neighbor_table = torch.empty_like(state_dict[key], device=self.neighbor_table.device)
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    @property
    def centers_as_array(self):
        return self.centers[:-1, :].detach().cpu().numpy()

    def _generate_centers_on_grid(self, jitter: float):
        n_cells = self.res ** self.dim
        cell_size = self.domain.span / self.res
        cell_coords = np.stack(np.unravel_index(np.arange(n_cells), (self.res,) * self.dim), axis=-1)
        jitter_offsets = jitter * (np.random.rand(*cell_coords.shape) - 0.5)
        return self.domain.mini + (cell_coords + 0.5 + jitter_offsets) * cell_size

    def _distance_to_geometry(self, distance_field, points, batch_size: int = 2**20):
        distances = []
        for i in range(0, points.shape[0], batch_size):
            distances.append(np.abs(distance_field.compute(points[i : i + batch_size])))
        return np.concatenate(distances)

    def _generate_centers_near_geometry(self, geometry, jitter: float, max_n_centers: int):
        """Generates the `max_n_centers` points of the grid that are closest to the geometry.
        To avoid computing the distance on the whole grid, we first discard regions of space using a coarser grid.
        """
        cell_size = self.domain.span / self.res
        distance_field = fields.Distance(geometry, signed=False)

        # Coarse grid: each coarse cell contains (at most) coarse_factor^dim cells of the fine grid
        coarse_factor = 8
        res_coarse = math.ceil(self.res / coarse_factor)
        coarse_coords = np.stack(np.unravel_index(np.arange(res_coarse ** self.dim), (res_coarse,) * self.dim), axis=-1)
        coarse_sizes = np.minimum(coarse_factor, res_coarse - coarse_coords * coarse_factor) # coarse cells on the border are smaller
        coarse_centers = self.domain.mini + (coarse_coords * coarse_factor + 0.5 * coarse_sizes) * cell_size

        # Bounds on the distance to the geometry of any point inside a coarse cell
        coarse_distances = self._distance_to_geometry(distance_field, coarse_centers)
        half_diagonal = 0.5 * np.linalg.norm(coarse_sizes * cell_size, axis=1)
        max_dist_in_cell = coarse_distances + half_diagonal
        min_dist_in_cell = coarse_distances - half_diagonal

        # Taking coarse cells by increasing max distance until they hold max_n_centers points gives a distance bound.
        # Coarse cells whose min distance is above this bound can be discarded.
        order = np.argsort(max_dist_in_cell)
        n_points_in_cell = np.prod(coarse_sizes, axis=1)
        n_reached = np.searchsorted(np.cumsum(n_points_in_cell[order]), max_n_centers)
        distance_bound = max_dist_in_cell[order[min(n_reached, order.size - 1)]]
        candidate_cells = np.flatnonzero(min_dist_in_cell < distance_bound)

        # Fine grid points inside the candidate coarse cells
        offsets = np.stack(np.meshgrid(*[np.arange(coarse_factor)] * self.dim, indexing="ij"), axis=-1).reshape(-1, self.dim)
        cell_coords = coarse_coords[candidate_cells][:, None, :] * coarse_factor + offsets[None]
        cell_coords = cell_coords.reshape(-1, self.dim)
        cell_coords = cell_coords[np.all(cell_coords < self.res, axis=1)] # remove cells outside of the domain
        jitter_offsets = jitter * (np.random.rand(*cell_coords.shape) - 0.5)
        points = self.domain.mini + (cell_coords + 0.5 + jitter_offsets) * cell_size

        # Keep the max_n_centers closest points
        distances = self._distance_to_geometry(distance_field, points)
        closest = np.argpartition(distances, max_n_centers - 1)[:max_n_centers]
        return points[closest]

    @torch.no_grad()
    def _build_neighbor_table(self, centers: torch.Tensor, chunk_size: int = 2**14):
        """Builds the table of the centers whose support intersects each cell of the grid.

        Only the cells reached by at least one kernel get their own row in the table. All other cells point to the last row, which is empty.
        Rows are padded with the index of the dummy center.

        Args:
            centers (torch.Tensor): (N, dim) centers, without the dummy one. The table is built on their device.
            chunk_size (int, optional): number of centers processed at once. Defaults to 2**14.

        Returns:
            (torch.Tensor, torch.Tensor): the (n_rows, width) neighbor table and the (res^dim,) row index of each cell.
        """
        device, dim, n_centers = centers.device, self.dim, centers.shape[0]
        domain_min, cell_size = self.domain_min.to(device), self.cell_size.to(device)
        strides = self.strides.to(device)

        # A kernel can only reach cells that are at most ceil(radius / cell_size) cells away along each axis
        reach = [math.ceil(self.radius / float(c)) for c in cell_size]
        stencil = torch.cartesian_prod(*[torch.arange(-k, k + 1, device=device) for k in reach]).reshape(-1, dim)

        # List all (cell, center) pairs where the kernel support intersects the cell
        all_cell_ids, all_center_ids = [], []
        for start in range(0, n_centers, chunk_size):
            chunk_centers = centers[start : start + chunk_size] # (C, dim)
            center_cells = torch.floor((chunk_centers - domain_min) / cell_size).long()
            neighbor_cells = center_cells[:, None, :] + stencil[None] # (C, S, dim)
            cell_min_corner = domain_min + neighbor_cells * cell_size
            dist2 = squared_distance_to_box(chunk_centers[:, None], cell_min_corner, cell_size)
            inside_grid = ((neighbor_cells >= 0) & (neighbor_cells <= self.res - 1)).all(dim=-1)
            keep = (dist2 < self.radius ** 2) & inside_grid
            center_ids = torch.arange(start, start + chunk_centers.shape[0], device=device)
            all_cell_ids.append((neighbor_cells * strides).sum(dim=-1)[keep])
            all_center_ids.append(center_ids[:, None].expand_as(keep)[keep])
        cell_ids, center_ids = torch.cat(all_cell_ids), torch.cat(all_center_ids)

        # Occupied cells get rows 0 to n_occupied-1. Sort the pairs by row.
        occupied_cells, row = torch.unique(cell_ids, return_inverse=True)
        n_occupied = occupied_cells.numel()
        order = torch.argsort(row, stable=True)
        row, center_ids = row[order], center_ids[order]

        # Position of each pair inside its row = its index minus the index of the first pair of the row
        row_count = torch.bincount(row, minlength=n_occupied)
        width = max(1, int(row_count.max().item())) if n_occupied > 0 else 1
        row_start = torch.cumsum(row_count, 0) - row_count
        column = torch.arange(row.numel(), device=device) - row_start[row]

        neighbor_table = torch.full((n_occupied + 1, width), n_centers, dtype=torch.int32, device=device)
        neighbor_table[row, column] = center_ids.to(torch.int32)
        cell_to_row = torch.full((self.res ** dim,), n_occupied, dtype=torch.int32, device=device)
        cell_to_row[occupied_cells] = torch.arange(n_occupied, dtype=torch.int32, device=device)
        return neighbor_table, cell_to_row

    def _find_candidates(self, x):
        """Finds the centers whose kernel may be non-zero at x.

        Queries outside the domain use the closest boundary cell. This is exact since kernel centers are inside the domain.

        Args:
            x (torch.Tensor): (Q, dim) query points.

        Returns:
            torch.Tensor: (Q, width) indices of the candidate centers.
        """
        cell = torch.floor((x - self.domain_min) / self.cell_size).long()
        cell = torch.minimum(cell.clamp(min=0), self.max_cell_coords)
        cell_id = (cell * self.strides).sum(dim=-1)
        return self.neighbor_table[self.cell_to_row[cell_id].long()].long()

    def forward(self, x, tau: float = None):
        candidates = self._find_candidates(x) # (Q, width)
        dist2 = torch.sum((x[:, None, :] - self.centers[candidates]) ** 2, dim=-1)
        # clamp to 1 sets the kernel and its gradient to 0 outside of the support.
        # clamp to 1e-12 avoids the non differentiability of sqrt at 0
        r = torch.sqrt((dist2 / self.radius ** 2).clamp(min=1e-12, max=1.))
        phi = wendland_c2(r)
        if tau is not None:
            # soft normalization: partition of unity where many kernels overlap, smoothly goes to 0 elsewhere
            phi = phi / (phi.sum(dim=1, keepdim=True) + tau)
        return torch.sum(phi[..., None] * self.features[candidates], dim=1) # (Q, feature_size)



class MultiResRBFEncoding(ImplicitModel):
    """Multi-resolution encoding using radial basis functions (RBF).
    Each level is a set of Wendland kernels of the same radius, whose centers are placed on a regular grid. Each kernel carries a trainable feature vector.
    The radii of the levels decrease geometrically from `radius_max` to `radius_min`.

    At fine levels, the number of centers is capped by `2^log2_n_centers_per_level`, in which case only the centers closest to the geometry are kept.

    References:
        - [1] _DInf-Grid: A Neural Differential Equation Solver with Differentiable Feature Grids_, Kairanda, et al., 2026  
        - [2] _NeuRBF: A Neural Fields Representation with Adaptive Radial Basis Functions_, Chen et al., 2023  
    """

    def __init__(self,
        geometry: M.mesh.Mesh,
        domain: AABB,
        n_levels: int = 8,
        n_features_per_level: int = 2,
        log2_n_centers_per_level: int = 16,
        radius_max: float = 0.5,
        radius_min: float = 0.04,
        normalization_tau: float = None,
        init_scale: float = 1e-4,
        center_jitter_magnitude: float = 0.,
        target_mean_number_of_neighbors: int = 16
    ):
        """
        Args:
            geometry (M.mesh.Mesh): the geometry. Centers are placed close to it when the grid of a level has too many points.
            domain (AABB): domain covered by the centers, defined as an axis-aligned bounding box.
            n_levels (int, optional): number of levels. Defaults to 8.
            n_features_per_level (int, optional): number of features per level. Defaults to 2.
            log2_n_centers_per_level (int, optional): maximal number of centers of each level in log2 scale. Defaults to 16.
            radius_max (float, optional): radius of the kernels of the coarsest level. Defaults to 0.5.
            radius_min (float, optional): radius of the kernels of the finest level. Defaults to 0.04.
            normalization_tau (float, optional): if provided, the output of each level is normalized as sum(phi * w) / (sum(phi) + tau). Otherwise, the output is sum(phi * w). Defaults to None.
            init_scale (float, optional): features are initialized uniformly in [-init_scale, init_scale]. Defaults to 1e-4.
            center_jitter_magnitude (float, optional): random perturbation of the centers, as a fraction of a grid cell. Defaults to 0.
            target_mean_number_of_neighbors (int, optional): average number of kernels covering a point. Determines the grid spacing of each level from its radius. Defaults to 16.
        """
        super().__init__()
        self.input_dim = geometry.dim
        self.n_levels = n_levels
        self.n_features_per_level = n_features_per_level
        self.tau = None if normalization_tau is None else float(normalization_tau)

        levels = []
        print("[RBF Encoding] Initializing RBF centers...")
        for level_idx in range(n_levels):
            # radii follow a geometric progression from radius_max to radius_min
            t = level_idx / max(n_levels - 1, 1)
            radius = radius_max * (radius_min / radius_max) ** t
            level = _RBFLevel(
                geometry,
                domain,
                radius,
                log2_n_centers_per_level,
                n_features_per_level,
                target_mean_number_of_neighbors=target_mean_number_of_neighbors,
                feature_init_scale=init_scale,
                center_jitter_magnitude=center_jitter_magnitude
            )
            print(f"  level {level_idx}: radius {level.radius:.4f}, {level.centers.shape[0] - 1} centers, table width {level.neighbor_table.shape[1]}")
            levels.append(level)
        print("[RBF Encoding] ... Done.")
        self.levels = nn.ModuleList(levels)

    @property
    def output_dim(self):
        return self.n_levels * self.n_features_per_level

    def forward(self, x: torch.Tensor):
        return torch.cat([level(x, self.tau) for level in self.levels], dim=1)
