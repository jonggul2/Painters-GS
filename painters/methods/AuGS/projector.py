import numpy as np
from scipy.sparse import coo_array
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from sklearn.cluster import AgglomerativeClustering as _AgglomerativeClustering

from bases.AuGS.gaussian_2d_renderer.projector import GaussianProjector as _GaussianProjector
from painters.loader import with_globals


# The original's single linkage compares all pairs of points; its clusters are the connected parts of the pairs within the threshold.
class AgglomerativeClustering(_AgglomerativeClustering):
    def fit_predict(self, points):
        i, j = cKDTree(points).query_pairs(self.distance_threshold * (1 + 1e-9), output_type="ndarray").T
        x, y, z = (points[i] - points[j]).T
        near = np.sqrt(x * x + y * y + z * z) < self.distance_threshold
        graph = coo_array((near[near], (i[near], j[near])), shape=(len(points), len(points)))
        labels = connected_components(graph, directed=False)[1]
        size = np.bincount(labels)
        if np.count_nonzero(size == size.max()) > 1:  # the caller takes the first of the largest: only the original has that order
            return super().fit_predict(points)
        return labels


class GaussianProjector(_GaussianProjector):
    compute_rotation = with_globals(_GaussianProjector.compute_rotation, AgglomerativeClustering=AgglomerativeClustering)
