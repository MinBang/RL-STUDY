"""비슷한 기억 찾기: 무작위 투영과 k-최근접 이웃."""
import numpy as np


def random_projection_matrix(input_dim, output_dim=64, seed=0):
    """φ(x) = A x 의 A. 성분은 표준정규분포 N(0, 1)에서 뽑는다(MFEC 논문 3절)."""
    return np.random.default_rng(seed).standard_normal((output_dim, input_dim)).astype(np.float32)


def project(A, x):
    return A @ np.asarray(x, np.float32).ravel()


def knn_indices(keys, query, k):
    """keys (n, d)에서 query (d,)와 유클리드 거리가 가장 가까운 k개의 번호."""
    d2 = ((keys - query) ** 2).sum(1)
    k = min(k, len(keys))
    idx = np.argpartition(d2, k - 1)[:k]
    return idx[np.argsort(d2[idx])]


def knn_estimate(keys, values, query, k=11):
    """처음 보는 상태의 값을 가장 가까운 k개 기억의 값의 평균으로 어림한다(MFEC 논문 식 2)."""
    return float(np.mean(values[knn_indices(keys, query, k)]))
