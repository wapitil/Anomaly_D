"""最近邻检索的可切换实现，供检索方案 A/B 对比使用。

生产链路仍然走 ``vision.learn.Nearest``（精确暴力检索）。这里提供同签名的
变体，让 ``tools/ab_knn.py`` 能在同一批 patch 上比较速度、分数偏移和阈值
翻转。所有实现都保持 ``search(queries) -> (distances, indices)`` 的约定。

为什么要做变体：640x360 输入下 patch 数量变为 4 倍、bank 体积变为 4 倍，
暴力检索的计算量是 16 倍，A55 扛不住。降维粗筛能把检索量压回可接受范围，
代价是候选可能漏掉真实最近邻，所以必须用 A/B 量出偏移量。
"""

import numpy as np

from vision.learn import EMBED_DIM, Nearest as BruteForceNearest

__all__ = [
    "BruteForceNearest",
    "PcaTwoStageNearest",
    "VARIANTS",
    "subsample_patches",
]


def subsample_patches(patches, stride, rows, columns):
    """按网格步长抽样 patch，保持行优先顺序。

    2x2 抽样把 query 数量降到 1/4。图像级分数取所有 patch 距离的最大值，
    粗抽样几乎不改变这个最大值，但异常定位的粒度会变粗——这是拿定位精度
    换检索时间，属于可以接受的交换。
    """
    if stride <= 1:
        return patches
    grid = patches.reshape(rows, columns, -1)
    picked = grid[::stride, ::stride]
    return np.ascontiguousarray(picked.reshape(-1, patches.shape[1]))


class PcaTwoStageNearest:
    """先用主成分子空间粗筛候选，再回全维算精确距离。

    两步都是矩阵乘，没有训练、没有随机性，因此同一份输入必然得到同一份
    输出。``coarse_dim`` 决定粗筛的可分性，``candidates`` 决定回捞的候选
    数量：候选越多越接近精确检索，也越慢。

    主成分用协方差特征分解求取（384x384），比对整个库做 SVD 便宜两个数量级，
    建库时在板端算一次即可。
    """

    def __init__(
        self,
        features,
        coarse_dim=48,
        candidates=256,
        bank_chunk=4096,
        query_chunk=128,
    ):
        features = np.asarray(features, dtype=np.float32)
        if features.ndim != 2 or features.shape[1] != EMBED_DIM:
            raise ValueError(f"features shape 不对: {features.shape}")

        self.features = np.ascontiguousarray(features)
        self.candidates = max(1, min(int(candidates), len(self.features)))
        self.bank_chunk = max(self.candidates, int(bank_chunk))
        self.query_chunk = max(1, int(query_chunk))
        coarse_dim = max(1, min(int(coarse_dim), EMBED_DIM))

        # 均值中心化后求协方差，取特征值最大的若干方向当粗筛子空间。
        self.mean = self.features.mean(axis=0).astype(np.float32)
        centered = self.features - self.mean
        covariance = centered.T @ centered / max(1, len(centered) - 1)
        values, vectors = np.linalg.eigh(covariance)
        order = np.argsort(values)[::-1][:coarse_dim]
        self.projection = np.ascontiguousarray(vectors[:, order].T)

        self.coarse_bank = np.ascontiguousarray(centered @ self.projection.T)
        self.coarse_norms = np.sum(self.coarse_bank * self.coarse_bank, axis=1)

    def search(self, queries):
        queries = np.ascontiguousarray(queries, dtype=np.float32)
        if not len(queries):
            raise RuntimeError("当前画面没有 patch")

        coarse_queries = np.ascontiguousarray(
            (queries - self.mean) @ self.projection.T
        )
        coarse_query_norms = np.sum(coarse_queries * coarse_queries, axis=1)[:, None]

        total = len(queries)
        best_index = np.empty((total, self.candidates), dtype=np.int32)

        # 第一段：粗筛。按 query 分块，逐块扫 bank 并用 argpartition 保留候选。
        for q_start in range(0, total, self.query_chunk):
            q_stop = min(q_start + self.query_chunk, total)
            block_queries = coarse_queries[q_start:q_stop]
            block_norms = coarse_query_norms[q_start:q_stop]
            width = q_stop - q_start

            running_distance = np.full(
                (width, self.candidates), np.inf, dtype=np.float32
            )
            running_index = np.full(
                (width, self.candidates), -1, dtype=np.int32
            )

            for b_start in range(0, len(self.coarse_bank), self.bank_chunk):
                b_stop = min(b_start + self.bank_chunk, len(self.coarse_bank))
                squared = (
                    block_norms
                    + self.coarse_norms[None, b_start:b_stop]
                    - 2.0 * (block_queries @ self.coarse_bank[b_start:b_stop].T)
                )
                np.maximum(squared, 0.0, out=squared)

                block_index = np.broadcast_to(
                    np.arange(b_start, b_stop, dtype=np.int32),
                    (width, b_stop - b_start),
                )
                merged_distance = np.concatenate([running_distance, squared], axis=1)
                merged_index = np.concatenate([running_index, block_index], axis=1)

                keep = np.argpartition(
                    merged_distance, self.candidates - 1, axis=1
                )[:, : self.candidates]
                running_distance = np.take_along_axis(
                    merged_distance, keep, axis=1
                )
                running_index = np.take_along_axis(merged_index, keep, axis=1)

            best_index[q_start:q_stop] = running_index

        # 第二段：精算。只在候选集合里算全维距离，取最小值。
        distances = np.empty(total, dtype=np.float32)
        indices = np.empty(total, dtype=np.int32)
        for q_start in range(0, total, self.query_chunk):
            q_stop = min(q_start + self.query_chunk, total)
            width = q_stop - q_start
            block_queries = queries[q_start:q_stop][:, None, :]
            block_index = best_index[q_start:q_stop]
            candidates = self.features[block_index]
            squared = np.sum((candidates - block_queries) ** 2, axis=2)

            winner = np.argmin(squared, axis=1)
            rows = np.arange(width)
            distances[q_start:q_stop] = np.sqrt(
                np.maximum(squared[rows, winner], 0.0)
            )
            indices[q_start:q_stop] = block_index[rows, winner]

        return distances, indices


VARIANTS = {
    "brute": BruteForceNearest,
    "pca": PcaTwoStageNearest,
}
