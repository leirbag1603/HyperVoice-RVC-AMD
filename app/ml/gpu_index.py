"""GPU-accelerated FAISS IVF-Flat / Flat index search in FP16 VRAM with safe CPU fallback."""

from __future__ import annotations

import logging
from pathlib import Path

import faiss
import numpy as np
import torch

logger = logging.getLogger(__name__)


class GPUIndexSearcher:
    """Loads a FAISS .index file into RTX VRAM (FP16) for <1 ms kNN retrieval."""

    def __init__(
        self,
        index_path: str | Path,
        device: torch.device,
        use_gpu: bool = True,
        k: int = 8,
    ) -> None:
        self.index_path = Path(index_path)
        self.device = device
        self.k = k
        self.enabled = False
        self.mode = "none"

        self.centroids: torch.Tensor | None = None
        self.centroid_norms: torch.Tensor | None = None
        self.all_vecs: torch.Tensor | None = None
        self.all_norms: torch.Tensor | None = None
        self.vecs_pad: torch.Tensor | None = None
        self.norms_pad: torch.Tensor | None = None
        self.ntotal: int = 0
        self.max_list_len: int = 0
        self.starts_gpu: torch.Tensor | None = None
        self.lengths_gpu: torch.Tensor | None = None
        self.offs_gpu: torch.Tensor | None = None
        self.list_starts: list[int] = []
        self.list_lengths: list[int] = []
        self.cpu_index: faiss.Index | None = None

        raw = np.fromfile(str(self.index_path), dtype=np.uint8)
        index = faiss.deserialize_index(raw)
        if index.ntotal == 0:
            logger.info("FAISS index %s is empty (ntotal=0), skipping.", self.index_path.name)
            return

        if use_gpu and device.type == "cuda":
            if self._try_load_ivf_flat_gpu(index) or self._try_load_flat_gpu(index):
                self.enabled = True
                return

        faiss.omp_set_num_threads(4)
        try:
            index.make_direct_map()
        except Exception:
            pass
        self.cpu_index = index
        self.mode = "cpu_faiss"
        self.enabled = True
        logger.info("Loaded index %s on CPU FAISS (%d vectors).", self.index_path.name, index.ntotal)

    def _try_load_ivf_flat_gpu(self, index: faiss.Index) -> bool:
        try:
            ivf = faiss.downcast_index(faiss.extract_index_ivf(index))
        except RuntimeError:
            return False

        if not isinstance(ivf, faiss.IndexIVFFlat):
            return False

        invlists = ivf.invlists
        nlist = int(ivf.nlist)
        d = int(ivf.d)
        ntotal = int(ivf.ntotal)
        quantizer = faiss.downcast_index(ivf.quantizer)
        centroids_np = quantizer.reconstruct_n(0, nlist)

        # Extract all inverted list vectors into one contiguous CPU buffer first, then move to VRAM once.
        vecs_np = np.empty((ntotal, d), dtype=np.float16)
        starts = [0] * nlist
        lengths = [0] * nlist
        cursor = 0
        for lid in range(nlist):
            sz = int(invlists.list_size(lid))
            starts[lid] = cursor
            lengths[lid] = sz
            if sz > 0:
                codes_ptr = invlists.get_codes(lid)
                arr = faiss.rev_swig_ptr(codes_ptr, sz * d * 4).view(np.float32).reshape(sz, d)
                vecs_np[cursor : cursor + sz] = arr.astype(np.float16)
                invlists.release_codes(lid, codes_ptr)
                cursor += sz

        vecs_np = vecs_np[:cursor]
        self.ntotal = cursor
        self.centroids = torch.from_numpy(centroids_np).to(device=self.device, dtype=torch.float16)
        self.centroid_norms = torch.sum(self.centroids.float() ** 2, dim=1)
        self.all_vecs = torch.from_numpy(vecs_np).to(device=self.device, dtype=torch.float16)
        self.all_norms = torch.sum(self.all_vecs.float() ** 2, dim=1)
        self.vecs_pad = torch.cat(
            (self.all_vecs, torch.zeros(1, d, device=self.device, dtype=torch.float16)), dim=0
        )
        self.norms_pad = torch.cat(
            (self.all_norms, torch.tensor([1e9], device=self.device, dtype=torch.float32)), dim=0
        )
        self.list_starts = starts
        self.list_lengths = lengths
        self.max_list_len = max(lengths) if lengths else 0
        self.starts_gpu = torch.tensor(starts, device=self.device, dtype=torch.long)
        self.lengths_gpu = torch.tensor(lengths, device=self.device, dtype=torch.long)
        self.offs_gpu = torch.arange(max(1, self.max_list_len), device=self.device, dtype=torch.long).unsqueeze(0)
        self.mode = "gpu_ivf_flat"
        logger.info(
            "Loaded IVF-Flat index %s into GPU FP16 VRAM (%d vectors, %d lists, max_list=%d).",
            self.index_path.name,
            cursor,
            nlist,
            self.max_list_len,
        )
        return True

    def _try_load_flat_gpu(self, index: faiss.Index) -> bool:
        base_idx = faiss.downcast_index(index)
        if not isinstance(base_idx, faiss.IndexFlat):
            return False
        ntotal = int(base_idx.ntotal)
        d = int(base_idx.d)
        vecs_np = base_idx.reconstruct_n(0, ntotal).reshape(ntotal, d).astype(np.float16)
        self.all_vecs = torch.from_numpy(vecs_np).to(device=self.device, dtype=torch.float16)
        self.all_norms = torch.sum(self.all_vecs.float() ** 2, dim=1)
        self.mode = "gpu_flat"
        logger.info("Loaded Flat index %s into GPU FP16 VRAM (%d vectors).", self.index_path.name, ntotal)
        return True

    @torch.inference_mode()
    def search_and_blend(self, feats: torch.Tensor, index_ratio: float) -> torch.Tensor:
        """Blend HuBERT features (1, T, D) with retrieved index vectors on GPU."""
        if not self.enabled or index_ratio <= 0.0:
            return feats

        ratio = float(min(max(index_ratio, 0.0), 1.0))
        orig_dtype = feats.dtype
        q = feats.squeeze(0)  # (T, D)

        if self.mode == "gpu_ivf_flat":
            retrieved = self._search_ivf_gpu(q)
        elif self.mode == "gpu_flat":
            retrieved = self._search_flat_gpu(q)
        else:
            retrieved = self._search_cpu(q)

        return (feats.float() * (1.0 - ratio) + retrieved.unsqueeze(0).float() * ratio).to(orig_dtype)

    def _search_flat_gpu(self, q: torch.Tensor) -> torch.Tensor:
        assert self.all_vecs is not None and self.all_norms is not None
        q_fp16 = q.to(torch.float16)
        q_norm = torch.sum(q.float() ** 2, dim=1, keepdim=True)
        dists = q_norm + self.all_norms.unsqueeze(0) - 2.0 * torch.matmul(q_fp16, self.all_vecs.t()).float()
        dists = torch.clamp(dists, min=1e-6)
        k_use = min(self.k, self.all_vecs.shape[0])
        top_d, top_idx = torch.topk(dists, k=k_use, dim=1, largest=False)
        weights = 1.0 / (top_d ** 2 + 1e-6)
        weights = weights / torch.sum(weights, dim=1, keepdim=True)
        gathered = self.all_vecs[top_idx].float()  # (T, k, D)
        return torch.sum(gathered * weights.unsqueeze(-1), dim=1)

    def _search_ivf_gpu(self, q: torch.Tensor) -> torch.Tensor:
        if self.max_list_len > 1024:
            return self._search_flat_gpu(q)

        assert (
            self.centroids is not None
            and self.centroid_norms is not None
            and self.vecs_pad is not None
            and self.norms_pad is not None
            and self.starts_gpu is not None
            and self.lengths_gpu is not None
            and self.offs_gpu is not None
        )
        q_fp16 = q.to(torch.float16)
        q_norm = torch.sum(q.float() ** 2, dim=1, keepdim=True)
        c_dists = q_norm + self.centroid_norms.unsqueeze(0) - 2.0 * torch.matmul(q_fp16, self.centroids.t()).float()
        lids = torch.argmin(c_dists, dim=1)  # (T,)

        s = self.starts_gpu[lids].unsqueeze(1)
        l = self.lengths_gpu[lids].unsqueeze(1)
        valid = self.offs_gpu < l
        gather_idx = torch.where(valid, s + self.offs_gpu, self.ntotal)

        cand = self.vecs_pad[gather_idx]
        cnorm = self.norms_pad[gather_idx]
        dots = torch.bmm(q_fp16.unsqueeze(1), cand.transpose(1, 2)).squeeze(1).float()
        dists = torch.where(valid, torch.clamp(q_norm + cnorm - 2.0 * dots, min=1e-6), 1e9)

        k_use = min(self.k, self.max_list_len)
        top_d, top_i = torch.topk(dists, k=k_use, dim=1, largest=False)
        # Mask out sentinel matches in case a cluster had fewer than k_use vectors
        valid_top = top_d < 1e8
        weights = torch.where(valid_top, 1.0 / (top_d ** 2 + 1e-6), 0.0)
        weight_sum = torch.sum(weights, dim=1, keepdim=True)
        weights = torch.where(weight_sum > 0.0, weights / torch.clamp(weight_sum, min=1e-9), 0.0)

        best_idx = torch.gather(gather_idx, 1, top_i)
        retrieved = torch.sum(self.vecs_pad[best_idx].float() * weights.unsqueeze(-1), dim=1)
        non_empty = (l.squeeze(1) > 0).unsqueeze(-1)
        return torch.where(non_empty, retrieved, q.float())

    def _search_cpu(self, q: torch.Tensor) -> torch.Tensor:
        assert self.cpu_index is not None
        q_np = np.ascontiguousarray(q.detach().float().cpu().numpy())
        score, ix = self.cpu_index.search(q_np, self.k)
        valid = ix >= 0
        # Fallback to query if any index is missing
        reconstructed = np.zeros((q_np.shape[0], self.k, q_np.shape[1]), dtype=np.float32)
        for i in range(q_np.shape[0]):
            for j in range(self.k):
                if valid[i, j]:
                    reconstructed[i, j] = self.cpu_index.reconstruct(int(ix[i, j]))
                else:
                    reconstructed[i, j] = q_np[i]
        # Compute IDW weights in float64 strictly over valid indices (avoids float32 FLT_MAX**2 overflow -> NaN)
        safe_score = np.where(valid, np.maximum(score.astype(np.float64), 1e-6), 1.0)
        weights = np.where(valid, 1.0 / (safe_score ** 2), 0.0)
        w_sum = np.sum(weights, axis=1, keepdims=True)
        has_match = w_sum > 0.0
        weights = np.where(has_match, weights / np.where(has_match, w_sum, 1.0), 0.0)
        blended = np.sum(reconstructed * weights[:, :, None], axis=1)
        blended = np.where(has_match, blended, q_np).astype(np.float32)
        return torch.from_numpy(blended).to(q.device, dtype=torch.float32)
