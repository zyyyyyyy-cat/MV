from collections import defaultdict

import numpy as np
import torch

DISTMAT_Q_CHUNK = 4000


def iter_euclidean_distance_chunks(qf, gf, q_chunk_size=DISTMAT_Q_CHUNK):
    num_q = qf.shape[0]
    gf_t = gf.t().contiguous()
    gf_sq = torch.pow(gf, 2).sum(dim=1, keepdim=True).t()

    for start in range(0, num_q, q_chunk_size):
        end = min(start + q_chunk_size, num_q)
        q_chunk = qf[start:end]
        dist_chunk = torch.pow(q_chunk, 2).sum(dim=1, keepdim=True) + gf_sq
        dist_chunk.addmm_(q_chunk, gf_t, beta=1, alpha=-2)
        yield dist_chunk.cpu()


def compute_indices_chunked(qf, gf, q_chunk_size=DISTMAT_Q_CHUNK):
    """Gallery indices of every query sorted by ascending Euclidean distance."""
    indices_chunks = []
    for dist_chunk in iter_euclidean_distance_chunks(qf, gf, q_chunk_size=q_chunk_size):
        idx_chunk = torch.argsort(dist_chunk, dim=1)
        indices_chunks.append(idx_chunk.numpy().astype(np.int32))
        del dist_chunk

    if not indices_chunks:
        return np.empty((0, gf.shape[0]), dtype=np.int32)
    return np.concatenate(indices_chunks, axis=0)


def eval_func(indices, q_pids, g_pids, q_camids, g_camids, max_rank=50):
    """CMC, mAP and mINP over the full ranking.

    Gallery images taken by the query's camera are discarded (SYSU-MM01 rule,
    as used by WHU-MARS). Queries without a valid match are skipped.
    mINP (Ye et al., TPAMI 2021) averages num_rel / rank of the hardest match.
    """
    num_q, num_g = indices.shape
    if num_g < max_rank:
        max_rank = num_g
        print("Note: number of gallery samples is quite small, got {}".format(num_g))
    matches = (g_pids[indices] == q_pids[:, np.newaxis]).astype(np.int32)

    all_cmc = []
    all_AP = []
    all_INP = []
    num_valid_q = 0.  # number of valid query
    for q_idx in range(num_q):
        q_camid = q_camids[q_idx]

        order = indices[q_idx]
        remove = g_camids[order] == q_camid
        keep = np.invert(remove)

        # binary vector, positions with value 1 are correct matches
        orig_cmc = matches[q_idx][keep]
        if not np.any(orig_cmc):
            # this condition is true when query identity does not appear in gallery
            continue

        cmc = orig_cmc.cumsum()

        # at the position of the last true match the cumsum equals num_rel
        last_hit = int(np.max(np.where(orig_cmc == 1)))
        all_INP.append(cmc[last_hit] / (last_hit + 1.0))

        cmc[cmc > 1] = 1

        cmc = cmc[:max_rank]
        if cmc.shape[0] < max_rank:
            # fewer than max_rank gallery images left after removing the query camera
            cmc = np.pad(cmc, (0, max_rank - cmc.shape[0]), mode='edge')
        all_cmc.append(cmc)
        num_valid_q += 1.

        # average precision
        num_rel = orig_cmc.sum()
        tmp_cmc = orig_cmc.cumsum()
        y = np.arange(1, tmp_cmc.shape[0] + 1) * 1.0
        tmp_cmc = tmp_cmc / y
        tmp_cmc = np.asarray(tmp_cmc) * orig_cmc
        AP = tmp_cmc.sum() / num_rel
        all_AP.append(AP)

    assert num_valid_q > 0, "Error: all query identities do not appear in gallery"

    all_cmc = np.asarray(all_cmc).astype(np.float32)
    all_cmc = all_cmc.sum(0) / num_valid_q
    mAP = np.mean(all_AP)
    mINP = np.mean(all_INP)

    return all_cmc, mAP, mINP


def cmc_at(cmc, rank):
    """CMC at 1-based `rank`, or the last entry when the curve is shorter."""
    if cmc is None or len(cmc) == 0:
        return float('nan')
    return float(cmc[min(rank, len(cmc)) - 1])


class R1_mAP_eval:
    """Any-to-any evaluation: the queries of all modalities are matched against
    the union of all gallery images. Also reports every query/gallery modality
    pair and every aerial/ground view pair on the same features."""

    def __init__(self, max_rank=50, logger=None, aerial_cams=(), modality_names=None):
        self.max_rank = max_rank
        self.logger = logger
        self.aerial_cams = tuple(int(c) for c in aerial_cams)
        self.modality_names = list(modality_names) if modality_names else None
        self.reset()

    def reset(self):
        self.feats = defaultdict(list)
        self.pids = defaultdict(list)
        self.camids = defaultdict(list)
        self.modids = defaultdict(list)
        self.query_nums = {}

        self.qf, self.gf = [], []
        self.q_pids, self.q_camids, self.q_mids = [], [], []
        self.g_pids, self.g_camids, self.g_mids = [], [], []

    def update(self, output, mode: int):
        feat, pid, camid, modid = output
        self.feats[mode].append(feat.cpu())
        self.pids[mode].extend(np.asarray(pid))
        self.camids[mode].extend(np.asarray(camid))
        self.modids[mode].extend(np.asarray(modid))

    def set_query_num(self, mode: int, num_query: int):
        self.query_nums[mode] = num_query

    def split_all(self):
        """Split the features of every modality into query and gallery."""
        for mode, num_query in self.query_nums.items():
            if not self.feats[mode]:
                continue
            feats_all = torch.cat(self.feats[mode], dim=0)
            self.qf.append(feats_all[:num_query])
            self.gf.append(feats_all[num_query:])

            self.q_pids.extend(self.pids[mode][:num_query])
            self.q_camids.extend(self.camids[mode][:num_query])
            self.q_mids.extend(self.modids[mode][:num_query])

            self.g_pids.extend(self.pids[mode][num_query:])
            self.g_camids.extend(self.camids[mode][num_query:])
            self.g_mids.extend(self.modids[mode][num_query:])

            self.feats[mode].clear()
            self.pids[mode].clear()
            self.camids[mode].clear()
            self.modids[mode].clear()

    def _log(self, msg):
        if self.logger:
            self.logger.info(msg)

    def _modality_name(self, modid):
        # modality ids are 1-based positions in DATASETS.MODALITIES
        if self.modality_names and 1 <= int(modid) <= len(self.modality_names):
            return self.modality_names[int(modid) - 1]
        return str(modid)

    def compute(self):
        qf = torch.cat(self.qf, dim=0)
        gf = torch.cat(self.gf, dim=0)
        q_pids, q_camids, q_mids = map(np.asarray, (self.q_pids, self.q_camids, self.q_mids))
        g_pids, g_camids, g_mids = map(np.asarray, (self.g_pids, self.g_camids, self.g_mids))
        self._log('=> query {} images, gallery {} images; features are L2-normalized'.format(
            qf.shape[0], gf.shape[0]))

        qf = torch.nn.functional.normalize(qf, dim=1, p=2)
        gf = torch.nn.functional.normalize(gf, dim=1, p=2)

        indices = compute_indices_chunked(qf, gf, q_chunk_size=DISTMAT_Q_CHUNK)
        cmc, mAP, mINP = eval_func(indices, q_pids, g_pids, q_camids, g_camids)

        def pair_eval(q_sel, g_sel):
            """Evaluation restricted to a (query subset, gallery subset) pair."""
            if q_sel.size == 0 or g_sel.size == 0:
                return None, None, None
            idx = compute_indices_chunked(
                qf.index_select(0, torch.from_numpy(q_sel).long()),
                gf.index_select(0, torch.from_numpy(g_sel).long()),
                q_chunk_size=DISTMAT_Q_CHUNK)
            try:
                return eval_func(idx, q_pids[q_sel], g_pids[g_sel],
                                 q_camids[q_sel], g_camids[g_sel], max_rank=self.max_rank)
            except AssertionError:
                # no query identity of the subset appears in the gallery subset
                return None, None, None

        # aerial/ground view pairs (AG-ReID)
        if len(self.aerial_cams) and q_camids.size > 0:
            aerial = np.asarray(sorted(self.aerial_cams))
            q_view = np.isin(q_camids, aerial)  # True = aerial
            g_view = np.isin(g_camids, aerial)
            names = {True: 'A', False: 'G'}
            for qa in (True, False):
                for ga in (True, False):
                    c, m, i = pair_eval(np.where(q_view == qa)[0], np.where(g_view == ga)[0])
                    if m is None:
                        self._log('  View (Q:%s, G:%s) -> empty or no valid query' % (names[qa], names[ga]))
                        continue
                    self._log('  View (Q:%s, G:%s) -> mAP: %.2f%%, Rank-1: %.2f%%, Rank-5: %.2f%%, '
                              'Rank-10: %.2f%%, mINP: %.2f%%'
                              % (names[qa], names[ga], m * 100, c[0] * 100,
                                 cmc_at(c, 5) * 100, cmc_at(c, 10) * 100, i * 100))

        # query/gallery modality pairs (VI-ReID and the 3x3 modality matrix)
        if q_mids.size > 0 and g_mids.size > 0:
            for q_mod in sorted(np.unique(q_mids)):
                for g_mod in sorted(np.unique(g_mids)):
                    c, m, i = pair_eval(np.where(q_mids == q_mod)[0], np.where(g_mids == g_mod)[0])
                    qn, gn = self._modality_name(q_mod), self._modality_name(g_mod)
                    if m is None:
                        self._log('  Pair (Q:%s, G:%s) -> empty or no valid query' % (qn, gn))
                        continue
                    self._log('  Pair (Q:%s, G:%s) -> mAP: %.2f%%, Rank-1: %.2f%%, Rank-5: %.2f%%, '
                              'Rank-10: %.2f%%, mINP: %.2f%%'
                              % (qn, gn, m * 100, c[0] * 100, cmc_at(c, 5) * 100,
                                 cmc_at(c, 10) * 100, i * 100))

        self.reset()
        return cmc, mAP, mINP
