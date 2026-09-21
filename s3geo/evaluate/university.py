import torch
import numpy as np
from tqdm import tqdm
import gc
from ..trainer import predict


def evaluate(
    config,
    model,
    query_loader,
    gallery_loader,
    ranks=[1, 5, 10],
    step_size=1000,
    cleanup=True,
):
    """
    Evaluate retrieval performance on University-1652.

    Args:
        config:         Configuration object.
        model:          Student model (DINOv2 / DINOv3).
        query_loader:   DataLoader for query images.
        gallery_loader: DataLoader for gallery images.
        ranks:          List of k values for Recall@k.
        step_size:      Unused (kept for API compatibility).
        cleanup:        Free GPU memory after evaluation.

    Returns:
        Recall@1 (float, 0-1 scale).
    """

    print("Extract Features:")
    img_features_query,   ids_query   = predict(config, model, query_loader)
    img_features_gallery, ids_gallery = predict(config, model, gallery_loader)

    gl = ids_gallery.cpu().numpy()
    ql = ids_query.cpu().numpy()

    print("Compute Similarity Matrix:")
    score_matrix = img_features_query @ img_features_gallery.T  # [N_q, N_g]

    print("Compute Scores:")
    CMC = torch.IntTensor(len(ids_gallery)).zero_()
    ap  = 0.0

    for i in tqdm(range(len(ids_query))):
        ap_tmp, CMC_tmp = eval_query_from_score(score_matrix[i], ql[i], gl)
        if CMC_tmp[0] == -1:
            continue
        CMC = CMC + CMC_tmp
        ap  += ap_tmp

    AP  = ap / len(ids_query) * 100
    CMC = CMC.float() / len(ids_query)

    # Top-1% recall
    top1 = round(len(ids_gallery) * 0.01)

    string = []
    for i in ranks:
        string.append('Recall@{}: {:.4f}'.format(i, CMC[i - 1] * 100))
    string.append('Recall@top1: {:.4f}'.format(CMC[top1] * 100))
    string.append('AP: {:.4f}'.format(AP))
    print(' - '.join(string))

    if cleanup:
        del img_features_query, ids_query, img_features_gallery, ids_gallery
        gc.collect()

    return CMC[0].item()


# ---------------------------------------------------------------------------
# Helper: per-query evaluation from a pre-computed score vector
# ---------------------------------------------------------------------------

def eval_query_from_score(score_vec: torch.Tensor, ql: int, gl: np.ndarray):
    """
    Evaluate a single query given a pre-computed score vector.

    Args:
        score_vec: [N_g] similarity scores (higher = better).
        ql:        Query label (int).
        gl:        Gallery labels [N_g] numpy array.

    Returns:
        (ap, cmc) same format as the original eval_query().
    """
    score = score_vec.cpu().numpy() if isinstance(score_vec, torch.Tensor) else score_vec

    index = np.argsort(score)[::-1]

    good_index = np.argwhere(gl == ql)
    junk_index = np.argwhere(gl == -1)

    return compute_mAP(index, good_index, junk_index)


# ---------------------------------------------------------------------------
# Keep legacy helper for backward compatibility
# ---------------------------------------------------------------------------

def eval_query(qf, ql, gf, gl):
    score = gf @ qf.unsqueeze(-1)
    score = score.squeeze().cpu().numpy()
    index = np.argsort(score)[::-1]
    query_index = np.argwhere(gl == ql)
    good_index  = query_index
    junk_index  = np.argwhere(gl == -1)
    return compute_mAP(index, good_index, junk_index)


def compute_mAP(index, good_index, junk_index):
    ap  = 0
    cmc = torch.IntTensor(len(index)).zero_()
    if good_index.size == 0:
        cmc[0] = -1
        return ap, cmc

    mask  = np.in1d(index, junk_index, invert=True)
    index = index[mask]

    ngood     = len(good_index)
    mask      = np.in1d(index, good_index)
    rows_good = np.argwhere(mask == True).flatten()

    cmc[rows_good[0]:] = 1
    for i in range(ngood):
        d_recall  = 1.0 / ngood
        precision = (i + 1) * 1.0 / (rows_good[i] + 1)
        old_precision = i * 1.0 / rows_good[i] if rows_good[i] != 0 else 1.0
        ap += d_recall * (old_precision + precision) / 2

    return ap, cmc
