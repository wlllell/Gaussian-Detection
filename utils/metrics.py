import numpy as np
import torch
from scipy.spatial.distance import cdist

def filter_preds_by_roi(cur_pred_pts, cur_pred_cls, cur_pred_scores, roi_mask):
    if len(cur_pred_pts) == 0:
        return cur_pred_pts, cur_pred_cls, cur_pred_scores
        
    if isinstance(roi_mask, torch.Tensor):
        roi_mask = roi_mask.cpu().numpy()
    
    H_roi, W_roi = roi_mask.shape
    pts_x = np.clip(cur_pred_pts[:, 0].astype(int), 0, W_roi - 1)
    pts_y = np.clip(cur_pred_pts[:, 1].astype(int), 0, H_roi - 1)
    
    inside_roi = roi_mask[pts_y, pts_x].astype(bool)
    
    return cur_pred_pts[inside_roi], cur_pred_cls[inside_roi], cur_pred_scores[inside_roi]

def get_tp_fp_for_image(pred_pts, pred_scores, gt_pts, distance_thresh_px):

    if len(pred_pts) == 0: 
        return []
    if len(gt_pts) == 0: 
        return [(score, False) for score in pred_scores]
    

    sort_idx = np.argsort(pred_scores)[::-1]
    pred_pts = pred_pts[sort_idx]
    pred_scores = pred_scores[sort_idx]
    
    results = []

    gt_matched = np.zeros(len(gt_pts), dtype=bool)
    
    dist_matrix = cdist(pred_pts, gt_pts)

    for i in range(len(pred_pts)):
        valid_dists = dist_matrix[i]

        valid_mask = (valid_dists <= distance_thresh_px) & (~gt_matched)
        
        if valid_mask.any():

            best_gt_idx = np.where(valid_mask)[0][np.argmin(valid_dists[valid_mask])]
            gt_matched[best_gt_idx] = True
            results.append((pred_scores[i], True))
        else:

            results.append((pred_scores[i], False))
            
    return results

def compute_pr_at_threshold(preds_list, total_gt, threshold):
    filtered = [p for p in preds_list if p[0] >= threshold]
    tp = sum([1 for p in filtered if p[1]])
    fp = len(filtered) - tp
    precision = tp / (tp + fp + 1e-6)
    recall = tp / total_gt if total_gt > 0 else 0.0
    return precision, recall

def compute_froc_score(fp_per_mm2_array, sens_array, target_fpis):
    if len(fp_per_mm2_array) == 0: return 0.0, []
    scores = []
    for t_fpi in target_fpis:
        valid_idx = np.where(fp_per_mm2_array <= t_fpi)[0]
        if len(valid_idx) > 0: 
            scores.append(sens_array[valid_idx[-1]])
        else: 
            scores.append(0.0) 
    return np.mean(scores), scores