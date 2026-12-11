import os
import json
import torch
import torch.nn.functional as F
import torch.multiprocessing as mp
mp.set_sharing_strategy('file_system')
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
import zarr
import argparse
from collections import defaultdict
from scipy.spatial import cKDTree

from dataset import MonkeyZarrDataset, monkey_collate_fn
from models.gs_extractor import SplatterViT, Gaussian2DRenderer
from models.uni_extractor import UNIExtractor
from models.gaussian_detr import GaussianDETR
from utils.metrics import filter_preds_by_roi, compute_pr_at_threshold, compute_froc_score


def multi_class_point_nms(pts_dict, scores_dict, radius_dict):

    all_pts, all_scores, all_labels, all_radii = [], [], [], []
    
    for cls_idx, cls_name in enumerate(['lym', 'mon']):
        pts = pts_dict[cls_name]
        scores = scores_dict[cls_name]
        if len(pts) > 0:
            all_pts.append(pts)
            all_scores.append(scores)
            all_labels.append(np.full(len(pts), cls_idx))
            all_radii.append(np.full(len(pts), radius_dict[cls_name]))
            
    if len(all_pts) == 0:
        empty_pts, empty_scores = np.empty((0, 2)), np.empty(0)
        return {'lym': {'pts': empty_pts, 'scores': empty_scores}, 
                'mon': {'pts': empty_pts, 'scores': empty_scores}, 
                'inf': {'pts': empty_pts, 'scores': empty_scores}}
                
    all_pts = np.vstack(all_pts)
    all_scores = np.concatenate(all_scores)
    all_labels = np.concatenate(all_labels)
    all_radii = np.concatenate(all_radii)
    
    sort_idx = np.argsort(all_scores)[::-1]
    all_pts = all_pts[sort_idx]
    all_scores = all_scores[sort_idx]
    all_labels = all_labels[sort_idx]
    all_radii = all_radii[sort_idx]
    
    keep_mask = np.ones(len(all_pts), dtype=bool)
    tree = cKDTree(all_pts)
    
    for i in range(len(all_pts)):
        if not keep_mask[i]: 
            continue 
            
        current_radius = all_radii[i]
        neighbors = tree.query_ball_point(all_pts[i], current_radius)
        
        for neighbor_idx in neighbors:
            if neighbor_idx > i: 
                keep_mask[neighbor_idx] = False
                
    keep_pts = all_pts[keep_mask]
    keep_scores = all_scores[keep_mask]
    keep_labels = all_labels[keep_mask]
    
    res = {}
    lym_mask = keep_labels == 0
    res['lym'] = {'pts': keep_pts[lym_mask], 'scores': keep_scores[lym_mask]}
    
    mon_mask = keep_labels == 1
    res['mon'] = {'pts': keep_pts[mon_mask], 'scores': keep_scores[mon_mask]}
    
    res['inf'] = {'pts': keep_pts, 'scores': keep_scores}
    return res

def apply_wsi_nms(wsi_raw_preds, nms_radius_dict, eval_cases):

    wsi_nms_preds = defaultdict(dict)
    for case_name in eval_cases:
        pts_dict = {
            'lym': np.array(wsi_raw_preds[case_name]['lym']['pts']) if len(wsi_raw_preds[case_name]['lym']['pts']) > 0 else np.empty((0, 2)),
            'mon': np.array(wsi_raw_preds[case_name]['mon']['pts']) if len(wsi_raw_preds[case_name]['mon']['pts']) > 0 else np.empty((0, 2))
        }
        scores_dict = {
            'lym': np.array(wsi_raw_preds[case_name]['lym']['scores']),
            'mon': np.array(wsi_raw_preds[case_name]['mon']['scores'])
        }
        wsi_nms_preds[case_name] = multi_class_point_nms(pts_dict, scores_dict, nms_radius_dict)
    return wsi_nms_preds



def perform_wsi_matching(pred_dict, gt_pts, distance_thresh_px):

    pred_pts = pred_dict['pts']
    pred_scores = pred_dict['scores']
    matched_results = []
    
    if len(pred_pts) == 0: 
        return matched_results
    if len(gt_pts) == 0: 
        return [{'pred': pt, 'gt': None, 'score': score, 'is_tp': False} for pt, score in zip(pred_pts, pred_scores)]
    
    sort_idx = np.argsort(pred_scores)[::-1]
    pred_pts = pred_pts[sort_idx]
    pred_scores = pred_scores[sort_idx]
    
    gt_matched = np.zeros(len(gt_pts), dtype=bool)
    gt_tree = cKDTree(gt_pts)
    
    for i in range(len(pred_pts)):
        candidate_idxs = gt_tree.query_ball_point(pred_pts[i], distance_thresh_px)
        valid_idxs = [idx for idx in candidate_idxs if not gt_matched[idx]]
        
        if len(valid_idxs) > 0:
            if len(valid_idxs) == 1:
                best_gt_idx = valid_idxs[0]
            else:
                dists = np.linalg.norm(gt_pts[valid_idxs] - pred_pts[i], axis=1)
                best_gt_idx = valid_idxs[np.argmin(dists)]
                
            gt_matched[best_gt_idx] = True
            matched_results.append({'pred': pred_pts[i], 'gt': gt_pts[best_gt_idx], 'score': pred_scores[i], 'is_tp': True})
        else:
            matched_results.append({'pred': pred_pts[i], 'gt': None, 'score': pred_scores[i], 'is_tp': False})
            
    return matched_results

def evaluate_wsi_matching(wsi_nms_preds, zarr_dir, eval_cases, match_dist_dict):

    global_match_dict = defaultdict(dict)
    wsi_gts = defaultdict(dict)
    stats_info = {
        'lym': {'name': 'Lymphocytes', 'total_gt': 0, 'color': 'blue'},
        'mon': {'name': 'Monocytes', 'total_gt': 0, 'color': 'red'},
        'inf': {'name': 'Inflammatory Cells', 'total_gt': 0, 'color': 'green'}
    }
    total_area_mm2 = 0.0

    for case_name in eval_cases:
        root = zarr.open_group(os.path.join(zarr_dir, case_name), mode='r')
        
 
        num_rois = root.attrs.get('num_rois', 0)
        for i in range(num_rois):
            total_area_mm2 += root[f'roi_{i}'].attrs.get('roi_area_mm2', 0.0)
        
       
        gt_lym = root['global_lym_pts'][:]
        gt_mon = root['global_mon_pts'][:]
        gt_inf = np.concatenate([gt_lym, gt_mon], axis=0) if (len(gt_lym)>0 and len(gt_mon)>0) else (gt_lym if len(gt_lym)>0 else gt_mon)
        
        wsi_gts[case_name] = {'lym': gt_lym, 'mon': gt_mon, 'inf': gt_inf}
        
        stats_info['lym']['total_gt'] += len(gt_lym)
        stats_info['mon']['total_gt'] += len(gt_mon)
        stats_info['inf']['total_gt'] += len(gt_inf)


        global_match_dict[case_name]['lym'] = perform_wsi_matching(wsi_nms_preds[case_name]['lym'], gt_lym, match_dist_dict['lym'])
        global_match_dict[case_name]['mon'] = perform_wsi_matching(wsi_nms_preds[case_name]['mon'], gt_mon, match_dist_dict['mon'])
        global_match_dict[case_name]['inf'] = perform_wsi_matching(wsi_nms_preds[case_name]['inf'], gt_inf, match_dist_dict['inf'])

    return global_match_dict, wsi_gts, stats_info, total_area_mm2

def plot_and_compute_metrics(global_match_dict, stats_info, total_area_mm2, target_fpis, output_dir):
    results_dict = {}
    plt.figure(figsize=(10, 7))
    
    for cid in ['lym', 'mon', 'inf']:
        name = stats_info[cid]['name']
        total_gt = stats_info[cid]['total_gt']
        color = stats_info[cid]['color']
        
        all_preds = []
        for case in global_match_dict.keys():
            all_preds.extend([(p['score'], p['is_tp']) for p in global_match_dict[case][cid]])
            
        preds = sorted(all_preds, key=lambda x: x[0], reverse=True)
        
        p_04, r_04 = compute_pr_at_threshold(preds, total_gt, 0.4)
        p_09, r_09 = compute_pr_at_threshold(preds, total_gt, 0.9)
        f1_04 = 2 * (p_04 * r_04) / (p_04 + r_04) if (p_04 + r_04) > 0 else 0.0
        f1_09 = 2 * (p_09 * r_09) / (p_09 + r_09) if (p_09 + r_09) > 0 else 0.0
        results_dict[f'{name} Precision @0.4'] = p_04
        results_dict[f'{name} Recall @0.4'] = r_04
        results_dict[f'{name} F1 Score @0.4'] = f1_04
        results_dict[f'{name} Precision @0.9'] = p_09
        results_dict[f'{name} Recall @0.9'] = r_09
        results_dict[f'{name} F1 Score @0.9'] = f1_09
        tps = np.array([1 if p[1] else 0 for p in preds])
        fps = np.array([0 if p[1] else 1 for p in preds])
        sensitivity = np.cumsum(tps) / total_gt if total_gt > 0 else np.array([])
        fpi_mm2 = np.cumsum(fps) / total_area_mm2 if total_area_mm2 > 0 else np.array([])
        
        froc_score, _ = compute_froc_score(fpi_mm2, sensitivity, target_fpis)
        results_dict[f'FROC Score {name}'] = froc_score
        
        if len(fpi_mm2) > 0: 
            plt.plot(fpi_mm2, sensitivity, label=f"{name} (Score: {froc_score:.4f})", color=color, lw=2.5)

    plt.title("WSI-Level Free-Response ROC (FROC) Curve", fontsize=14)
    plt.xlabel("False Positives per mm² (FP/mm²)", fontsize=12)
    plt.ylabel("True Positive Rate (Sensitivity/Recall)", fontsize=12)
    max_fpi = max(target_fpis) if target_fpis else 350.0
    plt.xlim([0.0, max(350.0, max_fpi * 1.05)])
    plt.ylim([0.0, 1.05])
    plt.vlines(target_fpis, ymin=0, ymax=1.05, colors='gray', linestyles='dashed', alpha=0.5, label='Eval Thresholds')
    plt.grid(True, linestyle=':', alpha=0.7)
    plt.legend(loc="lower right", fontsize=11, framealpha=0.9)
    
    froc_path = os.path.join(output_dir, "wsi_froc_curve.png")
    plt.savefig(froc_path, dpi=250, bbox_inches='tight')
    plt.close()
    
    return results_dict



def get_local_crop(global_pts, offset_x, offset_y, patch_size):

    if len(global_pts) == 0: return np.empty((0, 2))
    mask = (global_pts[:, 0] >= offset_x) & (global_pts[:, 0] < offset_x + patch_size) & \
           (global_pts[:, 1] >= offset_y) & (global_pts[:, 1] < offset_y + patch_size)
    return global_pts[mask] - np.array([offset_x, offset_y])

def get_local_preds_crop(global_pts, global_scores, offset_x, offset_y, patch_size):

    if len(global_pts) == 0: return np.empty((0, 2)), np.empty(0)
    mask = (global_pts[:, 0] >= offset_x) & (global_pts[:, 0] < offset_x + patch_size) & \
           (global_pts[:, 1] >= offset_y) & (global_pts[:, 1] < offset_y + patch_size)
    return global_pts[mask] - np.array([offset_x, offset_y]), global_scores[mask]

def visualize_patch_predictions(vis_data, local_preds, local_gts, global_match_case, match_dist_dict, vis_thresh, save_path):
    orig_img = vis_data['orig_img']
    recon_img = vis_data['recon_img']
    splat_centers = vis_data['splat_centers']
    roi_mask = vis_data['roi_mask']
    offset_x, offset_y = vis_data['offset_x'], vis_data['offset_y']
    roi_idx = vis_data.get('roi_idx', 'N/A')
    
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    
    axes[0, 0].imshow(orig_img); axes[0, 0].set_title(f"1. Original Patch (ROI {roi_idx})", fontsize=14); axes[0, 0].axis('off')
    axes[0, 1].imshow(recon_img); axes[0, 1].set_title("2. GS Rendering", fontsize=14); axes[0, 1].axis('off')
    axes[0, 2].imshow(recon_img); axes[0, 2].imshow(roi_mask, alpha=0.2, cmap='cool') 
    axes[0, 2].scatter(splat_centers[:, 0], splat_centers[:, 1], c='yellow', s=10, alpha=0.6, label='GS Anchors')
    axes[0, 2].set_title("3. GS Anchors + ROI Mask", fontsize=14); axes[0, 2].legend(loc='upper right', fontsize=10); axes[0, 2].axis('off')
    
    unified_cmap = 'jet' 
    
    def plot_cell_panel(ax, title, gt_pts, gt_color, gt_label, pred_pts_local, pred_scores_local, cls_name, dist_px):
        ax.imshow(orig_img)
        ax.set_title(title, fontsize=14)
        
        # GT
        if len(gt_pts) > 0:
            ax.scatter(gt_pts[:, 0], gt_pts[:, 1], marker='s', facecolors=gt_color, edgecolors='none', s=40, lw=0.5, label=gt_label)
            for pt in gt_pts:
                circle = patches.Circle((pt[0], pt[1]), dist_px, edgecolor=gt_color, facecolor='none', linestyle='--', alpha=0.6, lw=1.2)
                ax.add_patch(circle)
                

        valid_mask = pred_scores_local > vis_thresh
        if valid_mask.any():
            valid_pts = pred_pts_local[valid_mask]
            valid_scores = pred_scores_local[valid_mask]
            
            sc = ax.scatter(valid_pts[:, 0], valid_pts[:, 1], c=valid_scores, cmap=unified_cmap, vmin=0, vmax=1,
                            marker='o', s=50, edgecolors='white', linewidths=0.5)
            plt.colorbar(sc, ax=ax, fraction=0.046, pad=0.04)
            
            matched_pairs = global_match_case[cls_name]
            for local_pt in valid_pts:
                global_pt = local_pt + np.array([offset_x, offset_y])
                if len(matched_pairs) > 0:
                    pred_arr = np.array([p['pred'] for p in matched_pairs])
                    dists = np.linalg.norm(pred_arr - global_pt, axis=1)
                    min_idx = np.argmin(dists)
                    if dists[min_idx] < 1e-1 and matched_pairs[min_idx]['is_tp']:
                        matched_gt_global = matched_pairs[min_idx]['gt']
                        matched_gt_local = matched_gt_global - np.array([offset_x, offset_y])
                        ax.plot([local_pt[0], matched_gt_local[0]], [local_pt[1], matched_gt_local[1]], 
                                color='white', linestyle='-', linewidth=1.5)

        ax.legend(loc="upper right", fontsize=10)
        ax.set_xlim([0, orig_img.shape[1]]); ax.set_ylim([orig_img.shape[0], 0]); ax.axis('off')

    plot_cell_panel(axes[1, 0], f"4. Lymphocytes (Conf > {vis_thresh})", local_gts['lym'], 'red', 'GT Lym', local_preds['lym']['pts'], local_preds['lym']['scores'], 'lym', match_dist_dict['lym'])
    plot_cell_panel(axes[1, 1], f"5. Monocytes (Conf > {vis_thresh})", local_gts['mon'], 'red', 'GT Mon', local_preds['mon']['pts'], local_preds['mon']['scores'], 'mon', match_dist_dict['mon'])
    plot_cell_panel(axes[1, 2], f"6. Inflammatory Cells (Conf > {vis_thresh})", local_gts['inf'], 'red', 'GT Inf', local_preds['inf']['pts'], local_preds['inf']['scores'], 'inf', match_dist_dict['inf'])
    
    plt.tight_layout(pad=2.0)
    plt.savefig(save_path, dpi=250, bbox_inches='tight')
    plt.close()

def generate_visualizations(vis_data_cache, wsi_nms_preds, wsi_gts, global_match_dict, match_dist_dict, output_dir):
    VIS_THRESH = 0.15 
    for i, vis_data in enumerate(vis_data_cache):
        case_name = vis_data['case_name']
        offset_x, offset_y = vis_data['offset_x'], vis_data['offset_y']
        psize = vis_data['patch_size']
        
        local_gts = {
            'lym': get_local_crop(wsi_gts[case_name]['lym'], offset_x, offset_y, psize),
            'mon': get_local_crop(wsi_gts[case_name]['mon'], offset_x, offset_y, psize),
            'inf': get_local_crop(wsi_gts[case_name]['inf'], offset_x, offset_y, psize)
        }
        
        local_preds = {}
        for cls_name in ['lym', 'mon', 'inf']:
            pts, scores = get_local_preds_crop(wsi_nms_preds[case_name][cls_name]['pts'], wsi_nms_preds[case_name][cls_name]['scores'], offset_x, offset_y, psize)
            local_preds[cls_name] = {'pts': pts, 'scores': scores}
            
        save_path = os.path.join(output_dir, f"vis_wsi_decoupled_heatmap_{i+1}.png")
        visualize_patch_predictions(vis_data, local_preds, local_gts, global_match_dict[case_name], match_dist_dict, VIS_THRESH, save_path)



def run_wsi_inference(val_loader, detr_model, uni_extractor, gs_extractor, renderer, DEVICE, use_bf16, IMG_SIZE, MIN_CONF):
    wsi_raw_preds = defaultdict(lambda: {'lym': {'pts': [], 'scores': []}, 'mon': {'pts': [], 'scores': []}})
    vis_data_cache = []
    VIS_MIN_CELLS = 8  

    images_mean = torch.tensor([0.485, 0.456, 0.406], device=DEVICE).view(1, 3, 1, 1)
    images_std = torch.tensor([0.229, 0.224, 0.225], device=DEVICE).view(1, 3, 1, 1)
    
    with torch.no_grad():
        for _, (images, targets) in enumerate(val_loader):
            images = images.to(DEVICE)
            B = images.shape[0]

            images_norm = (images - images_mean) / images_std
            with torch.autocast(device_type='cuda', dtype=torch.bfloat16, enabled=use_bf16):
                f_uni = uni_extractor(images_norm)
                f_gs = gs_extractor.extract_vit_features(images)
            offsets, l_elements, colors = gs_extractor.regress_heads(f_gs.float())
            gs_centers, L = gs_extractor.compute_geometry(offsets, l_elements)
            uni_centers = uni_extractor.get_grid_centers(f_uni)
            pred_logits, pred_final_centers = detr_model(f_gs.float(), gs_centers, f_uni.float(), uni_centers)
            
            splat_centers_pixel = (gs_centers.float() + 1.0) * (IMG_SIZE / 2.0)
            det_centers_pixel = (pred_final_centers.float() + 1.0) * (IMG_SIZE / 2.0) 
            probs = torch.sigmoid(pred_logits.float())
            
            for b in range(B):
                cur_pred_pts = det_centers_pixel[b].cpu().numpy()
                cur_probs = probs[b].cpu().numpy() 
                
  
                global_offset_x = targets[b]['global_offset_x']
                global_offset_y = targets[b]['global_offset_y']
                
       
                if isinstance(global_offset_x, torch.Tensor):
                    global_offset_x = global_offset_x.item()
                    global_offset_y = global_offset_y.item()
                    
                case_name = targets[b]['case_name']
                roi_idx = targets[b].get('roi_idx', 'N/A')
                roi_mask = targets[b]['roi_mask'].cpu().numpy()
                
                if len(cur_pred_pts) > 0:
                    filtered_pts, _, filtered_probs = filter_preds_by_roi(cur_pred_pts, np.zeros(len(cur_pred_pts)), cur_probs, roi_mask)
                    if len(filtered_pts) > 0:
                     
                        global_pts = filtered_pts + np.array([global_offset_x, global_offset_y])
                        lym_scores = filtered_probs[:, 0]
                        mon_scores = filtered_probs[:, 1]
                        
                        if (lym_scores > MIN_CONF).any():
                            wsi_raw_preds[case_name]['lym']['pts'].extend(global_pts[lym_scores > MIN_CONF])
                            wsi_raw_preds[case_name]['lym']['scores'].extend(lym_scores[lym_scores > MIN_CONF])
                        if (mon_scores > MIN_CONF).any():
                            wsi_raw_preds[case_name]['mon']['pts'].extend(global_pts[mon_scores > MIN_CONF])
                            wsi_raw_preds[case_name]['mon']['scores'].extend(mon_scores[mon_scores > MIN_CONF])

        
                local_total_gt = len(targets[b]['lymphocytes']) + len(targets[b]['monocytes'])
                if local_total_gt >= VIS_MIN_CELLS and len(vis_data_cache) < 4:
                    is_too_close = False
                    for cached in vis_data_cache:
                        if cached['case_name'] == case_name:
                            dist = np.sqrt((cached['offset_x'] - global_offset_x)**2 + (cached['offset_y'] - global_offset_y)**2)
                            if dist < IMG_SIZE * 0.8:  
                                is_too_close = True
                                break
                    if not is_too_close:
                        pred_images = renderer(gs_centers, L, colors)
                        vis_data_cache.append({
                            'orig_img': images[b].permute(1, 2, 0).cpu().float().numpy(),
                            'recon_img': pred_images[b].permute(1, 2, 0).cpu().float().numpy(),
                            'splat_centers': splat_centers_pixel[b].cpu().float().numpy(),
                            'roi_mask': roi_mask,
                            'offset_x': global_offset_x, 'offset_y': global_offset_y, 
                            'patch_size': IMG_SIZE,
                            'case_name': case_name,
                            'roi_idx': roi_idx
                        })
    return wsi_raw_preds, vis_data_cache



def evaluate_model(ckpt_path, split="val", match_dist_lym_um=None, match_dist_mon_um=None, match_dist_inf_um=None):
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    

    checkpoint = torch.load(ckpt_path, map_location=DEVICE)
    cfg = checkpoint.get('config', checkpoint.get('metadata', {}).get('config'))
    eval_cases = checkpoint.get(f'{split}_cases')
    if eval_cases is None:
        eval_cases = checkpoint.get('metadata', {}).get(f'{split}_cases')
    if not eval_cases:
        raise KeyError(f"checkpoint not exist {split}_cases")
    
    zarr_dir = cfg['dataset']['zarr_directory']
    IMG_SIZE = cfg['dataset']['image_size']
    GRID_SIZE = cfg['detection']['grid_size']
    PATCH_SIZE = IMG_SIZE // GRID_SIZE
    MIN_CONF = cfg['evaluation']['min_conf']
    target_fpis = cfg['evaluation']['froc_target_fpis']
    if match_dist_lym_um is not None:
        cfg['evaluation']['match_dist_lym_um'] = float(match_dist_lym_um)
    if match_dist_mon_um is not None:
        cfg['evaluation']['match_dist_mon_um'] = float(match_dist_mon_um)
    if match_dist_inf_um is not None:
        cfg['evaluation']['match_dist_inf_um'] = float(match_dist_inf_um)
    
    output_dir = os.path.join(os.path.dirname(ckpt_path), "..", f"eval_{split}_results")
    os.makedirs(output_dir, exist_ok=True)
    
    sample_root = zarr.open_group(os.path.join(zarr_dir, eval_cases[0]), mode='r')
    REAL_MPP = sample_root.attrs['mpp']
    
    match_dist_dict = {
        'lym': cfg['evaluation']['match_dist_lym_um'] / REAL_MPP,
        'mon': cfg['evaluation']['match_dist_mon_um'] / REAL_MPP,
        'inf': cfg['evaluation']['match_dist_inf_um'] / REAL_MPP
    }
    
    eval_dataset = MonkeyZarrDataset(zarr_dir=zarr_dir, cases=eval_cases, mode='tiled', patch_size=IMG_SIZE, augment=False, overlap_ratio=0.5)
    eval_loader = DataLoader(eval_dataset, batch_size=cfg['detection']['batch_size'], shuffle=False, num_workers=cfg['detection']['num_workers'], collate_fn=monkey_collate_fn)
    
    renderer = Gaussian2DRenderer(image_size=IMG_SIZE).to(DEVICE).eval()
    gs_extractor = SplatterViT(image_size=IMG_SIZE, patch_size=PATCH_SIZE).to(DEVICE)
    gs_extractor_ckpt = checkpoint.get('gs_checkpoint', cfg['detection']['gs_checkpoint'])
    print(f"\n[INIT] Stage 1 GS Checkpoint: {gs_extractor_ckpt}")
    gs_extractor.load_state_dict(torch.load(gs_extractor_ckpt, map_location=DEVICE)['model_state_dict'])
    gs_extractor.eval()
    uni_extractor = UNIExtractor(image_size=IMG_SIZE, patch_size=PATCH_SIZE).to(DEVICE)
    uni_extractor = uni_extractor.eval()
    detr_model = GaussianDETR(
        num_classes=cfg['detection']['num_classes'],
        num_encoder_layers=cfg['detection']['num_encoder_layers'],
        num_decoder_layers=cfg['detection']['num_decoder_layers'],
        d_model=cfg['detection']['d_model'],
        dim_feedforward=cfg['detection']['dim_feedforward'],
        nhead=cfg['detection']['nhead'],
        dropout=cfg['detection']['dropout'],
    ).to(DEVICE)
    detr_model.load_state_dict(checkpoint['model_state_dict'])
    detr_model.eval()

    print(f"\n[INIT] split={split} | WSI={len(eval_cases)} | test_fold={checkpoint.get('test_fold')}")
    print(f"[INIT] case preview: {', '.join(eval_cases[:5])}")

    print("\n[Step 1/4] Running Inference and Caching Base WSI Layout...")
    wsi_raw_preds, vis_data_cache = run_wsi_inference(eval_loader, detr_model, uni_extractor, gs_extractor, renderer, DEVICE, use_bf16, IMG_SIZE, MIN_CONF)

    print("[Step 2/4] Applying Multi-Class Point NMS (Post-Processing)...")
    nms_radius_dict = {'lym': match_dist_dict['lym'], 'mon': match_dist_dict['mon']}
    wsi_nms_preds = apply_wsi_nms(wsi_raw_preds, nms_radius_dict, eval_cases)

    print("[Step 3/4] Performing WSI-Level Global Greedy Matching...")
    global_match_dict, wsi_gts, stats_info, total_area_mm2 = evaluate_wsi_matching(wsi_nms_preds, zarr_dir, eval_cases, match_dist_dict)
    
    print("           Computing FROC Metrics...")
    results_dict = plot_and_compute_metrics(global_match_dict, stats_info, total_area_mm2, target_fpis, output_dir)
    results_json_path = os.path.join(output_dir, "metrics.json")
    with open(results_json_path, "w", encoding="utf-8") as f:
        json.dump(results_dict, f, ensure_ascii=False, indent=2)
    print(f"           Metrics JSON saved to: {results_json_path}")

    print("[Step 4/4] Generating State-Driven Local Visualizations...")
    generate_visualizations(vis_data_cache, wsi_nms_preds, wsi_gts, global_match_dict, match_dist_dict, output_dir)

    print("\n" + "="*55)
    print(" WSI-LEVEL DECOUPLED EVALUATION METRICS REPORT")
    print("="*55)
    for key in ["FROC Score Inflammatory Cells", "Inflammatory Cells Precision @0.4", "Inflammatory Cells Recall @0.4","Inflammatory Cells F1 Score @0.4", "Inflammatory Cells Precision @0.9", "Inflammatory Cells Recall @0.9", "FROC Score Lymphocytes", "Lymphocytes Precision @0.4", "Lymphocytes Recall @0.4", "Lymphocytes F1 Score @0.4","Lymphocytes Precision @0.9", "Lymphocytes Recall @0.9", "FROC Score Monocytes", "Monocytes Precision @0.4", "Monocytes Recall @0.4", "Monocytes F1 Score @0.4","Monocytes F1 Score @0.9", "Monocytes Recall @0.9"]:
        print(f"{key.ljust(40)}: {results_dict.get(key, 0.0):.4f}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', type=str, required=True)
    parser.add_argument('--split', choices=['val', 'test'], default='val')
    parser.add_argument('--match-dist-lym-um', type=float, default=4.0)
    parser.add_argument('--match-dist-mon-um', type=float, default=5.0)
    parser.add_argument('--match-dist-inf-um', type=float, default=5.0)
    args = parser.parse_args()
    evaluate_model(
        args.checkpoint,
        split=args.split,
        match_dist_lym_um=args.match_dist_lym_um,
        match_dist_mon_um=args.match_dist_mon_um,
        match_dist_inf_um=args.match_dist_inf_um,
    )
