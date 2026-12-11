import os
import glob

import yaml
import argparse
from datetime import datetime
import numpy as np
import torch
import torch.optim as optim
torch.multiprocessing.set_sharing_strategy('file_system')
from torch.utils.tensorboard import SummaryWriter
from torch.utils.data import DataLoader
import zarr

from dataset import MonkeyZarrDataset, monkey_collate_fn
from models import SplatterViT, UNIExtractor, GaussianDETR
from utils.criterion import HungarianMatcher, SetCriterion, get_roi_valid_mask
from split_utils import get_fold_run_root


def find_latest_stage1_checkpoint(fold_root, test_fold):
    run_root = get_fold_run_root(fold_root, test_fold)
    pattern = os.path.join(run_root, "stage1_gs_*", "checkpoints", "gs_splatter_best.pth")
    candidates = sorted(glob.glob(pattern), key=os.path.getmtime, reverse=True)

    return candidates[0]


def greedy_match_counts(pred_pts, pred_scores, gt_pts, threshold, distance_thresh_px):
    keep = pred_scores >= threshold
    pred_pts = pred_pts[keep]
    pred_scores = pred_scores[keep]

    if len(pred_pts) == 0:
        return 0, 0, len(gt_pts)
    if len(gt_pts) == 0:
        return 0, len(pred_pts), 0

    order = np.argsort(pred_scores)[::-1]
    pred_pts = pred_pts[order]
    gt_matched = np.zeros(len(gt_pts), dtype=bool)
    tp = 0
    fp = 0

    for pt in pred_pts:
        dists = np.linalg.norm(gt_pts - pt, axis=1)
        valid = (dists <= distance_thresh_px) & (~gt_matched)
        if valid.any():
            valid_indices = np.where(valid)[0]
            best_gt_idx = valid_indices[np.argmin(dists[valid_indices])]
            gt_matched[best_gt_idx] = True
            tp += 1
        else:
            fp += 1

    fn = len(gt_pts) - int(gt_matched.sum())
    return tp, fp, fn


def compute_macro_f1(eval_records, thresholds, match_dist_px):
    best = {
        "macro_f1": -1.0,
        "threshold": None,
        "class_f1": {},
    }

    for threshold in thresholds:
        class_f1 = {}
        for cls_idx in range(2):
            tp = fp = fn = 0
            for pred_pts, pred_scores, gt_pts in eval_records[cls_idx]:
                cur_tp, cur_fp, cur_fn = greedy_match_counts(
                    pred_pts, pred_scores, gt_pts, threshold, match_dist_px[cls_idx]
                )
                tp += cur_tp
                fp += cur_fp
                fn += cur_fn

            precision = tp / (tp + fp + 1e-6)
            recall = tp / (tp + fn + 1e-6)
            f1 = 2.0 * precision * recall / (precision + recall + 1e-6)
            class_f1[cls_idx] = f1

        macro_f1 = sum(class_f1.values()) / len(class_f1)
        if macro_f1 > best["macro_f1"]:
            best = {
                "macro_f1": macro_f1,
                "threshold": float(threshold),
                "class_f1": class_f1,
            }

    return best

def main():
    parser = argparse.ArgumentParser(description="Stage 2: Gaussian DETR ")
    parser.add_argument('--config', type=str, default='configs/default.yaml', help='YAML ')
    parser.add_argument('--gs-checkpoint', type=str, default=None, help='Stage 1 GS checkpoint ')
    parser.add_argument('--test-fold', type=int, default=None, help='')
    args = parser.parse_args()


        
    with open(args.config, 'r', encoding='utf-8') as f:
        cfg = yaml.safe_load(f)

    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    
    print(f"=== Stage 2 [DETR DETECTION] ===")

    
    IMG_SIZE = cfg['dataset']['image_size']
    GRID_SIZE = cfg['detection']['grid_size']
    assert GRID_SIZE == cfg['gs']['grid_size']
    PATCH_SIZE = IMG_SIZE // GRID_SIZE
    assert IMG_SIZE % GRID_SIZE == 0, "Image size must be divisible by grid size"
    
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    gs_extractor = SplatterViT(image_size=IMG_SIZE, patch_size=PATCH_SIZE).to(DEVICE)
    
    try:
        gs_ckpt_path = args.gs_checkpoint or cfg['detection']['gs_checkpoint']
        if not gs_ckpt_path:
            fold_root = cfg['dataset'].get('fold_root')
            test_fold = args.test_fold
            if test_fold is None:
                test_fold = cfg['dataset'].get('test_fold')
            if fold_root is None or test_fold is None:
                raise ValueError("no gs_checkpoint，leck dataset.fold_root/test_fold，can not find Stage 1 checkpoint。")
            gs_ckpt_path = find_latest_stage1_checkpoint(fold_root, test_fold)
        cfg['detection']['gs_checkpoint'] = gs_ckpt_path
        print(f"loading Stage 1 GS split : {gs_ckpt_path}")
        gs_ckpt = torch.load(gs_ckpt_path, map_location=DEVICE)
        gs_extractor.load_state_dict(gs_ckpt['model_state_dict'])
        
        train_cases = gs_ckpt['train_cases']
        val_cases = gs_ckpt['val_cases']
        test_cases = gs_ckpt.get('test_cases', [])
    except Exception as e:

        raise e

    run_root = gs_ckpt.get('run_root', 'runs')
    exp_dir = os.path.join(run_root, f'stage2_detr_{timestamp}')
    log_dir = os.path.join(exp_dir, 'logs')
    ckpt_dir = os.path.join(exp_dir, 'checkpoints')
    os.makedirs(ckpt_dir, exist_ok=True)
    
    with open(os.path.join(exp_dir, 'config_backup.yaml'), 'w', encoding='utf-8') as f:
        yaml.safe_dump(cfg, f, allow_unicode=True, sort_keys=False)
        
    gs_extractor.eval()
    for param in gs_extractor.parameters(): 
        param.requires_grad = False
        

    
    zarr_directory = cfg['dataset']['zarr_directory']
    val_overlap = cfg['dataset'].get('overlap_ratio', 0.5)
    train_dataset = MonkeyZarrDataset(zarr_directory, cases=train_cases, mode='random', patch_size=IMG_SIZE, augment=True, overlap_ratio=0.0)
    val_dataset = MonkeyZarrDataset(zarr_directory, cases=val_cases, mode='tiled', patch_size=IMG_SIZE, augment=False,overlap_ratio=val_overlap)
    
    train_loader = DataLoader(train_dataset, batch_size=cfg['detection']['batch_size'], shuffle=True, num_workers=cfg['detection']['num_workers'], collate_fn=monkey_collate_fn)
    val_loader = DataLoader(val_dataset, batch_size=cfg['detection']['batch_size'], shuffle=False, num_workers=cfg['detection']['num_workers'], collate_fn=monkey_collate_fn)


    uni_extractor = UNIExtractor(image_size=IMG_SIZE, patch_size=PATCH_SIZE).to(DEVICE)
    uni_extractor.eval()
    for param in uni_extractor.parameters(): 
        param.requires_grad = False
    
    detr_model = GaussianDETR(
        num_classes=cfg['detection']['num_classes'],
        num_encoder_layers=cfg['detection']['num_encoder_layers'],
        num_decoder_layers=cfg['detection']['num_decoder_layers'],
        d_model=cfg['detection']['d_model'],
        dim_feedforward=cfg['detection']['dim_feedforward'],
        nhead=cfg['detection']['nhead'],
        dropout=cfg['detection']['dropout'],
    ).to(DEVICE)
    
    trainable_params = filter(lambda p: p.requires_grad, detr_model.parameters())
    optimizer = optim.AdamW(trainable_params, lr=float(cfg['detection']['learning_rate']))
    
    cls_weights = torch.tensor(cfg['detection']['cls_weights']).to(DEVICE)
    BASE_LAMBDA_CLS = float(cfg['detection']['lambda_cls'])
    BASE_LAMBDA_COORD = float(cfg['detection']['lambda_coord'])

    MATCH_ONLY_GS_CENTERS = False
    if MATCH_ONLY_GS_CENTERS:
        matcher = HungarianMatcher(lambda_cls=0, lambda_coord=BASE_LAMBDA_COORD).to(DEVICE)
    else:
        matcher = HungarianMatcher(lambda_cls=BASE_LAMBDA_CLS, lambda_coord=BASE_LAMBDA_COORD).to(DEVICE)
    criterion = SetCriterion(num_classes=cfg['detection']['num_classes'], cls_weights=cls_weights).to(DEVICE)

    writer = SummaryWriter(log_dir=log_dir)
    global_step = 0
    EPOCHS = cfg['detection']['epochs']

    images_mean = torch.tensor([0.485, 0.456, 0.406], device=DEVICE).view(1, 3, 1, 1)
    images_std = torch.tensor([0.229, 0.224, 0.225], device=DEVICE).view(1, 3, 1, 1)

    sample_root = zarr.open_group(os.path.join(zarr_directory, val_cases[0]), mode='r')
    real_mpp = sample_root.attrs['mpp']
    match_dist_px = {
        0: cfg['evaluation']['match_dist_lym_um'] / real_mpp,
        1: cfg['evaluation']['match_dist_mon_um'] / real_mpp,
    }
    f1_thresholds = np.linspace(0.05, 0.95, 19)

    best_val_loss = float('inf')
    best_macro_f1 = -1.0
    best_f1_threshold = None


    for epoch in range(EPOCHS):
        print(f"\n[DETR Detection]  Epoch {epoch}/{EPOCHS} ...")
        detr_model.train()
        matcher.train()
        criterion.train()
        total_loss, total_cls, total_coord = 0.0, 0.0, 0.0
        
        for batch_idx, (images, targets) in enumerate(train_loader):
            B = images.shape[0]
            images = images.to(DEVICE)
            for b in range(B):
                targets[b].pop('lymphocytes', None)
                targets[b].pop('monocytes', None)
            roi_masks = [target['roi_mask'].to(DEVICE) for target in targets]
            gt_labels_list = [target['gt_labels'].to(DEVICE) for target in targets]
            # normalize gt_centers to [-1, 1]
            gt_centers_list = [target['gt_centers'].to(DEVICE) / IMG_SIZE * 2.0 - 1.0 for target in targets]

            optimizer.zero_grad()
            
            with torch.no_grad():
                images_norm = (images - images_mean) / images_std
                with torch.autocast(device_type='cuda', dtype=torch.bfloat16, enabled=use_bf16):
                    f_uni = uni_extractor(images_norm)
                    f_gs = gs_extractor.extract_vit_features(images)
                offsets, l_elements, _ = gs_extractor.regress_heads(f_gs.float())
                gs_centers, _ = gs_extractor.compute_geometry(offsets, l_elements)
                uni_centers = uni_extractor.get_grid_centers(f_uni)
            pred_logits, pred_final_centers = detr_model(f_gs.float(), gs_centers, f_uni.float(), uni_centers)

            batch_loss_cls_sum = 0.0
            batch_loss_coord_sum = 0.0
            total_batch_gts = 0
            for b in range(B):
                pred_mask = get_roi_valid_mask(pred_final_centers[b], roi_masks[b])
                valid_pred_logits = pred_logits[b][pred_mask]
                valid_pred_centers = pred_final_centers[b][pred_mask]


                if len(gt_centers_list[b]) > 0:
                    gt_mask = get_roi_valid_mask(gt_centers_list[b], roi_masks[b])
                    valid_gt_centers = gt_centers_list[b][gt_mask]
                    valid_gt_labels = gt_labels_list[b][gt_mask]
                else:
                    valid_gt_centers = gt_centers_list[b]
                    valid_gt_labels = gt_labels_list[b]


                if MATCH_ONLY_GS_CENTERS:
                    valid_gs_centers = gs_centers[b][pred_mask]
                    indices = matcher(
                        valid_pred_logits, 
                        valid_gs_centers, 
                        valid_gt_labels, 
                        valid_gt_centers
                    )
                else:
                    indices = matcher(valid_pred_logits, valid_pred_centers, valid_gt_labels, valid_gt_centers)
                loss_cls_sum, loss_coord_sum = criterion(
                    valid_pred_logits, valid_pred_centers, 
                    valid_gt_labels, valid_gt_centers, indices
                )
                    
                total_batch_gts += len(valid_gt_labels)
                batch_loss_cls_sum += loss_cls_sum
                batch_loss_coord_sum += loss_coord_sum
            num_pos = max(total_batch_gts, 1)

            avg_loss_cls = batch_loss_cls_sum / num_pos
            avg_loss_coord = batch_loss_coord_sum / num_pos


            loss = BASE_LAMBDA_CLS * avg_loss_cls + BASE_LAMBDA_COORD * avg_loss_coord

            loss.backward()
            optimizer.step()
            

            total_loss += loss.item()
            total_cls += avg_loss_cls.item() 
            total_coord += avg_loss_coord.item()
            

            writer.add_scalar('Step_Loss_Train/Total', loss.item(), global_step)
            writer.add_scalar('Step_Loss_Train/Class', avg_loss_cls.item(), global_step)
            writer.add_scalar('Step_Loss_Train/Coord', avg_loss_coord.item(), global_step)
            global_step += 1
            
            if batch_idx % 20 == 0:
                print(f"Train B [{batch_idx}/{len(train_loader)}] "
                      f"Tot: {loss.item():.4f} | "
                      f"Cls: {avg_loss_cls.item():.4f} | Coord: {avg_loss_coord.item():.4f}")


        detr_model.eval()
        total_val_loss, total_val_cls, total_val_coord = 0.0, 0.0, 0.0
        val_eval_records = {0: [], 1: []}

        with torch.no_grad():
            for batch_idx, (images, targets) in enumerate(val_loader):
                B = images.shape[0]
                images = images.to(DEVICE)
                

                for b in range(B):
                    targets[b].pop('lymphocytes', None)
                    targets[b].pop('monocytes', None)
                    
                roi_masks = [target['roi_mask'].to(DEVICE) for target in targets]
                gt_labels_list = [target['gt_labels'].to(DEVICE) for target in targets]
                gt_centers_list = [target['gt_centers'].to(DEVICE) / IMG_SIZE * 2.0 - 1.0 for target in targets]

    
                images_norm = (images - images_mean) / images_std
                
       
                with torch.autocast(device_type='cuda', dtype=torch.bfloat16, enabled=use_bf16):
                    f_uni = uni_extractor(images_norm)
                    f_gs = gs_extractor.extract_vit_features(images)
                    offsets, l_elements, _ = gs_extractor.regress_heads(f_gs.float())
                    gs_centers, _ = gs_extractor.compute_geometry(offsets, l_elements)
                    uni_centers = uni_extractor.get_grid_centers(f_uni)
                    
                pred_logits, pred_final_centers = detr_model(f_gs.float(), gs_centers, f_uni.float(), uni_centers)

      
                batch_loss_cls_sum = 0.0
                batch_loss_coord_sum = 0.0
                total_batch_gts = 0
                
  
                for b in range(B):
                   
                    pred_mask = get_roi_valid_mask(pred_final_centers[b], roi_masks[b])
                    valid_pred_logits = pred_logits[b][pred_mask]
                    valid_pred_centers = pred_final_centers[b][pred_mask]
                    
             
                    if len(gt_centers_list[b]) > 0:
                        gt_mask = get_roi_valid_mask(gt_centers_list[b], roi_masks[b])
                        valid_gt_centers = gt_centers_list[b][gt_mask]
                        valid_gt_labels = gt_labels_list[b][gt_mask]
                    else:
                        valid_gt_centers = gt_centers_list[b]
                        valid_gt_labels = gt_labels_list[b]

                 
                    if MATCH_ONLY_GS_CENTERS:
                        valid_gs_centers = gs_centers[b][pred_mask]
                        indices = matcher(
                            valid_pred_logits, 
                            valid_gs_centers,  
                            valid_gt_labels, 
                            valid_gt_centers
                        )
                    else:
                        indices = matcher(valid_pred_logits, valid_pred_centers, valid_gt_labels, valid_gt_centers)
                    
        
                    loss_cls_sum, loss_coord_sum = criterion(
                        valid_pred_logits, valid_pred_centers, 
                        valid_gt_labels, valid_gt_centers, indices
                    )
                    
                 
                    total_batch_gts += len(valid_gt_labels)
                    batch_loss_cls_sum += loss_cls_sum
                    batch_loss_coord_sum += loss_coord_sum

                    valid_pred_centers_px = ((valid_pred_centers + 1.0) * (IMG_SIZE / 2.0)).cpu().float().numpy()
                    valid_probs = torch.sigmoid(valid_pred_logits).cpu().float().numpy()
                    valid_gt_centers_px = ((valid_gt_centers + 1.0) * (IMG_SIZE / 2.0)).cpu().float().numpy()
                    valid_gt_labels_np = valid_gt_labels.cpu().numpy()
                    for cls_idx in range(2):
                        gt_cls_pts = valid_gt_centers_px[valid_gt_labels_np == cls_idx]
                        val_eval_records[cls_idx].append(
                            (valid_pred_centers_px, valid_probs[:, cls_idx], gt_cls_pts)
                        )
                

                num_pos = max(total_batch_gts, 1)
                avg_loss_cls = batch_loss_cls_sum / num_pos
                avg_loss_coord = batch_loss_coord_sum / num_pos
                
                v_loss = (BASE_LAMBDA_CLS * avg_loss_cls + BASE_LAMBDA_COORD * avg_loss_coord)
                

                total_val_loss += v_loss.item()
                total_val_cls += avg_loss_cls.item()
                total_val_coord += avg_loss_coord.item()
        

        num_train_batches = len(train_loader)
        num_val_batches = len(val_loader)
        
        avg_train_loss = total_loss / num_train_batches
        avg_val_loss = total_val_loss / num_val_batches

        writer.add_scalar('Epoch_Loss_Total/Train', avg_train_loss, epoch)
        writer.add_scalar('Epoch_Loss_Total/Val', avg_val_loss, epoch)
        writer.add_scalar('Epoch_Loss_Class/Train', total_cls / num_train_batches, epoch)
        writer.add_scalar('Epoch_Loss_Class/Val', total_val_cls / num_val_batches, epoch)
        writer.add_scalar('Epoch_Loss_Coord/Train', total_coord / num_train_batches, epoch)
        writer.add_scalar('Epoch_Loss_Coord/Val', total_val_coord / num_val_batches, epoch)

        val_f1_info = compute_macro_f1(val_eval_records, f1_thresholds, match_dist_px)
        val_macro_f1 = val_f1_info["macro_f1"]
        val_f1_threshold = val_f1_info["threshold"]
        val_lym_f1 = val_f1_info["class_f1"][0]
        val_mon_f1 = val_f1_info["class_f1"][1]
        writer.add_scalar('Epoch_Metric/MacroF1_Val', val_macro_f1, epoch)
        writer.add_scalar('Epoch_Metric/Lymphocytes_F1_Val', val_lym_f1, epoch)
        writer.add_scalar('Epoch_Metric/Monocytes_F1_Val', val_mon_f1, epoch)
        writer.add_scalar('Epoch_Metric/Best_Threshold_Val', val_f1_threshold, epoch)

        print(
            f"==> Epoch {epoch}  | Total Loss - Train: {avg_train_loss:.4f}, Val: {avg_val_loss:.4f} | "
            f"Val MacroF1: {val_macro_f1:.4f} @thr={val_f1_threshold:.2f} "
            f"(Lym: {val_lym_f1:.4f}, Mon: {val_mon_f1:.4f})"
        )
        

        best_val_loss = min(best_val_loss, avg_val_loss)
        ckpt_data = {
            'epoch': epoch + 1,
            'model_state_dict': detr_model.state_dict(),
            'train_cases': train_cases, 
            'val_cases': val_cases, 
            'test_cases': test_cases,
            'test_fold': gs_ckpt.get('test_fold'),
            'run_root': run_root,
            'gs_checkpoint': gs_ckpt_path,
            'config': cfg,
            'best_val_loss': best_val_loss,
            'val_macro_f1': val_macro_f1,
            'val_f1_threshold': val_f1_threshold,
            'val_class_f1': {'lym': val_lym_f1, 'mon': val_mon_f1},
            'best_macro_f1': max(best_macro_f1, val_macro_f1),
            'best_f1_threshold': val_f1_threshold if val_macro_f1 > best_macro_f1 else best_f1_threshold,
        }
        
        if val_macro_f1 > best_macro_f1:
            best_macro_f1 = val_macro_f1
            best_f1_threshold = val_f1_threshold
            ckpt_data['best_macro_f1'] = best_macro_f1
            ckpt_data['best_f1_threshold'] = best_f1_threshold
            best_ckpt_path = os.path.join(ckpt_dir, "gaussian_detr_best.pth")
            torch.save(ckpt_data, best_ckpt_path)
            print(
                f" MacroF1: {best_macro_f1:.4f} @thr={best_f1_threshold:.2f}，"
            )
            
        if (epoch + 1) % cfg['detection']['save_interval'] == 0:
            ckpt_path = os.path.join(ckpt_dir, f"gaussian_detr_ep{epoch+1}.pth")
            torch.save(ckpt_data, ckpt_path)
            
        torch.save(ckpt_data, os.path.join(ckpt_dir, "gaussian_detr_latest.pth"))

    writer.close()


if __name__ == '__main__':
    main()
