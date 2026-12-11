import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
import torchvision.utils as vutils
from torch.utils.data import DataLoader
import os
import yaml
import random
import shutil
import argparse
import json
from datetime import datetime


from dataset import MonkeyZarrDataset, monkey_collate_fn
from models.gs_extractor import SplatterViT, Gaussian2DRenderer
from split_utils import build_fold_split, get_fold_run_root

def main():
    parser = argparse.ArgumentParser(
        description="Stage 1: 2D Gaussian reconstruction pretraining"
    )
    parser.add_argument(
        '--config',
        type=str,
        default='configs/default.yaml',
        help='Path to the YAML configuration file'
    )
    parser.add_argument(
        '--test-fold',
        type=int,
        default=None,
        help='Test fold index from 0 to 4; defaults to the configuration'
    )
    args = parser.parse_args()

    if not os.path.exists(args.config):
        raise FileNotFoundError(f"Configuration file not found: {args.config}")

    with open(args.config, 'r', encoding='utf-8') as f:
        cfg = yaml.safe_load(f)

    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    

    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    
    print(f"=== Stage 1  ===")

    
    IMG_SIZE = cfg['dataset']['image_size']
    GRID_SIZE = cfg['gs']['grid_size']
    PATCH_SIZE = IMG_SIZE // GRID_SIZE
    
    fold_root = cfg['dataset'].get('fold_root')
    test_fold = args.test_fold
    if test_fold is None:
        test_fold = cfg['dataset'].get('test_fold')

    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    if fold_root is not None and test_fold is not None:
        run_root = get_fold_run_root(fold_root, test_fold)
    else:
        run_root = 'runs'
    exp_dir = os.path.join(run_root, f'stage1_gs_{timestamp}')
    ckpt_dir = os.path.join(exp_dir, 'checkpoints')
    os.makedirs(ckpt_dir, exist_ok=True)
    

    shutil.copy(args.config, os.path.join(exp_dir, 'config_backup.yaml'))

    zarr_directory = cfg['dataset']['zarr_directory']
    if fold_root is not None and test_fold is not None:
        train_cases, val_cases, test_cases = build_fold_split(
            fold_root=fold_root,
            test_fold=test_fold,
            train_val_split=cfg['dataset']['train_val_split'],
            seed=cfg['dataset']['seed'],
            zarr_dir=zarr_directory,
        )
        split_record = {
            'test_fold': int(test_fold),
            'train_cases': train_cases,
            'val_cases': val_cases,
            'test_cases': test_cases,
        }
        with open(os.path.join(exp_dir, 'split_cases.json'), 'w', encoding='utf-8') as f:
            json.dump(split_record, f, ensure_ascii=False, indent=2)

    else:
        all_cases = sorted([f for f in os.listdir(zarr_directory) if f.endswith('.zarr')])


        random.seed(cfg['dataset']['seed'])
        random.shuffle(all_cases)
        split_idx = int(len(all_cases) * cfg['dataset']['train_val_split'])
        train_cases = all_cases[:split_idx]
        val_cases = all_cases[split_idx:]
        test_cases = []
 
    
    train_dataset = MonkeyZarrDataset(zarr_directory, cases=train_cases, mode='random', patch_size=IMG_SIZE, augment=True)
    val_dataset = MonkeyZarrDataset(zarr_directory, cases=val_cases, mode='tiled', patch_size=IMG_SIZE, augment=False)
    
    train_loader = DataLoader(train_dataset, batch_size=cfg['gs']['batch_size'], shuffle=True, num_workers=cfg['gs']['num_workers'], collate_fn=monkey_collate_fn)
    val_loader = DataLoader(val_dataset, batch_size=cfg['gs']['batch_size'], shuffle=False, num_workers=cfg['gs']['num_workers'], collate_fn=monkey_collate_fn)
   
    model = SplatterViT(image_size=IMG_SIZE, patch_size=PATCH_SIZE).to(DEVICE)
    renderer = Gaussian2DRenderer(image_size=IMG_SIZE).to(DEVICE)
    
    optimizer = optim.AdamW(model.parameters(), lr=float(cfg['gs']['learning_rate']))
    criterion = nn.MSELoss()
    writer = SummaryWriter(log_dir=os.path.join(exp_dir, 'logs'))

    global_step = 0
    EPOCHS = cfg['gs']['epochs']
    best_val_loss = float('inf')


    for epoch in range(EPOCHS):
        print(f"\n[Stage 1]  Epoch {epoch}/{EPOCHS} ...")

        model.train()
        renderer.train()
        total_train_loss = 0.0
        
        for batch_idx, (images, _) in enumerate(train_loader):
            images = images.to(DEVICE)
            optimizer.zero_grad()
            

            with torch.autocast(device_type='cuda', dtype=torch.bfloat16, enabled=use_bf16):
 
                f_gs = model.extract_vit_features(images)
            offsets, l_elements, colors = model.regress_heads(f_gs.float())
            centers, L = model.compute_geometry(offsets, l_elements)
            pred_images = renderer(centers, L, colors)
                

            loss = criterion(pred_images, images)
            
            loss.backward()
            optimizer.step()
            
            total_train_loss += loss.item()
            writer.add_scalar('Step_Loss_GS/Train', loss.item(), global_step)
            global_step += 1
            
            if batch_idx % 50 == 0:
                print(f"Train B [{batch_idx}/{len(train_loader)}] MSE Loss: {loss.item():.4f}")

      
        model.eval()
        renderer.eval()  
        total_val_loss = 0.0
        
        with torch.no_grad():
            for i, (images, _) in enumerate(val_loader):
                images = images.to(DEVICE)
                
          
                with torch.autocast(device_type='cuda', dtype=torch.bfloat16, enabled=use_bf16):
                    f_gs = model.extract_vit_features(images)
                offsets, l_elements, colors = model.regress_heads(f_gs.float())
                centers, L = model.compute_geometry(offsets, l_elements)
                pred_images = renderer(centers, L, colors)
                loss = criterion(pred_images, images)
                    
                total_val_loss += loss.item()
                
                if i == 0:
                    n_vis = min(4, images.shape[0])
             
                    comparison = torch.cat([images[:n_vis].float(), pred_images[:n_vis].float()])
                    grid = vutils.make_grid(comparison, nrow=n_vis, normalize=False)
                    writer.add_image('Val/Reconstruction_Comparison', grid, epoch)

        
        avg_train_loss = total_train_loss / len(train_loader)
        avg_val_loss = total_val_loss / len(val_loader)
        
        writer.add_scalar('Epoch_Loss_GS/Train', avg_train_loss, epoch)
        writer.add_scalar('Epoch_Loss_GS/Val', avg_val_loss, epoch)
        
        print(f"==> Epoch {epoch} | Train MSE: {avg_train_loss:.4f} | Val MSE: {avg_val_loss:.4f}")


        ckpt_data = {
            'epoch': epoch + 1,
            'model_state_dict': model.state_dict(),
            'train_cases': train_cases, # Save train split
            'val_cases': val_cases,     # Save val split
            'test_cases': test_cases,
            'test_fold': None if test_fold is None else int(test_fold),
            'run_root': run_root,
            'best_val_loss': min(best_val_loss, avg_val_loss),
            'config': cfg               # Save config
        }

        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            best_path = os.path.join(ckpt_dir, "gs_splatter_best.pth")
            torch.save(ckpt_data, best_path)
            print(f"[*] Best checkpoint saved to {best_path} | Val MSE: {best_val_loss:.4f}")
        
        if (epoch + 1) % cfg['gs']['save_interval'] == 0:
            ckpt_path = os.path.join(ckpt_dir, f"gs_splatter_ep{epoch+1}.pth")
            torch.save(ckpt_data, ckpt_path)
            print(f"[*] Epoch-interval checkpoint saved to {ckpt_path}")
        
        latest_path = os.path.join(ckpt_dir, "gs_splatter_last.pth")
        torch.save(ckpt_data, latest_path) # Always save the last checkpoint
        print(f"[*] Latest checkpoint saved to {latest_path}")
            
    writer.close()
    print(f"\nStage 1 over: {exp_dir} | Best Val MSE: {best_val_loss:.4f}")

if __name__ == '__main__':
    main()
