import os
import random
import numpy as np
import torch
import zarr
from torch.utils.data import Dataset

from shapely import wkt
from shapely.geometry import box
from shapely.prepared import prep
from skimage.draw import polygon as draw_polygon
from skimage.color import rgb2hsv, hsv2rgb

def numpy_color_jitter(patch_np, 
                       brightness_range=(0.8, 1.2),
                       contrast_range=(0.8, 1.2),
                       saturation_range=(0.8, 1.2),
                       hue_range=(-0.05, 0.05),
                       p=0.5):

    img = patch_np.astype(np.float32)

    if random.random() < p:
        alpha = random.uniform(*brightness_range)
        img = img * alpha

    if random.random() < p:
        alpha = random.uniform(*contrast_range)
        mean = img.mean(axis=(0, 1), keepdims=True)
        img = (img - mean) * alpha + mean

    img = np.clip(img, 0, 255)

    if random.random() < p: 
        hsv = rgb2hsv(img / 255.0) 
        if random.random() < p:
            sat_factor = random.uniform(*saturation_range)
            hsv[:, :, 1] = np.clip(hsv[:, :, 1] * sat_factor, 0, 1.0)
        if random.random() < p:
            hue_factor = random.uniform(*hue_range)
            hsv[:, :, 0] = (hsv[:, :, 0] + hue_factor) % 1.0
        img = hsv2rgb(hsv) * 255.0

    return img

class MonkeyZarrDataset(Dataset):
    def __init__(self, zarr_dir, cases=None, mode='random', patch_size=256, augment=True, overlap_ratio=0.0):
        assert os.path.exists(zarr_dir), f"no zarr: {zarr_dir}"
        
        self.zarr_dir = zarr_dir
        self.mode = mode
        self.patch_size = patch_size
        self.augment = augment
        self.overlap_ratio = overlap_ratio
        
        self.cases = cases if cases is not None else sorted([f for f in os.listdir(zarr_dir) if f.endswith('.zarr')])
        assert len(self.cases) > 0, "NULL！"
        
        self.metadata = []
        self.tiled_patches = []
        
        global_tri_coords = []
        global_tri_weights = []
        global_tri_case_indices = []
        global_tri_roi_indices = []
        
        print(f"Initializing Dataset ({self.mode} mode) with {len(self.cases)} cases, overlap={overlap_ratio}...")
        
        
        stride = max(1, int(self.patch_size * (1.0 - self.overlap_ratio)))

        for case_idx, case in enumerate(self.cases):
            z_path = os.path.join(zarr_dir, case)
            assert os.path.exists(z_path), f"Zarr path does not exist: {z_path}"

            try:
                root = zarr.open_group(z_path, mode='r')
            except Exception as e:
                raise RuntimeError(f"Failed to open Zarr group: {z_path}: {e}") from e

            assert 'global_lym_pts' in root, f"Missing global_lym_pts in {case}"
            assert 'global_mon_pts' in root, f"Missing global_mon_pts in {case}"
            assert 'num_rois' in root.attrs, f"Missing num_rois in {case}"

            num_rois = root.attrs['num_rois']
            assert num_rois > 0, f"No ROIs found in {case}"
            
            case_meta = {
                'zarr_path': z_path,
                'global_lym_pts': root['global_lym_pts'][:],
                'global_mon_pts': root['global_mon_pts'][:],
                'rois': []
            }
            
            for roi_idx in range(num_rois):
                roi_key = f'roi_{roi_idx}'
                
                roi_grp = root[roi_key]
                


                
                H, W, _ = roi_grp['image'].shape
                offset_x = roi_grp.attrs['offset_x']
                offset_y = roi_grp.attrs['offset_y']
                local_roi_wkt = roi_grp.attrs['local_roi_wkt']
                
                case_meta['rois'].append({
                    'H': H, 'W': W,
                    'offset_x': offset_x, 'offset_y': offset_y,
                    'local_roi_wkt': local_roi_wkt 
                })
                

                try:
                    local_roi_shapely = wkt.loads(local_roi_wkt)
                except Exception as e:
                    raise ValueError(f"WKT fail：{case} {roi_key} local_roi_wkt : {e}")
                
                prepared_roi = prep(local_roi_shapely)
                
                y_coords = list(range(0, H - self.patch_size + 1, stride))
                if len(y_coords) == 0 or y_coords[-1] != max(0, H - self.patch_size):
                    y_coords.append(max(0, H - self.patch_size))
                    
                x_coords = list(range(0, W - self.patch_size + 1, stride))
                if len(x_coords) == 0 or x_coords[-1] != max(0, W - self.patch_size):
                    x_coords.append(max(0, W - self.patch_size))
                    
                for y in y_coords:
                    for x in x_coords:
                        patch_box = box(x, y, x + self.patch_size, y + self.patch_size)
                        if prepared_roi.intersects(patch_box):
                            self.tiled_patches.append((case_idx, roi_idx, x, y))
                            
 
                if self.mode == 'random':

                    
                    tri_coords = roi_grp['tri_coords'][:]
                    tri_weights = roi_grp['tri_weights'][:]
                    

                    
                    global_tri_coords.append(tri_coords)
                    global_tri_weights.append(tri_weights)
                    global_tri_case_indices.extend([case_idx] * len(tri_weights))
                    global_tri_roi_indices.extend([roi_idx] * len(tri_weights))
                        
            self.metadata.append(case_meta)
            

            
        if self.mode == 'random':

            self.all_tri_coords = np.concatenate(global_tri_coords, axis=0)
            weights_concat = np.concatenate(global_tri_weights, axis=0)
            self.all_tri_weights = weights_concat / weights_concat.sum()
            self.all_tri_case_idx = np.array(global_tri_case_indices)
            self.all_tri_roi_idx = np.array(global_tri_roi_indices)

    def _sample_point_in_triangle(self, tri_coords):
        A, B, C = tri_coords[0], tri_coords[1], tri_coords[2]
        r1, r2 = random.random(), random.random()
        sqrt_r1 = np.sqrt(r1)
        return (1 - sqrt_r1) * A + (sqrt_r1 * (1 - r2)) * B + (sqrt_r1 * r2) * C

    def _get_local_points(self, global_pts, global_tl_x, global_tl_y):
        if len(global_pts) == 0: return np.array([])
        mask_x = (global_pts[:, 0] >= global_tl_x) & (global_pts[:, 0] < global_tl_x + self.patch_size)
        mask_y = (global_pts[:, 1] >= global_tl_y) & (global_pts[:, 1] < global_tl_y + self.patch_size)
        return global_pts[mask_x & mask_y] - np.array([global_tl_x, global_tl_y])

    def __len__(self):
        return len(self.tiled_patches)

    def __getitem__(self, idx):
        if self.mode == 'random':
            tri_idx = np.random.choice(len(self.all_tri_weights), p=self.all_tri_weights)
            case_idx = self.all_tri_case_idx[tri_idx]
            roi_idx = self.all_tri_roi_idx[tri_idx]
            
            p_local = self._sample_point_in_triangle(self.all_tri_coords[tri_idx])
            local_tl_x = int(p_local[0] - random.randint(0, self.patch_size - 1))
            local_tl_y = int(p_local[1] - random.randint(0, self.patch_size - 1))
        elif self.mode == 'tiled':
            case_idx, roi_idx, local_tl_x, local_tl_y = self.tiled_patches[idx]
        else:
            raise ValueError(f"unknown Mode - {self.mode}")

        case_meta = self.metadata[case_idx]
        roi_meta = case_meta['rois'][roi_idx]

        H, W = roi_meta['H'], roi_meta['W']
        local_tl_x = max(0, min(local_tl_x, W - self.patch_size))
        local_tl_y = max(0, min(local_tl_y, H - self.patch_size))

        try:
            root = zarr.open_group(case_meta['zarr_path'], mode='r')
            patch_np = root[f'roi_{roi_idx}/image'][local_tl_y : local_tl_y + self.patch_size, 
                                                    local_tl_x : local_tl_x + self.patch_size, :]
        except Exception as e:
            raise RuntimeError(f"Fail！：Case {os.path.basename(case_meta['zarr_path'])}")
        
        roi_mask_np = np.zeros((self.patch_size, self.patch_size), dtype=bool)
        local_roi_shapely = wkt.loads(roi_meta['local_roi_wkt']) 
        patch_box_local = box(local_tl_x, local_tl_y, local_tl_x + self.patch_size, local_tl_y + self.patch_size)
        
        intersect_local = local_roi_shapely.intersection(patch_box_local)
        geometries = [intersect_local] if intersect_local.geom_type == 'Polygon' else getattr(intersect_local, 'geoms', [])
        
        for geom in geometries:
            if geom.geom_type != 'Polygon': continue
            coords = np.array(geom.exterior.coords)
            if len(coords) < 3: continue 
            
            patch_coords = coords - np.array([local_tl_x, local_tl_y])
            rr, cc = draw_polygon(patch_coords[:, 1], patch_coords[:, 0], shape=roi_mask_np.shape)
            roi_mask_np[rr, cc] = True

        global_tl_x = local_tl_x + roi_meta['offset_x']
        global_tl_y = local_tl_y + roi_meta['offset_y']
        
        patch_lym = self._get_local_points(case_meta['global_lym_pts'], global_tl_x, global_tl_y).astype(np.float32)
        patch_mon = self._get_local_points(case_meta['global_mon_pts'], global_tl_x, global_tl_y).astype(np.float32)

        if self.augment:
            if random.random() > 0.5:
                patch_np = np.fliplr(patch_np).copy()
                roi_mask_np = np.fliplr(roi_mask_np).copy()
                if len(patch_lym) > 0: patch_lym[:, 0] = self.patch_size - 1 - patch_lym[:, 0]
                if len(patch_mon) > 0: patch_mon[:, 0] = self.patch_size - 1 - patch_mon[:, 0]
            if random.random() > 0.5:
                patch_np = np.flipud(patch_np).copy()
                roi_mask_np = np.flipud(roi_mask_np).copy()
                if len(patch_lym) > 0: patch_lym[:, 1] = self.patch_size - 1 - patch_lym[:, 1]
                if len(patch_mon) > 0: patch_mon[:, 1] = self.patch_size - 1 - patch_mon[:, 1]
            if random.random() > 0.5:
                patch_np = np.transpose(patch_np, (1, 0, 2)).copy()
                roi_mask_np = np.transpose(roi_mask_np, (1, 0)).copy()
                if len(patch_lym) > 0: patch_lym = patch_lym[:, [1, 0]]
                if len(patch_mon) > 0: patch_mon = patch_mon[:, [1, 0]]
            patch_np = numpy_color_jitter(patch_np)

        patch_np = patch_np / 255.0
        patch_np = np.ascontiguousarray(patch_np)
        patch_tensor = torch.tensor(patch_np, dtype=torch.float32).permute(2, 0, 1)

        gt_pts_list, gt_labels_list = [], []
        if len(patch_lym) > 0:
            gt_pts_list.append(torch.tensor(patch_lym, dtype=torch.float32))
            gt_labels_list.extend([0] * len(patch_lym))
        if len(patch_mon) > 0:
            gt_pts_list.append(torch.tensor(patch_mon, dtype=torch.float32))
            gt_labels_list.extend([1] * len(patch_mon))
            
        if len(gt_pts_list) > 0:
            gt_centers = torch.cat(gt_pts_list, dim=0)
            gt_labels = torch.tensor(gt_labels_list, dtype=torch.long)
        else:
            gt_centers = torch.empty((0, 2), dtype=torch.float32)
            gt_labels = torch.empty((0,), dtype=torch.long)

        target = {
            'lymphocytes': torch.tensor(patch_lym, dtype=torch.float32),
            'monocytes': torch.tensor(patch_mon, dtype=torch.float32),
            'gt_centers': gt_centers,
            'gt_labels': gt_labels,
            'roi_mask': torch.tensor(roi_mask_np, dtype=torch.bool),
            'global_offset_x': global_tl_x,
            'global_offset_y': global_tl_y,
            'case_name': os.path.basename(case_meta['zarr_path']),
            'roi_idx': roi_idx
        }
        return patch_tensor, target

def monkey_collate_fn(batch):
    images = torch.stack([item[0] for item in batch])
    targets = [item[1] for item in batch]
    return images, targets

if __name__ == '__main__':
    PATCH_SIZE = 256
    dataset = MonkeyZarrDataset('../monkey_zarr', patch_size=PATCH_SIZE, mode='tiled', overlap_ratio=0.5)
    
    print(f" {len(dataset)}  Patch...")
    
    for idx, (patch_tensor, target) in enumerate(dataset):
        gt_centers = target['gt_centers']
        roi_mask = target['roi_mask']
        
        if gt_centers.shape[0] > 0:
            gt_centers_px = gt_centers.floor().long().clamp(0, PATCH_SIZE-1)
            centers_px_x = gt_centers_px[:, 0]
            centers_px_y = gt_centers_px[:, 1]
            
            result = roi_mask[centers_px_y, centers_px_x].bool()
            
            if result.float().sum().item() < gt_centers.shape[0]:
                g_start_x = target['global_offset_x']
                g_start_y = target['global_offset_y']
                g_end_x = g_start_x + PATCH_SIZE
                g_end_y = g_start_y + PATCH_SIZE
                
                print(f"\n==================================================")

                
                failed_indices = (~result).nonzero(as_tuple=True)[0]
                failed_pts_local = gt_centers[failed_indices]
                
  
                for i, pt in enumerate(failed_pts_local):
                    lx, ly = pt[0].item(), pt[1].item()
                    gx, gy = g_start_x + lx, g_start_y + ly
                print(f"==================================================\n")