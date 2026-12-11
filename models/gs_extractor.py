import torch
import torch.nn as nn
from torchvision.models import vit_b_16

class SplatterViT(nn.Module):
    def __init__(self, image_size=256, patch_size=16):
        super().__init__()
        self.image_size = image_size
        self.grid_size = image_size // patch_size
        assert image_size % patch_size == 0, "image_size must be divisible by patch_size"
        assert patch_size == 16, "using vit_b_16, only 16x16 patches are supported"

        self.vit = vit_b_16(weights=None, image_size=image_size)
        self.vit.heads = nn.Identity()
        self.head = nn.Linear(768, 8)

        patch_grid_1d = torch.arange(self.grid_size, dtype=torch.float32)
        patch_grid_1d = (patch_grid_1d + 0.5)/self.grid_size
        patch_grid_1d = 2 * patch_grid_1d - 1 # coordinate range [-1, 1]
        gy, gx = torch.meshgrid(patch_grid_1d, patch_grid_1d, indexing='ij')
        self.register_buffer('base_centers', torch.stack([gx, gy], dim=-1).reshape(-1, 2))
        max_offset_in_patch = 2
        # max offset: 2 patches width/height
        self.max_offset = (2.0 / self.grid_size) * max_offset_in_patch
        self.register_buffer('cholesky_bound', torch.tensor([0.0, 0.0, 0.0]).view(1, 1, 3))

    def extract_vit_features(self, x):

        x = self.vit._process_input(x)
        n = x.shape[0]
        batch_class_token = self.vit.class_token.expand(n, -1, -1)
        x = torch.cat([batch_class_token, x], dim=1)
        x = x + self.vit.encoder.pos_embedding
        x = self.vit.encoder(x)
        return x[:, 1:, :] # (B, N, 768)

    def regress_heads(self, f_gs):

        out = self.head(f_gs)
        offsets = torch.tanh(out[..., 0:2])
        l_elements = out[..., 2:5]
        colors = torch.tanh(out[..., 5:8])
        return offsets, l_elements, colors

    def compute_geometry(self, offsets, l_elements):

        B = offsets.shape[0]
        

        centers = self.base_centers.unsqueeze(0) + offsets * self.max_offset

        l_elements = l_elements + self.cholesky_bound
        L = torch.zeros(B, self.grid_size**2, 2, 2, device=offsets.device)
        L[:, :, 0, 0] = l_elements[..., 0]   # Scale X
        L[:, :, 1, 0] = l_elements[..., 1]   # Rotation / Shear
        L[:, :, 1, 1] = l_elements[..., 2]   # Scale Y
        
        return centers, L

    def forward(self, x):

        f_gs = self.extract_vit_features(x)

        offsets, l_elements, colors  = self.regress_heads(f_gs)

        centers, L = self.compute_geometry(offsets, l_elements)

        return f_gs, centers, L, colors


class Gaussian2DRenderer(nn.Module):
    def __init__(self, image_size=256):
        super().__init__()
        self.image_size = image_size

        pixel_grid_1d = torch.arange(self.image_size, dtype=torch.float32)
        pixel_grid_1d = (pixel_grid_1d + 0.5)/self.image_size
        pixel_grid_1d = 2 * pixel_grid_1d - 1 # coordinate range [-1, 1]
        py, px = torch.meshgrid(pixel_grid_1d, pixel_grid_1d, indexing='ij')
        self.register_buffer('pixel_grid', torch.stack([px, py], dim=-1).reshape(-1, 2))

    def forward(self, centers, L, colors):

        B = centers.shape[0]
        

        v = self.pixel_grid.unsqueeze(0).unsqueeze(2) - centers.unsqueeze(1)
        

        v_transformed = torch.einsum('bpni,bnij->bpnj', v, L)
        

        d_sq = torch.sum(v_transformed ** 2, dim=-1) 
        weights = torch.exp(-0.5 * d_sq)             
        

        pixels = 1.0 - torch.einsum('bpn,bnc->bpc', weights, colors)
        
        img = pixels.reshape(B, self.image_size, self.image_size, 3).permute(0, 3, 1, 2)
        
        if not self.training:
            img = torch.clamp(img, 0.0, 1.0)
            
        return img