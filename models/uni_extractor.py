import torch
import torch.nn as nn
import torch.nn.functional as F
import timm

class UNIExtractor(nn.Module):
    def __init__(self, image_size=256, patch_size=16):
        super().__init__()
        self.image_size = image_size
        self.grid_size = image_size // patch_size
        assert image_size % patch_size == 0, "image_size must be divisible by patch_size"
        
        print("Loading UNI2-h Foundation Model from Hugging Face...")
        timm_kwargs = {
            'img_size': 224, 
            'patch_size': 14, 
            'depth': 24,
            'num_heads': 24,
            'init_values': 1e-5, 
            'embed_dim': 1536,
            'mlp_ratio': 2.66667*2,
            'num_classes': 0, 
            'no_embed_class': True,
            'mlp_layer': timm.layers.SwiGLUPacked, 
            'act_layer': torch.nn.SiLU, 
            'reg_tokens': 8, 
            'dynamic_img_size': True
        }
        self.vit = timm.create_model("hf-hub:MahmoodLab/UNI2-h", pretrained=True, **timm_kwargs)
        self.vit.head = nn.Identity()

        patch_grid_1d = torch.arange(self.grid_size, dtype=torch.float32)
        patch_grid_1d = (patch_grid_1d + 0.5)/self.grid_size
        patch_grid_1d = 2 * patch_grid_1d - 1 # coordinate range [-1, 1]
        gy, gx = torch.meshgrid(patch_grid_1d, patch_grid_1d, indexing='ij')
        self.register_buffer('grid_centers', torch.stack([gx, gy], dim=-1).reshape(-1, 2))

    def forward(self, x):

        x_resized = F.interpolate(x, size=(224, 224), mode='bilinear', align_corners=False)
        

        features = self.vit.forward_features(x_resized)
        

        patches = features[:, 9:, :] 
        

        return patches
    
    def get_grid_centers(self, features):
        B = features.shape[0]
        return self.grid_centers.expand(B, -1, -1)