import torch
import torch.nn as nn
import torch.nn.functional as F
import math

def generate_sinusoidal_pos_embed(coords, d_model, temperature=10000):
    assert d_model % 2 == 0
    num_pos_feats = d_model // 2
    
    dim_t = torch.arange(num_pos_feats, dtype=torch.float32, device=coords.device)
    dim_t = temperature ** (2 * torch.div(dim_t, 2, rounding_mode='floor') / num_pos_feats)
    
    pos_x = coords[..., 0] * 2 * math.pi
    pos_y = coords[..., 1] * 2 * math.pi
    
    out_x = pos_x.unsqueeze(-1) / dim_t
    out_y = pos_y.unsqueeze(-1) / dim_t
    
    out_x = torch.stack((out_x[..., 0::2].sin(), out_x[..., 1::2].cos()), dim=-1).flatten(-2)
    out_y = torch.stack((out_y[..., 0::2].sin(), out_y[..., 1::2].cos()), dim=-1).flatten(-2)
    
    return torch.cat((out_y, out_x), dim=-1)


class EncoderLayer(nn.Module):
    def __init__(self, d_model, nhead, dim_feedforward, dropout):
        super().__init__()
        # Encoder  Self-Attention
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

        self.ffn = nn.Sequential(
            nn.Linear(d_model, dim_feedforward),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, d_model)
        )

    def forward(self, memory, memory_pos):
        memory_norm = self.norm1(memory)

        q = k = memory_norm + memory_pos
        
        memory2, _ = self.self_attn(query=q, key=k, value=memory_norm)
        memory = memory + self.dropout(memory2)

        memory_norm = self.norm2(memory)
        memory2 = self.ffn(memory_norm)
        memory = memory + self.dropout(memory2)

        return memory


# 
# Conditional Cross Attention

class ConditionalCrossAttention(nn.Module):
    def __init__(self, d_model, nhead, dropout):
        super().__init__()
        self.d_model = d_model
        self.nhead = nhead
        
        self.head_dim_qk = (d_model * 2) // nhead
        self.head_dim_v = d_model // nhead
        
        self.q_content_proj = nn.Linear(d_model, d_model)
        self.k_content_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        
        self.q_spatial_proj = nn.Linear(d_model, d_model)
        self.k_spatial_proj = nn.Linear(d_model, d_model)
        
        self.out_proj = nn.Linear(d_model, d_model)
        self.dropout_p = dropout

    def forward(self, tgt, memory, q_spatial, k_spatial):
        B, N, C = tgt.shape
        _, S, _ = memory.shape

        q_c = self.q_content_proj(tgt)
        k_c = self.k_content_proj(memory)
        v = self.v_proj(memory)

        q_s = self.q_spatial_proj(q_spatial)
        k_s = self.k_spatial_proj(k_spatial)

        q = torch.cat([q_c, q_s], dim=-1).view(B, N, self.nhead, self.head_dim_qk).transpose(1, 2)
        k = torch.cat([k_c, k_s], dim=-1).view(B, S, self.nhead, self.head_dim_qk).transpose(1, 2)
        v = v.view(B, S, self.nhead, self.head_dim_v).transpose(1, 2)

        out = F.scaled_dot_product_attention(
            query=q,
            key=k,
            value=v,
            attn_mask=None,
            dropout_p=self.dropout_p if self.training else 0.0,
            is_causal=False
        )

        out = out.transpose(1, 2).contiguous().view(B, N, C)
        return self.out_proj(out)


# 
#  Decoder Layer

class ConditionalDecoderLayer(nn.Module):
    def __init__(self, d_model, nhead, dim_feedforward, dropout):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.cross_attn = ConditionalCrossAttention(d_model, nhead, dropout=dropout)

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

        self.ffn = nn.Sequential(
            nn.Linear(d_model, dim_feedforward),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, d_model)
        )
        
        self.query_scale = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model)
        )

    def forward(self, tgt, memory, query_pos, raw_base_q_pos, k_spatial):

        tgt_norm = self.norm1(tgt)
        q = k = tgt_norm + query_pos
        tgt2, _ = self.self_attn(q, k, tgt_norm)
        tgt = tgt + self.dropout(tgt2)


        tgt_norm = self.norm2(tgt)
        transform = self.query_scale(tgt_norm)
        q_spatial = raw_base_q_pos * transform 

        tgt2 = self.cross_attn(tgt=tgt_norm, memory=memory, 
                               q_spatial=q_spatial, k_spatial=k_spatial)
        tgt = tgt + self.dropout(tgt2)


        tgt_norm = self.norm3(tgt)
        tgt2 = self.ffn(tgt_norm)
        tgt = tgt + self.dropout(tgt2)

        return tgt



class TransformerDetectionCondtionalPE(nn.Module):

    def __init__(self,
            num_classes,
            num_encoder_layers,
            num_decoder_layers,
            d_model,
            dim_feedforward,
            nhead,
            dropout,
        ):
        super().__init__()
        
        num_uni_features = 1536
        num_gs_features = 768
        self.d_model = d_model

        self.uni_proj = nn.Linear(num_uni_features, d_model)
        self.gs_proj = nn.Linear(num_gs_features, d_model)
        
        self.encoder_layers = nn.ModuleList([
            EncoderLayer(
                d_model=d_model,
                nhead=nhead,
                dim_feedforward=dim_feedforward,
                dropout=dropout,
            ) for _ in range(num_encoder_layers)
        ])
            
        self.self_attn_pos_proj = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model)
        )
        

        self.decoder_layers = nn.ModuleList([
            ConditionalDecoderLayer(
                d_model=d_model,
                nhead=nhead,
                dim_feedforward=dim_feedforward,
                dropout=dropout,
            ) for _ in range(num_decoder_layers)
        ])
        

        self.cls_head = nn.Linear(d_model, num_classes)
        nn.init.normal_(self.cls_head.weight, std=0.01)
        prior_prob = 0.01
        bias_value = -math.log((1 - prior_prob) / prior_prob)
        nn.init.constant_(self.cls_head.bias, bias_value)

        self.coord_head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, 2)
        )
        nn.init.constant_(self.coord_head[-1].weight, 0.0)
        nn.init.constant_(self.coord_head[-1].bias, 0.0)


    def forward(self, f_gs, gs_centers, f_uni, uni_centers):
        B = f_uni.size(0)
        

        uni_centers_norm = (uni_centers + 1) / 2
        gs_centers_norm = (gs_centers + 1) / 2
            
        memory = self.uni_proj(f_uni)
        memory_pos = generate_sinusoidal_pos_embed(uni_centers_norm, d_model=self.d_model)
        

        for enc_layer in self.encoder_layers:
            
            memory = enc_layer(memory=memory, memory_pos=memory_pos)
        

        tgt = self.gs_proj(f_gs)
        raw_base_q_pos = generate_sinusoidal_pos_embed(gs_centers_norm, d_model=self.d_model)
        

        query_pos = self.self_attn_pos_proj(raw_base_q_pos)
        

        for layer in self.decoder_layers:
            tgt = layer(
                tgt=tgt, 
                memory=memory,  
                query_pos=query_pos,         
                raw_base_q_pos=raw_base_q_pos, 
                k_spatial=memory_pos         
            )
            

        logits = self.cls_head(tgt)
        
        delta_coords = torch.tanh(self.coord_head(tgt)) * 0.1 
        final_points = gs_centers + delta_coords # normalized to [-1, 1]
        
        return logits, final_points

GaussianDETR = TransformerDetectionCondtionalPE