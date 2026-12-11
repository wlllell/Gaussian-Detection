import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.ops as ops
from scipy.optimize import linear_sum_assignment

def get_roi_valid_mask(centers, roi_mask):

    assert centers.device == roi_mask.device
    assert isinstance(roi_mask, torch.Tensor)
    N = centers.shape[0]
    if N == 0:
        return torch.zeros(0, dtype=torch.bool, device=roi_mask.device)
        
    H, W = roi_mask.shape

    centers_px = (centers + 1.0) / 2.0
    centers_px_x = (centers_px[:, 0] * W).floor().long().clamp(0, W - 1)
    centers_px_y = (centers_px[:, 1] * H).floor().long().clamp(0, H - 1)
    
    return roi_mask[centers_px_y, centers_px_x].bool()

def get_focal_cost_matrix(out_prob, gt_labels, alpha=0.25, gamma=2.0):

    neg_cost_class = (1 - alpha) * (out_prob ** gamma) * (-(1 - out_prob + 1e-8).log())
    pos_cost_class = alpha * ((1 - out_prob) ** gamma) * (-(out_prob + 1e-8).log())
    
    # [num_preds, num_gts]
    cost_class = pos_cost_class[:, gt_labels] - neg_cost_class[:, gt_labels]
    return cost_class


class HungarianMatcher(nn.Module):

    def __init__(self, lambda_cls=2.0, lambda_coord=5.0):
        super().__init__()
        self.lambda_cls = lambda_cls
        self.lambda_coord = lambda_coord

    @torch.no_grad()
    def forward(self, valid_pred_logits, valid_pred_centers, valid_gt_labels, valid_gt_centers):
        num_preds = valid_pred_logits.shape[0]
        num_gts = valid_gt_labels.shape[0]

        if num_preds == 0 or num_gts == 0:

            return torch.as_tensor([], dtype=torch.int64), torch.as_tensor([], dtype=torch.int64)

        out_prob = torch.sigmoid(valid_pred_logits)
        cost_class = get_focal_cost_matrix(out_prob, valid_gt_labels, alpha=0.25, gamma=2.0)


        cost_coord = torch.cdist(valid_pred_centers, valid_gt_centers, p=1)
        C = (self.lambda_cls * cost_class + self.lambda_coord * cost_coord).cpu().numpy()
        row_ind, col_ind = linear_sum_assignment(C)
        
        return torch.as_tensor(row_ind, dtype=torch.int64), torch.as_tensor(col_ind, dtype=torch.int64)


class SetCriterion(nn.Module):

    def __init__(self, num_classes, cls_weights=None, alpha=0.25, gamma=2.0):
        super().__init__()
        self.num_classes = num_classes
        self.alpha = alpha
        self.gamma = gamma
        

        if cls_weights is not None:
            assert len(cls_weights) == num_classes
            if not isinstance(cls_weights, torch.Tensor):
                self.cls_weights = torch.tensor(cls_weights, dtype=torch.float32)
            else:
                self.cls_weights = cls_weights.float()
        else:
            self.cls_weights = None

    def forward(self, valid_pred_logits, valid_pred_centers, valid_gt_labels, valid_gt_centers, indices):

        device = valid_pred_logits.device
        num_preds = valid_pred_logits.shape[0]


        if num_preds == 0:
            return torch.tensor(0.0, device=device, requires_grad=True), torch.tensor(0.0, device=device, requires_grad=True)

        pred_idx, gt_idx = indices


        target_classes_onehot = torch.zeros(
            (num_preds, self.num_classes), 
            dtype=torch.float32, 
            device=device
        )
        

        if len(pred_idx) > 0:
            target_classes_onehot[pred_idx, valid_gt_labels[gt_idx]] = 1.0
        

        loss_cls_unreduced = ops.sigmoid_focal_loss(
            inputs=valid_pred_logits, 
            targets=target_classes_onehot, 
            alpha=self.alpha, 
            gamma=self.gamma, 
            reduction="none" 
        )


        if self.cls_weights is not None:
    
            w = self.cls_weights.to(device).view(1, self.num_classes)
            loss_cls_unreduced = loss_cls_unreduced * w


        loss_cls = loss_cls_unreduced.sum()


        if len(pred_idx) > 0:

            loss_coord = F.l1_loss(
                valid_pred_centers[pred_idx], 
                valid_gt_centers[gt_idx], 
                reduction="sum" 
            )
        else:
            loss_coord = torch.tensor(0.0, device=device, requires_grad=True)

        return loss_cls, loss_coord