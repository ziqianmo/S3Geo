# import torch
# import torch.nn as nn
# import torch.nn.functional as F
# import torch.distributed.nn

# class InfoNCE(nn.Module):

#     def __init__(self, loss_function, device='cuda' if torch.cuda.is_available() else 'cpu'):
#         super().__init__()
        
#         self.loss_function = loss_function
#         self.device = device

#     def forward(self, image_features1, image_features2, logit_scale):
#         image_features1 = F.normalize(image_features1, dim=-1)
#         image_features2 = F.normalize(image_features2, dim=-1)
        
#         logits_per_image1 = logit_scale * image_features1 @ image_features2.T
        
#         logits_per_image2 = logits_per_image1.T
        
#         labels = torch.arange(len(logits_per_image1), dtype=torch.long, device=self.device)
        
#         loss = (self.loss_function(logits_per_image1, labels) + self.loss_function(logits_per_image2, labels))/2

#         return loss  


# class QueryInfoNCE(nn.Module):
#     """
#     Block-level contrastive loss for query features from DecoupledQueryPool.
#     Applies InfoNCE loss to each query position independently.
#     """
    
#     def __init__(self, loss_function, device='cuda' if torch.cuda.is_available() else 'cpu'):
#         super().__init__()
#         self.loss_function = loss_function
#         self.device = device

#     def forward(self, query_features1, query_features2, logit_scale):
#         """
#         Args:
#             query_features1: [B, Q, D] - Query features from first view
#             query_features2: [B, Q, D] - Query features from second view  
#             logit_scale: Temperature parameter for InfoNCE
            
#         Returns:
#             Average InfoNCE loss across all query positions
#         """
#         B, Q, D = query_features1.shape
#         total_loss = 0
        
#         for q in range(Q):
#             # Extract features for q-th query position
#             query1_q = F.normalize(query_features1[:, q, :], dim=-1)  # [B, D]
#             query2_q = F.normalize(query_features2[:, q, :], dim=-1)  # [B, D]
            
#             # Compute similarity matrix
#             logits_per_image = logit_scale * query1_q @ query2_q.T  # [B, B]
#             labels = torch.arange(B, dtype=torch.long, device=self.device)
            
#             # Bidirectional InfoNCE loss
#             loss_q = (self.loss_function(logits_per_image, labels) + 
#                      self.loss_function(logits_per_image.T, labels)) / 2
#             total_loss += loss_q
            
#         return total_loss / Q  # Average loss across all queries


import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed.nn

class InfoNCE(nn.Module):

    def __init__(self, loss_function, device='cuda' if torch.cuda.is_available() else 'cpu'):
        super().__init__()
        
        self.loss_function = loss_function
        self.device = device

    def forward(self, image_features1, image_features2, logit_scale):
        image_features1 = F.normalize(image_features1, dim=-1)
        image_features2 = F.normalize(image_features2, dim=-1)
        
        logits_per_image1 = logit_scale * image_features1 @ image_features2.T
        
        logits_per_image2 = logits_per_image1.T
        
        labels = torch.arange(len(logits_per_image1), dtype=torch.long, device=self.device)
        
        loss = (self.loss_function(logits_per_image1, labels) + self.loss_function(logits_per_image2, labels))/2

        return loss  


class QueryInfoNCE(nn.Module):
    """
    OT-based query-level contrastive loss for DecoupledQueryPool outputs.

    Instead of enforcing fixed index alignment (m <-> m), this loss computes a
    soft one-to-one transport plan between query tokens of the positive pair
    using Sinkhorn iterations, then uses the transport plan as soft targets in
    contrastive cross-entropy over all gallery tokens in the batch.
    """
    
    def __init__(
        self,
        loss_function,
        device='cuda' if torch.cuda.is_available() else 'cpu',
        ot_eps: float = 0.1,
        sinkhorn_iters: int = 30,
    ):
        super().__init__()
        self.loss_function = loss_function
        self.device = device
        self.ot_eps = ot_eps
        self.sinkhorn_iters = sinkhorn_iters

    def _sinkhorn(self, sim_pos: torch.Tensor) -> torch.Tensor:
        """
        Build soft transport plans with uniform marginals.

        Args:
            sim_pos: [B, Q, Q] cosine similarities between positive-pair tokens.
        Returns:
            transport plan P: [B, Q, Q], approximately doubly-stochastic.
        """
        # Log-domain Sinkhorn for numerical stability.
        cost = 1.0 - sim_pos  # [B, Q, Q], cost in [0, 2] when sim is cosine
        log_K = -cost / self.ot_eps

        B, Q, _ = log_K.shape
        log_a = torch.full((B, Q), -torch.log(torch.tensor(float(Q), device=log_K.device)), dtype=log_K.dtype, device=log_K.device)
        log_b = log_a.clone()

        u = torch.zeros_like(log_a)
        v = torch.zeros_like(log_b)

        for _ in range(self.sinkhorn_iters):
            u = log_a - torch.logsumexp(log_K + v.unsqueeze(1), dim=2)
            v = log_b - torch.logsumexp(log_K.transpose(1, 2) + u.unsqueeze(1), dim=2)

        log_P = log_K + u.unsqueeze(2) + v.unsqueeze(1)
        P = torch.exp(log_P)  # [B, Q, Q]

        # Keep row sums as proper probabilities for soft targets.
        P = P / P.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        return P

    def forward(self, query_features1, query_features2, logit_scale):
        """
        Args:
            query_features1: [B, Q, D] - Query features from first view
            query_features2: [B, Q, D] - Query features from second view
            logit_scale: Temperature parameter for InfoNCE

        Returns:
            Symmetric OT-InfoNCE loss.
        """
        # Run OT matching and soft-label CE in FP32 to avoid AMP underflow/NaN.
        with torch.cuda.amp.autocast(enabled=False):
            B, Q, D = query_features1.shape

            q1 = F.normalize(query_features1.float(), dim=-1)  # [B, Q, D]
            q2 = F.normalize(query_features2.float(), dim=-1)  # [B, Q, D]

            # Positive-pair token similarity per sample: [B, Q, Q]
            sim_pos = torch.bmm(q1, q2.transpose(1, 2))

            # OT soft matching plan (row-stochastic): [B, Q, Q]
            P = self._sinkhorn(sim_pos)

            # Flatten tokens for contrastive classification
            q1_flat = q1.reshape(B * Q, D)  # [BQ, D]
            q2_flat = q2.reshape(B * Q, D)  # [BQ, D]
            scale = logit_scale.float().clamp(max=100.0)
            logits_12 = scale * (q1_flat @ q2_flat.T)  # [BQ, BQ]
            logits_21 = logits_12.T

            # Build soft targets:
            # row r=(b,m) should distribute probability only over sample-b tokens
            # according to OT row P[b, m, :].
            target_12 = torch.zeros(B * Q, B * Q, device=q1.device, dtype=q1.dtype)
            target_21 = torch.zeros(B * Q, B * Q, device=q1.device, dtype=q1.dtype)

            row_offset = torch.arange(B, device=q1.device) * Q  # [B]
            for b in range(B):
                rs = row_offset[b]
                re = rs + Q
                target_12[rs:re, rs:re] = P[b]
                target_21[rs:re, rs:re] = P[b].transpose(0, 1)

            logp_12 = F.log_softmax(logits_12, dim=-1)
            logp_21 = F.log_softmax(logits_21, dim=-1)

            loss_12 = -(target_12 * logp_12).sum(dim=-1).mean()
            loss_21 = -(target_21 * logp_21).sum(dim=-1).mean()

            loss = 0.5 * (loss_12 + loss_21)

        return loss

