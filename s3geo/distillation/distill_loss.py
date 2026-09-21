import torch
import torch.nn as nn
import torch.nn.functional as F


class DistillationLoss(nn.Module):
    """
    Feature-level distillation loss between student projected features
    and frozen teacher features.

    Uses cosine similarity: loss = 1 - mean(cos_sim(student, teacher)).
    Both inputs are expected to be L2-normalised.
    """

    def forward(
        self,
        student_feat: torch.Tensor,
        teacher_feat: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            student_feat: [B, D] L2-normalised projected student features.
            teacher_feat: [B, D] L2-normalised teacher features.
        Returns:
            Scalar loss in [0, 2].
        """
        cos_sim = F.cosine_similarity(student_feat, teacher_feat, dim=-1)
        return 1.0 - cos_sim.mean()
