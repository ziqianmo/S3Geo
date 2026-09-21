import torch
import torch.nn as nn
import torch.nn.functional as F


class RelationDistillationLoss(nn.Module):
    """
    Relation (ranking) distillation loss for retrieval.

    Aligns the student's pairwise similarity structure with the teacher's
    within each training batch:

        S_student = q_student @ g_student.T    [B, B]
        S_teacher = q_teacher @ g_teacher.T    [B, B]

        L_rel = KL( softmax(S_teacher / τ)  ‖  softmax(S_student / τ) )

    Both query and gallery feature tensors should be L2-normalised before
    being passed to this loss.

    Why pair-wise matters for retrieval
    ------------------------------------
    Feature distillation (point-wise) teaches the student to place each
    embedding near the teacher's absolute position.  Relation distillation
    additionally teaches the student to reproduce the teacher's *relative
    similarity ordering* across batch samples — which directly mirrors what
    Recall@K and mAP measure.

    The soft distribution from the teacher provides "dark knowledge":
    hard negatives that are visually confusable receive higher soft weights,
    giving the student richer gradient signal than the binary ground-truth
    labels used by InfoNCE.

    Temperature τ
    -------------
    Small τ (e.g. 0.05)  → distribution is peaky; forces exact rank copying.
    Large τ (e.g. 0.5)   → distribution is smooth; transfers coarse structure.
    τ = 0.1 is a reasonable default for L2-normalised cosine similarities.
    """

    def __init__(self, temperature: float = 0.1):
        super().__init__()
        self.tau = temperature

    def forward(
        self,
        q_student: torch.Tensor,
        g_student: torch.Tensor,
        q_teacher: torch.Tensor,
        g_teacher: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            q_student: [B, D_s]  L2-normalised student query features.
            g_student: [B, D_s]  L2-normalised student gallery features.
            q_teacher: [B, D_t]  L2-normalised teacher (CLIP) query features.
            g_teacher: [B, D_t]  L2-normalised teacher (CLIP) gallery features.

        Returns:
            Scalar loss ≥ 0.
        """
        # Pairwise cosine similarity matrices  [B, B]
        S_student = q_student @ g_student.T
        S_teacher = q_teacher @ g_teacher.T

        # Teacher soft distribution (detached — teacher is frozen)
        p_teacher = F.softmax(S_teacher.detach() / self.tau, dim=-1)   # [B, B]

        # Student log-softmax (used by F.kl_div)
        log_p_student = F.log_softmax(S_student / self.tau, dim=-1)     # [B, B]

        # KL( p_teacher ‖ p_student ) — "make student look like teacher"
        # F.kl_div(input=log_q, target=p) computes KL(p ‖ q)
        loss = F.kl_div(log_p_student, p_teacher, reduction='batchmean')
        return loss
