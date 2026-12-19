"""Losses.

ce(logits, y, label_smoothing)
distill(student, teacher, y, alpha, T):  L = (1-a)*CE(student, y) + a * T^2 * KL( softmax(t/T) || softmax(s/T) )
  `mask` (per sample, 0/1) switches the KD term off for clips without teacher logits (a -> 0 for them).
Both are computed in float32 even under autocast.
"""
import torch
import torch.nn.functional as F


def ce(logits, y, label_smoothing=0.0, reduction="mean"):
    return F.cross_entropy(logits.float(), y, label_smoothing=label_smoothing, reduction=reduction)


def kd_kl(student_logits, teacher_logits, T=4.0):
    """per-sample T^2 * KL(p_t || p_s) with temperature T."""
    ls = F.log_softmax(student_logits.float() / T, dim=-1)
    lt = F.log_softmax(teacher_logits.float() / T, dim=-1)
    return F.kl_div(ls, lt, log_target=True, reduction="none").sum(-1) * (T * T)


def distill(student_logits, teacher_logits, y, alpha=0.5, T=4.0, label_smoothing=0.0, mask=None):
    c = ce(student_logits, y, label_smoothing, reduction="none")
    k = kd_kl(student_logits, teacher_logits, T)
    a = torch.full_like(c, alpha) if mask is None else alpha * mask.float()
    return ((1 - a) * c + a * k).mean()
