import torch 
import torch.nn as nn
import torch.nn.functional as F

class FocalLoss(nn.Module):
    def __init__(
            self, 
            alpha: torch.Tensor = torch.Tensor([1, 1, 1, 1]), 
            gamma: int = 1, 
            size_average: bool = True, 
            ignore_index: int = 255
        ):
        self.alpha = alpha
        self.gamma = gamma
        self.ignore_index = ignore_index
        self.size_average = size_average

    def __call__(
        self, logits: torch.Tensor, labels: torch.Tensor
    ) -> torch.Tensor:
        labels = labels.reshape(-1)
        alpha = self.alpha.to(logits.device)
        log_probs = torch.nn.functional.log_softmax(logits, dim=-1)
        log_probs = log_probs.gather(1, labels.unsqueeze(1)).squeeze(1)
        probs = torch.exp(log_probs)
        focal_factor = torch.pow(1. - probs, self.gamma)
        alpha_factor = alpha[labels]
        focal_loss = -alpha_factor * focal_factor * log_probs
        if self.size_average:
            return focal_loss.mean()
        else:
            return focal_loss.sum()