import torch.nn as nn
from torch import Tensor
import torch
import torch.nn.functional as F


class Loss3(nn.Module):
    def __init__(self, reduction: str = 'none') -> None:
        super(Loss3, self).__init__()
        self.reduction = reduction

    def forward(self, input: Tensor, target: Tensor) -> Tensor:
        # input_shape is (n_batch, n_label)
        # target_shape is (n_batch,)
        target_one_hot = F.one_hot(target, num_classes=input.shape[-1])
        right_term = nn.Softmax(dim=1)(2 * input) + 2 * target_one_hot

        left_term = nn.Softmax(dim=1)(2 * torch.exp(input) * input)
        left_term = nn.Softmax(dim=1)(-left_term)

        loss = left_term * right_term
        loss = torch.sum(loss, dim=1)
        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        else:
            return loss  # No reduction