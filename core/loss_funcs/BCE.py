import torch.nn as nn
from torch import Tensor
import torch


class BCELoss(nn.Module):
    def __init__(self, reduction: str = 'none') -> None:
        super(BCELoss, self).__init__()
        self.reduction = reduction

    def forward(self, input: Tensor, target: Tensor) -> Tensor:
        # input_shape is (n_batch, n_label)
        # target_shape is (n_batch,)

        prob = nn.Softmax(dim=-1)(input)

        max_prob = prob.clone()
        max_prob[range(max_prob.shape[0]), target] = float(
            '-inf')

        target_prob = prob[range(prob.shape[0]), target]
        second_max_prob = 1 - max_prob.max(dim=1)[0]
        multiple_res = target_prob*second_max_prob

        # adding a small number to avoid log(0)
        loss = -torch.log(multiple_res+1e-8)
        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        else:
            return loss  # No reduction