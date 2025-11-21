import torch.nn as nn
from torch import Tensor
import torch


class Loss1(nn.Module):
    def __init__(self, reduction: str = 'none') -> None:
        super(Loss1, self).__init__()
        self.reduction = reduction

    def forward(self, input: Tensor, target: Tensor) -> Tensor:
        # input_shape is (n_batch, n_label)
        # target_shape is (n_batch,)
        prob = nn.Softmax(dim=-1)(input)
        divide_res = prob / prob.max(dim=-1, keepdim=True)[0]

        loss = 10 * divide_res
        loss = torch.exp(loss)
        loss = torch.sum(loss, dim=-1)

        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        else:
            return loss  # No reduction