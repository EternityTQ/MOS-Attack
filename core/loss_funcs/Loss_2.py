import torch.nn as nn
from torch import Tensor
import torch


class Loss2(nn.Module):
    def __init__(self, reduction: str = 'none') -> None:
        super(Loss2, self).__init__()
        self.reduction = reduction

    def forward(self, input: Tensor, target: Tensor) -> Tensor:
        # input_shape is (n_batch, n_label)
        # target_shape is (n_batch,)

        inner_term = nn.Softmax(dim=-1)(5*input)
        inner_term = nn.Softmax(dim=-1)(input + 2 * inner_term)
        loss = - inner_term.max(dim=1)[0]
        loss = torch.exp(loss)


        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        else:
            return loss  # No reduction