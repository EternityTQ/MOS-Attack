import torch
import torch.nn as nn
from torch import Tensor

class WeightedLoss(nn.Module):
    def __init__(
            self, loss_list, pref_vec, reduction: str = 'none'
    ) -> None:
        super(WeightedLoss, self).__init__()
        self.reduction = reduction
        self.loss_list = nn.ModuleList(loss_list)
        self.pref_vec = pref_vec

    def forward(self, input: Tensor, target: Tensor) -> Tensor:
        # input_shape is (n_batch, n_label)
        # target_shape is (n_batch,)
        # calculate all losses
        loss_accumulate = torch.zeros((len(self.loss_list), input.shape[0]), dtype=torch.float, device=input.device)
        for loss_func_i in range(len(self.loss_list)):
            loss_accumulate[loss_func_i] = self.loss_list[loss_func_i](input, target)
        # compute the weighted sum
        loss = loss_accumulate * self.pref_vec.unsqueeze(1)
        loss = loss.sum(dim=0)

        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        else:
            return loss  # No reduction