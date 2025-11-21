import torch.nn as nn
from torch import Tensor
import torch


class DLRLoss(nn.Module):
    def __init__(self, reduction: str = 'none') -> None:
        super(DLRLoss, self).__init__()
        self.reduction = reduction

    def forward(self, input: Tensor, target: Tensor) -> Tensor:
        # input_shape is (n_batch, n_label)
        # target_shape is (n_batch,)
        # Calculate the DLR loss
        max_prob = input.clone()  # Clone input to avoid modifying it
        max_prob[range(max_prob.shape[0]), target] = float(
            '-inf')  # Set target probabilities to -inf
        # Max probability minus target probability
        marginal_loss = max_prob.max(
            dim=1)[0] - input[range(input.shape[0]), target]
        pi_1 = torch.max(input, dim=1)[0]
        pi_3 = torch.sort(input, dim=1, descending=True)[
            0][:, 2]  # Get the third largest digit
        loss = marginal_loss / (pi_1 - pi_3)

        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        else:
            return loss  # No reduction


if __name__ == '__main__':
    # Test the MarginalLoss
    import torch

    # Create a test case
    input_tensor = torch.tensor(
        # Shape: (2, 3)
        [[0.1, 0.2, 0.7], [0.3, 0.4, 0.3]], requires_grad=True)
    target_tensor = torch.tensor([2, 1])  # Shape: (2,)

    # Initialize the MarginalLoss
    loss_fn = DLRLoss(reduction=None)

    # Calculate the loss
    loss = loss_fn(input_tensor, target_tensor)

    # Print the result
    print("Test case loss:", loss)
