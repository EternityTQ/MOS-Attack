import torch
from torch import nn


class FederatedClient(nn.Module):
    """Lightweight adapter to expose a ``predict`` API for federated clients.

    The wrapper ensures that inputs are moved onto the same device used by
    ``AutoSetPGDAttack`` so that forward passes return logits on the expected
    accelerator.
    """

    def __init__(self, model: nn.Module, device: torch.device | None = None):
        super().__init__()
        self.model = model
        self.device = device or self._infer_model_device()

    def _infer_model_device(self) -> torch.device:
        """Infer the device from parameters or buffers, defaulting to CPU."""
        try:
            return next(self.model.parameters()).device
        except StopIteration:
            pass

        buffers = list(self.model.buffers())
        if buffers:
            return buffers[0].device

        return torch.device("cpu")

    def _move_to_device(self, x: torch.Tensor) -> torch.Tensor:
        """Move input to the adapter's device if needed."""
        if self.device is None:
            return x
        return x.to(self.device)

    def predict(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass that aligns the input device with the attack device."""
        x = self._move_to_device(x)
        return self.model(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.predict(x)
