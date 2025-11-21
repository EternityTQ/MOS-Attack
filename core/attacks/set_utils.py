import torch
import numpy as np



def clamp_by_pnorm_k(x, p, r):
    """
    Clamp tensor by its norm.
    """
    assert isinstance(p, float) or isinstance(p, int)
    norm = _get_norm_batch_k(x, p)
    if isinstance(r, torch.Tensor):
        assert norm.size() == r.size()
    else:
        assert isinstance(r, float)
    factor = torch.min(r / norm, torch.ones_like(norm))
    # reshape factor
    factor = factor.view(factor.size(0), factor.size(1), 1, 1, 1)
    return factor * x

def _get_norm_batch_k(x, p):
    """
    Returns the Lp norm of batch x.
    """
    k = x.size(0)
    batch_size = x.size(1)
    norm = x.abs().pow(p).view(k*batch_size, -1).sum(dim=1).pow(1. / p)
    return norm.view(k, batch_size)
def clamp(input, min=None, max=None):
    """
    Clamp a tensor by its minimun and maximun values.
    """
    ndim = input.ndimension()
    if min is None:
        pass
    elif isinstance(min, (float, int)):
        input = torch.clamp(input, min=min)
    elif isinstance(min, torch.Tensor):
        if min.ndimension() == ndim - 1 and min.shape == input.shape[1:]:
            input = torch.max(input, min.view(1, *min.shape))
        else:
            assert min.shape == input.shape
            input = torch.max(input, min)
    else:
        raise ValueError("min can only be None | float | torch.Tensor")

    if max is None:
        pass
    elif isinstance(max, (float, int)):
        input = torch.clamp(input, max=max)
    elif isinstance(max, torch.Tensor):
        if max.ndimension() == ndim - 1 and max.shape == input.shape[1:]:
            input = torch.min(input, max.view(1, *max.shape))
        else:
            assert max.shape == input.shape
            input = torch.min(input, max)
    else:
        raise ValueError("max can only be None | float | torch.Tensor")
    return input

def normalize_by_pnorm_k(x, p=2, small_constant=1e-6):
    """
    Normalize gradients for gradient (not gradient sign) attacks.
    Arguments:
        x (torch.Tensor): tensor containing the gradients on the input.
        p (int): (optional) order of the norm for the normalization (1 or 2).
        small_constant (float): (optional) to avoid dividing by zero.
    Returns:
        normalized gradients.
    """
    assert isinstance(p, float) or isinstance(p, int)
    norm = _get_norm_batch_k(x, p)
    norm = torch.max(norm, torch.ones_like(norm) * small_constant)
    norm = norm.view(norm.size(0), norm.size(1), 1, 1, 1)
    return 1. / norm * x

def rand_init_delta_k(deltas, x, ord, eps, clip_min, clip_max):
    """
    Randomly initialize the perturbations for a set of deltas.
    """
    if isinstance(eps, torch.Tensor):
        assert len(eps) == len(deltas)

    if ord == np.inf:
        deltas.data.uniform_(-1, 1)
        deltas.data = eps*deltas.data
    elif ord == 2:
        deltas.data.uniform_(clip_min, clip_max)
        deltas.data = deltas.data - x.unsqueeze(0)  # Broadcasting x
        deltas.data = clamp_by_pnorm_k(deltas.data, ord, eps)
    # elif ord == 1:
    #     ini = laplace.Laplace(
    #         loc=deltas.new_tensor(0), scale=deltas.new_tensor(1))
    #     deltas.data = ini.sample(deltas.data.shape)
    #     deltas.data = normalize_by_pnorm(deltas.data, p=1)
    #     ray = uniform.Uniform(0, eps).sample()
    #     deltas.data *= ray
    #     deltas.data = clamp(x.unsqueeze(0) + deltas.data,
    #                         clip_min, clip_max) - x.unsqueeze(0)
    else:
        error = "Only ord = inf, ord = 1 and ord = 2 have been implemented"
        raise NotImplementedError(error)

    deltas.data = clamp(
        x.unsqueeze(0) + deltas.data, min=clip_min, max=clip_max) - x.unsqueeze(0)
    return deltas.data