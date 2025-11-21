import numpy as np
import torch
import torch.nn as nn

from .base import Attack, LabelMixin

# from .utils import batch_clamp
from .utils import is_float_or_torch_tensor
from .set_utils import rand_init_delta_k
from .set_utils import clamp
from .set_utils import normalize_by_pnorm_k
from .set_utils import clamp_by_pnorm_k
from .utils import Tchebycheff_scalarize


def perturb_iterative_k(x, y, K, predict, nb_iter, eps, eps_iter, loss_fns, minimize, ord, clip_min, clip_max, delta_init, z_ref, p_ref, z_ref_adapt):
    """
    Iterative perturbed inputs with K solutions.
    x (torch.Tensor): input tensor. Shape: (N, C, H, W)
    y (torch.Tensor): label tensor. Shape: (N)
    K (int): number of solutions in a set.
    predict (nn.Module): forward pass function.
    nb_iter (int): number of iterations.
    eps (float): maximum distortion.
    eps_iter (float): attack step size.
    loss_fns (list of nn.Module): list of loss functions.
    minimize (bool): whether to minimize or maximize the loss.
    ord (int): the order of maximum distortion (inf or 2).
    clip_min (float): mininum value per input dimension.
    clip_max (float): maximum value per input dimension.
    delta_init (torch.Tensor): (optional) tensor contains the random initialization. Shape: (K, N, C, H, W)
    """
    if delta_init is not None:
        deltas = delta_init
    else:
        deltas = torch.zeros((K, *x.shape), device=x.device)
    x_K = x.unsqueeze(0)
    y_K = y.unsqueeze(0).expand(K, -1)  # Shape: (K, N, 1)

    deltas.requires_grad_()
    for ii in range(nb_iter):
        x_K_adv = x_K + deltas
        x_K_adv_flatten = x_K_adv.view(-1, *x_K_adv.shape[2:])
        outputs = predict(x_K_adv_flatten)  # Shape: (K x N, C)
        outputs_K = outputs.view(K, -1, outputs.shape[1])  # Shape: (K, N, C)
        final_loss = Tchebycheff_scalarize(
            loss_fns, outputs_K, y_K, z_ref, p_ref, z_ref_adapt
        )
        if minimize:
            final_loss = -final_loss
        final_loss = final_loss.mean()
        final_loss.backward()

        if ord == np.inf:
            grad_sign = deltas.grad.data.sign()
            deltas.data = deltas.data + eps_iter*grad_sign
            deltas.data = clamp(deltas.data, -eps, eps)
            deltas.data = clamp(x_K.data + deltas.data,
                                clip_min, clip_max) - x_K.data
        elif ord == 2:
            grad = deltas.grad.data
            grad = normalize_by_pnorm_k(grad)
            deltas.data = deltas.data + eps_iter * grad
            deltas.data = clamp(x_K.data + deltas.data,
                                clip_min, clip_max) - x_K.data
            if eps is not None:
                deltas.data = clamp_by_pnorm_k(deltas.data, ord, eps)
        else:
            error = "Only ord=inf and ord=2 have been implemented"
            raise NotImplementedError(error)
        deltas.grad.data.zero_()
    x_adv = clamp(x_K + deltas, clip_min, clip_max)
    # x_adv = x_K + deltas
    r_adv = x_adv - x_K
    return x_adv, r_adv


class SetPGDAttack(Attack, LabelMixin):
    """
    The set-based projected gradient descent attack (Our work).
    Arguments:
        predict (nn.Module): forward pass function.
        loss_fns (list of nn.Module): list of loss functions.
        K (int): number of solutions in a set. If not specified, K = 1.
        eps (float): maximum distortion.
        nb_iter (int): number of iterations.
        eps_iter (float): attack step size.
        rand_init (bool): (optional) random initialization.    
        clip_min (float): mininum value per input dimension.
        clip_max (float): maximum value per input dimension.
        ord (int): (optional) the order of maximum distortion (inf or 2).
        targeted (bool): if the attack is targeted.
        rand_init_type (str): (optional) random initialization type.
    """

    def __init__(
            self, predict, loss_fns=None, K=1, eps=0.5, nb_iter=40, eps_iter=0.01, rand_init=True, clip_min=0., clip_max=1.,
            ord=2, targeted=False, rand_init_type='uniform', z_ref=None, p_ref=None, z_ref_adapt=False
    ):
        super(SetPGDAttack, self).__init__(
            predict, loss_fns, clip_min, clip_max)
        self.K = K
        self.eps = eps
        self.nb_iter = nb_iter
        self.eps_iter = eps_iter
        self.rand_init = rand_init
        self.rand_init_type = rand_init_type
        self.z_ref = z_ref
        self.p_ref = p_ref
        self.clip_min = clip_min
        self.clip_max = clip_max
        self.ord = ord
        self.targeted = targeted
        self.loss_fns = loss_fns
        self.z_ref_adapt = z_ref_adapt
        if self.loss_fns is None:
            self.loss_fns = nn.ModuleList(
                [nn.CrossEntropyLoss(reduction="sum") for _ in range(K)])
        assert is_float_or_torch_tensor(self.eps_iter)
        assert is_float_or_torch_tensor(self.eps)

    def perturb(self, x, y=None):
        """
        Given examples (x, y), returns their adversarial counterparts with an attack length of eps.
        Arguments:
            x (torch.Tensor): input tensor.
            y (torch.Tensor): label tensor.
                - if None and self.targeted=False, compute y as predicted
                labels.
                - if self.targeted=True, then y must be the targeted labels.
        Returns: 
            torch.Tensor containing perturbed inputs,
            torch.Tensor containing the perturbation    
        """
        x, y = self._verify_and_process_inputs(x, y)

        deltas = torch.zeros((self.K, *x.shape), device=x.device)
        deltas = nn.Parameter(deltas)

        if self.rand_init:
            if self.rand_init_type == 'uniform':
                rand_init_delta_k(
                    deltas, x, self.ord, self.eps, self.clip_min, self.clip_max)
                deltas.data = clamp(
                    x.unsqueeze(0) + deltas.data, min=self.clip_min, max=self.clip_max) - x.unsqueeze(0)
            elif self.rand_init_type == 'normal':
                # initialize as in TRADES
                deltas.data = 0.001 * torch.randn_like(deltas)
            else:
                raise NotImplementedError(
                    'Only rand_init_type=normal and rand_init_type=uniform have been implemented.')
        x_adv, r_adv = perturb_iterative_k(
            x, y, self.K, self.predict, nb_iter=self.nb_iter, eps=self.eps, eps_iter=self.eps_iter, loss_fns=self.loss_fns,
            minimize=(not self.targeted), ord=self.ord, clip_min=self.clip_min, clip_max=self.clip_max, delta_init=deltas, z_ref=self.z_ref, p_ref=self.p_ref, z_ref_adapt=self.z_ref_adapt
        )
        return x_adv.data, r_adv.data
