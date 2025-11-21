import numpy as np
import time
import torch
import math
from .apgd import AutoPGDAttack
from .utils import Tchebycheff_scalarize, compute_loss_matrix


class AutoSetPGDAttack(AutoPGDAttack):
    def __init__(
            self,
            predict, loss_fn=None, K=1, z_ref=None, p_ref=None,
            norm='Linf', eps=0.3, n_iter=40, n_restarts=1, eot_iter=1, rho=.75, targeted=False,
            device=None, seed=None, verbose=False
    ):
        super().__init__(
            predict, loss_fn=loss_fn,
            norm=norm, eps=eps, n_iter=n_iter, n_restarts=n_restarts, eot_iter=eot_iter, rho=rho, targeted=targeted,
            device=device, seed=seed, verbose=verbose
        )
        self.m = len(loss_fn)
        self.K = K
        self.z_ref = z_ref
        self.p_ref = p_ref

    def init_hyperparam(self, x):
        if self.device is None:
            self.device = x.device
        self.orig_dim = list(x.shape[1:])
        self.ndims = len(self.orig_dim)
        if self.seed is None:
            self.seed = time.time()

    def perturb(self, x, y=None):
        self.init_hyperparam(x)

        # In case x,y are not input in a batch
        if not y is None and len(y.shape) == 0:
            x.unsqueeze_(0)
            y.unsqueeze_(0)

        x = x.detach().clone().float().to(self.device)

        y_pred = self.model(x).max(1)[1]
        if y is None:
            # y_pred = self.predict(x).max(1)[1]
            y = y_pred.detach().clone().long().to(self.device)
        else:
            y = y.detach().clone().long().to(self.device)

        adv = x.clone()
        adv = x.unsqueeze(0)
        adv = adv.repeat(self.K, 1, 1, 1, 1)

        if not self.targeted:
            acc = y_pred == y
        else:
            acc = y_pred != y

        loss = -1e10 * torch.ones_like(acc).float()
        if self.verbose:
            print('-------------------------- ',
                  'running {}-attack with epsilon {:.5f}'.format(
                      self.norm, self.eps),
                  '--------------------------')
            print('initial accuracy: {:.2%}'.format(acc.float().mean()))

        startt = time.time()
        torch.random.manual_seed(self.seed)
        torch.cuda.random.manual_seed(self.seed)
        for counter in range(self.n_restarts):
            ind_to_fool = acc.nonzero().squeeze()

            if len(ind_to_fool.shape) == 0:
                ind_to_fool = ind_to_fool.unsqueeze(0)

            if ind_to_fool.numel() != 0:
                x_to_fool = x[ind_to_fool].clone()
                y_to_fool = y[ind_to_fool].clone()

                res_curr = self.attack_single_run(x_to_fool, y_to_fool)
                best_curr, acc_curr, loss_curr, adv_curr = res_curr
                ind_curr = (acc_curr == 0).nonzero().squeeze()

                acc[ind_to_fool[ind_curr]] = 0
                adv[:, ind_to_fool[ind_curr]] = adv_curr[:, ind_curr].clone()
                if self.verbose:
                    print('restart {} - robust accuracy: {:.2%}'.format(
                        counter, acc.float().mean()),
                        '- cum. time: {:.1f} s'.format(
                            time.time() - startt))
        return adv

    def acc_multiple_set(self, set_label, y):
        acc = set_label == y.unsqueeze(dim=0)
        acc = torch.logical_not(acc)
        acc = torch.any(acc, dim=0)
        acc = torch.logical_not(acc)
        return acc

    def attack_single_run(self, x, y, x_init=None):
        if len(x.shape) < self.ndims:
            x = x.unsqueeze(0)
            y = y.unsqueeze(0)

        set_shape = [self.K] + [*x.shape]
        if self.norm == 'Linf':
            t = 2 * torch.rand(set_shape).to(self.device).detach() - 1
            x_adv = x + self.eps * \
                torch.ones_like(x).detach() * self.normalize_last_three_dims(t)
        elif self.norm == 'L2':
            t = torch.randn(set_shape).to(self.device).detach()
            x_adv = x + self.eps * \
                torch.ones_like(x).detach() * self.normalize_last_three_dims(t)
        else:
            raise NotImplementedError

        if not x_init is None:
            x_adv = x_init.clone()

        x_adv = x_adv.clamp(0., 1.)
        x_best = x_adv.clone()
        x_best_adv = x_adv.clone()
        loss_steps = torch.zeros([self.n_iter, x.shape[0]]
                                 ).to(self.device)
        loss_best_steps = torch.zeros([self.n_iter + 1, x.shape[0]]
                                      ).to(self.device)
        acc_steps = torch.zeros_like(loss_best_steps)

        y_K = y.unsqueeze(0).expand(self.K, -1)
        x_adv.requires_grad_()
        grad = torch.zeros_like(x_adv)
        for _ in range(self.eot_iter):
            with torch.enable_grad():
                x_adv_flatten = x_adv.view(-1, *x_adv.shape[2:])
                logits_flatten = self.model(x_adv_flatten)
                logits = logits_flatten.view(
                    self.K, -1, logits_flatten.shape[-1])
                loss_indiv, loss_max = Tchebycheff_scalarize(
                    self.loss_fn, logits, y_K, self.z_ref, self.p_ref
                )
                loss_indiv = -loss_indiv
                loss = loss_indiv.sum()
            grad += torch.autograd.grad(loss, [x_adv])[0].detach()
        grad /= float(self.eot_iter)
        grad_best = grad.clone()

        acc = logits_flatten.detach().max(1)[1]
        acc = acc.view(self.K, -1)
        acc = self.acc_multiple_set(acc, y)

        acc_steps[0] = acc + 0
        loss_best = loss_indiv.detach().clone()

        alpha = 2.
        # Step size should be 1 N 1 1 1
        step_size = alpha * self.eps * torch.ones([1, set_shape[1], *(
            [1] * (len(set_shape) - 2))]).to(self.device).detach()
        x_adv_old = x_adv.clone()

        k = self.n_iter_2 + 0
        counter3 = 0

        loss_best_last_check = loss_best.clone()
        reduced_last_check = torch.ones_like(loss_best)

        for i in range(self.n_iter):
            with torch.no_grad():
                x_adv = x_adv.detach()
                grad2 = x_adv - x_adv_old
                x_adv_old = x_adv.clone()

                a = 0.75 if i > 0 else 1.0
                if self.norm == 'Linf':
                    x_adv_1 = x_adv + step_size * torch.sign(grad)
                    x_adv_1 = torch.clamp(torch.min(torch.max(x_adv_1,
                                                              x - self.eps), x + self.eps), 0.0, 1.0)
                    x_adv_1 = torch.clamp(torch.min(torch.max(
                        x_adv + (x_adv_1 - x_adv) * a + grad2 * (1 - a),
                        x - self.eps), x + self.eps), 0.0, 1.0)
                elif self.norm == 'L2':
                    x_adv_1 = x_adv + step_size * \
                        self.normalize_last_three_dims(grad)
                    x_adv_1 = torch.clamp(
                        x + self.normalize_last_three_dims(x_adv_1 - x) * torch.min(
                            self.eps * torch.ones_like(x).detach(),
                            self.L2_norm_last_three_dims(
                                x_adv_1 - x, keepdim=True)
                        ), 0.0, 1.0)
                    x_adv_1 = x_adv + (x_adv_1 - x_adv) * a + grad2 * (1 - a)
                    x_adv_1 = torch.clamp(
                        x + self.normalize_last_three_dims(x_adv_1 - x) * torch.min(
                            self.eps * torch.ones_like(x).detach(),
                            self.L2_norm_last_three_dims(
                                x_adv_1 - x, keepdim=True)
                        ), 0.0, 1.0)
                x_adv = x_adv_1 + 0.

            # get gradient
            x_adv.requires_grad_()
            grad = torch.zeros_like(x_adv)

            for _ in range(self.eot_iter):
                with torch.enable_grad():
                    x_adv_flatten = x_adv.view(-1, *x_adv.shape[2:])
                    logits_flatten = self.model(x_adv_flatten)
                    logits = logits_flatten.view(
                        self.K, -1, logits_flatten.shape[-1])
                    loss_indiv, loss_max = Tchebycheff_scalarize(
                        self.loss_fn, logits, y_K, self.z_ref, self.p_ref
                    )
                    loss_indiv = -loss_indiv
                    loss = loss_indiv.sum()
                grad += torch.autograd.grad(loss, [x_adv])[0].detach()
            grad /= float(self.eot_iter)

            pred = logits_flatten.detach().max(1)[1]
            pred = pred.view(self.K, -1)
            pred = self.acc_multiple_set(pred, y)
            acc = torch.min(acc, pred)
            acc_steps[i + 1] = acc + 0
            ind_pred = (pred == 0).nonzero().squeeze()
            x_best_adv[:, ind_pred] = x_adv[:, ind_pred] + 0.
            if self.verbose:
                str_stats = ''
                print('[m] iteration: {} - best loss: {:.6f} - robust accuracy: {:.2%}{}'.format(
                    i, loss_best.sum(), acc.float().mean(), str_stats))

            # check step size
            with torch.no_grad():
                y1 = loss_indiv.detach().clone()
                loss_steps[i] = y1 + 0
                ind = (y1 > loss_best).nonzero().squeeze()
                x_best[:, ind] = x_adv[:, ind].clone()

                grad_best[:, ind] = grad[:, ind].clone()
                loss_best[ind] = y1[ind] + 0
                loss_best_steps[i + 1] = loss_best + 0

                counter3 += 1

                if counter3 == k:
                    fl_oscillation = self.check_oscillation(
                        loss_steps, i, k, loss_best, k3=self.rho
                    )
                    fl_reduce_no_impr = (1. - reduced_last_check) * (
                        loss_best_last_check >= loss_best).float()
                    fl_oscillation = torch.max(
                        fl_oscillation, fl_reduce_no_impr)
                    reduced_last_check = fl_oscillation.clone()
                    loss_best_last_check = loss_best.clone()

                    if fl_oscillation.sum() > 0:
                        ind_fl_osc = (fl_oscillation > 0).nonzero().squeeze()
                        step_size[:, ind_fl_osc] /= 2.0
                        n_reduced = fl_oscillation.sum()

                        x_adv[:, ind_fl_osc] = x_best[:, ind_fl_osc].clone()
                        grad[:, ind_fl_osc] = grad_best[:, ind_fl_osc].clone()

                    k = max(k - self.size_decr, self.n_iter_min)

                    counter3 = 0

        return (x_best, acc, loss_best, x_best_adv)

    def check_oscillation(self, x, j, k, y5, k3=0.75):
        t = torch.zeros(x.shape[1]).to(self.device)
        for counter5 in range(k):
            t += (x[j - counter5] > x[j - counter5 - 1]).float()

        return (t <= k * k3 * torch.ones_like(t)).float()
