from core.attacks.utils import compute_loss_matrix
from core.loss_funcs import DLRLoss, MarginalLoss, BCELoss, Loss1, Loss2, Loss3, Loss4, WeightedLoss
from core.data import get_data_by_id
from core.attacks import PGDAttack, AutoSetPGDAttack, WeightedPGDAttack, AutoPGDAttack
import pickle
import sys
import os
import time
import json
import argparse
import torch.nn.functional as F
from tqdm import tqdm

import numpy as np
import torch
import torch.utils.data as data
import torch.nn as nn
from robustbench import load_model

FILE_PATH = os.path.abspath(__file__)
ABS_PATH = os.path.dirname(FILE_PATH)
ROOT_PATH = ABS_PATH
# append root path to sys path
sys.path.append(ROOT_PATH)


if __name__ == "__main__":
    LOSS_LIST = [nn.CrossEntropyLoss, DLRLoss,
                 MarginalLoss, BCELoss, Loss1, Loss2, Loss3, Loss4]
    # adding arguments
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch_size", type=int, default=20)
    parser.add_argument("--use_cuda", type=bool, default=True)
    parser.add_argument("--dataset", type=str,
                        choices=["cifar10", "imagenet"], default="cifar10")
    parser.add_argument("--model_id", type=str,
                        default="Rade2021Helper_R18_extra")
    parser.add_argument("--model_threat_model", type=str,
                        choices=["L2", "Linf"], default="Linf")
    parser.add_argument(
        "--use_atk", type=str, default="SetAPGD", choices=["APGD", "SetAPGD"]
    )
    parser.add_argument("--n_restarts", type=int, default=5,
                        help="number of restarts for PGD attack")
    parser.add_argument("--loss_num", type=int, default=8)
    parser.add_argument("--K", type=int, default=5)
    parser.add_argument("--atk_eps", type=float, default=8./255)
    parser.add_argument("--atk_type", type=str,
                        choices=["L2", "Linf"], default="Linf")
    parser.add_argument("--atk_steps", type=int, default=50)
    parser.add_argument("--apgd_loss_idx", type=int, default=0)
    parser.add_argument("--setpgd_loss_log", type=bool, default=False)
    parser.add_argument("--results_dir", type=str, default="results",
                        help="directory name for saving results")

    CUDA_AVAILABLE = torch.cuda.is_available()
    args = parser.parse_args()
    use_cuda = args.use_cuda and CUDA_AVAILABLE
    batch_size = args.batch_size

    dataset = args.dataset
    model_id = args.model_id
    model_threat_model = args.model_threat_model

    use_atk = args.use_atk
    n_restarts = args.n_restarts

    loss_num = args.loss_num
    assert loss_num == len(LOSS_LIST)
    K = args.K

    atk_eps = args.atk_eps
    atk_type = args.atk_type
    atk_steps = args.atk_steps

    apgd_loss_idx = args.apgd_loss_idx
    setpgd_loss_log = args.setpgd_loss_log

    print("Running attack Model: {}".format(args.model_id))

    # CFG_PATH = os.path.join(ROOT_PATH, "configs", f"{dataset}.json")
    DATA_PATH = os.path.join(ROOT_PATH, "datasets", dataset)
    MODEL_PATH = os.path.join(ROOT_PATH, "models")

    # with open(CFG_PATH, "r") as f:
    #     cfg = json.load(f)

    # get a model from robustbench
    use_model = load_model(
        model_name=model_id, dataset=dataset, threat_model=model_threat_model, model_dir=MODEL_PATH
    )
    if use_cuda:
        use_model.cuda()

    # Load dataset with different strategies for CIFAR-10 and ImageNet
    if dataset == "cifar10":
        test_set = get_data_by_id(
            dataset, use_train_data=False, data_path=DATA_PATH
        )
    elif dataset == "imagenet":
        # ImageNet returns tensors instead of Dataset object
        x_test, y_test = get_data_by_id(
            dataset, use_train_data=False, data_path=DATA_PATH,
            threat_model=model_threat_model, model_name=model_id
        )
        # Custom Dataset wrapper for ImageNet

        class CustomImageDataset(data.Dataset):
            def __init__(self, x_test, y_test):
                self.x_test = x_test
                self.y_test = y_test

            def __len__(self):
                return len(self.x_test)

            def __getitem__(self, idx):
                image = self.x_test[idx]
                label = self.y_test[idx]
                return image, label

        test_set = CustomImageDataset(x_test, y_test)
    else:
        raise ValueError(f"Unsupported dataset: {dataset}")

    # test_set = torch.utils.data.Subset(test_set, range(11))
    test_loader = data.DataLoader(
        test_set, batch_size=batch_size, shuffle=False, pin_memory=True
    )

    num_m = loss_num
    z_ref = 0. * torch.ones(num_m)
    p_ref = torch.ones(num_m) / num_m
    if use_cuda:
        z_ref = z_ref.cuda()
        p_ref = p_ref.cuda()

    use_loss_list = [LOSS_LIST[i](reduction="none") for i in range(num_m)]

    if use_atk == "APGD":
        attack = AutoPGDAttack(
            predict=use_model, loss_fn=LOSS_LIST[apgd_loss_idx](
                reduction="none"),
            # loss_fn=lambda x, y: -1. * F.cross_entropy(x, y, reduction='none'),
            norm=atk_type, eps=atk_eps, n_iter=atk_steps, n_restarts=n_restarts, eot_iter=1, rho=.75, targeted=False,
            device=None, seed=None, verbose=False
        )
    elif use_atk == "SetAPGD":
        attack = AutoSetPGDAttack(
            predict=use_model, loss_fn=use_loss_list, K=K, z_ref=z_ref, p_ref=p_ref,
            norm=atk_type, eps=atk_eps, n_iter=atk_steps, n_restarts=1, eot_iter=1, rho=.75, targeted=False,
            device=None, seed=None, verbose=False
        )
    else:
        raise ValueError("use_atk must be either PGD, Weighted, or SetAPGD")

    RES_PATH = os.path.join(ROOT_PATH, args.results_dir)
    time_stamp = time.strftime("%Y%m%d-%H%M%S")

    # Directory structure: atk_type / atk_steps / algorithm / config
    if use_atk == "APGD":
        config_folder = f"n_restarts{n_restarts}_LossIdx{apgd_loss_idx}"
    else:  # SetAPGD
        config_folder = f"n_restarts{n_restarts}_K{K}_LossNum{loss_num}"
    full_res_path = os.path.join(
        RES_PATH, atk_type, args.dataset, f"steps{atk_steps}", use_atk, config_folder)
    full_res_file = os.path.join(
        full_res_path, "{}_{}.txt".format(model_id, time_stamp))
    res_dict = {
        "loss_num": loss_num,
        "K": K,
        "atk_eps": atk_eps,
        "atk_type": atk_type,
        "atk_steps": atk_steps,
        "n_restarts": n_restarts
    }

    tqdm_bar = tqdm(test_loader)
    total_atk_success = 0
    t0 = time.time()
    loss_matrix_list = []
    for i, (img, label) in enumerate(tqdm_bar):
        if use_cuda:
            img = img.cuda()
            label = label.cuda()
        this_batch_size = img.shape[0]

        adv_img = attack.perturb(img, label)

        with torch.no_grad():
            if not use_atk == "SetAPGD":
                adv_img = adv_img.unsqueeze(0)

            adv_delta = adv_img - img.unsqueeze(0)

            adv_img_flatten = adv_img.view(-1, *adv_img.shape[2:])

            adv_out = use_model(adv_img_flatten)
            if use_atk == "SetAPGD" and setpgd_loss_log:
                adv_out_reshape = adv_out.view(-1,
                                               this_batch_size, *adv_out.shape[1:])
                loss_matrix = compute_loss_matrix(
                    use_loss_list,
                    adv_out_reshape,
                    label.unsqueeze(0).expand(K, -1)
                )
                loss_matrix_list.append(loss_matrix)
            adv_label = adv_out.argmax(dim=1)
            adv_label = adv_label.view(-1, this_batch_size)
            adv_correct = adv_label == label.unsqueeze(dim=0)
            adv_success = torch.logical_not(adv_correct)
            adv_success = torch.any(adv_success, dim=0)
            total_atk_success += torch.sum(adv_success).item()
    print("Attack success rate: {}".format(total_atk_success / len(test_set)))

    t_finish = time.time()
    res_dict["run_time"] = t_finish - t0

    # Save the results
    if not os.path.exists(full_res_path):
        os.makedirs(full_res_path)
    if setpgd_loss_log:
        loss_matrix_list = torch.concatenate(loss_matrix_list, dim=2)
        loss_matrix_np = loss_matrix_list.cpu().numpy()
        full_res_loss_file = os.path.join(
            full_res_path, "{}_{}.pkl".format(model_id, time_stamp))
        with open(full_res_loss_file, "wb") as f:
            pickle.dump(loss_matrix_np, f)
    with open(full_res_file, "w") as f:
        for key in res_dict:
            f.write("{}\t{}\n".format(key, res_dict[key]))

        f.write("Attack success rate: {}\n".format(
            total_atk_success / len(test_set)))
