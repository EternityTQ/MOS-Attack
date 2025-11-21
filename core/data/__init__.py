
import os

import os
import torch
import re
import numpy as np

from tqdm import tqdm
from torchvision import datasets, transforms

from robustbench.loaders import CustomImageFolder
from robustbench.data import PREPROCESSINGS
from robustbench.model_zoo import model_dicts as all_models
from robustbench.model_zoo.enums import BenchmarkDataset, ThreatModel


FILE_PATH = os.path.dirname(os.path.abspath(__file__))
ROOT_PATH = os.path.join(FILE_PATH, "..")
MNIST_PATH = '{}/datasets/mnist'.format(ROOT_PATH)
CIFAR10_PATH = '{}/datasets/cifar10'.format(ROOT_PATH)
IMAGENET_PATH = '{}/datasets/ImageNet-val'.format(ROOT_PATH)


def get_data_by_id(
        dataset_name, use_train_data=False, data_path=None,
        threat_model='Linf', model_name='Standard' # required by imagenet
):
    cifar10_path = CIFAR10_PATH
    mnist_path = MNIST_PATH
    imagenet_path = IMAGENET_PATH
    if dataset_name == 'cifar10':
        transform = transforms.Compose([transforms.ToTensor()])
        test_set = datasets.CIFAR10(
            root=cifar10_path if data_path is None else data_path,
            train=use_train_data, download=True, transform=transform)
    elif dataset_name == 'imagenet':
        prepr = all_models[BenchmarkDataset("imagenet")][
            ThreatModel(threat_model)
        ][model_name]["preprocessing"]
        dataset = CustomImageFolder(
            data_path,
            transform=PREPROCESSINGS[prepr],
        )
        x_test = list()
        y_test = list()

        indices = [i for i in range(5000)]
        for index in indices:
            x, y, _ = dataset.__getitem__(index)
            x_test.append(x.unsqueeze(0))
            y_test.append(y)

        x_test = torch.vstack(x_test)
        y_test = torch.tensor(y_test).type(torch.long)

        return x_test, y_test

    elif dataset_name == 'mnist':
        transform = None
        test_set = datasets.MNIST(
            root=mnist_path if data_path is None else data_path, train=use_train_data, download=True,
            transform=transform)
    else:
        raise NotImplementedError("Dataset not supported")

    return test_set
