from typing import Sequence

from itertools import chain

import torch
import torch.nn as nn
from torchvision import models
from torchvision.models.vgg import cfgs as vgg_cfgs, make_layers as vgg_make_layers

from .utils import normalize_activation


def vgg16_features():
    """`models.vgg16(...).features` with its ImageNet weights, without building the classifier."""
    weights = models.VGG16_Weights.IMAGENET1K_V1
    state = weights.get_state_dict(progress=False, check_hash=True)
    prefix = 'features.'
    features = vgg_make_layers(vgg_cfgs['D'], batch_norm=False)
    features.load_state_dict({key[len(prefix):]: value
                              for key, value in state.items()
                              if key.startswith(prefix)})
    return features


def get_network(net_type: str):
    if net_type != 'vgg':
        raise NotImplementedError("net_type must be 'vgg'.")
    return VGG16()


class LinLayers(nn.ModuleList):
    def __init__(self, n_channels_list: Sequence[int]):
        super(LinLayers, self).__init__([
            nn.Sequential(
                nn.Identity(),
                nn.Conv2d(nc, 1, 1, 1, 0, bias=False)
            ) for nc in n_channels_list
        ])

        for param in self.parameters():
            param.requires_grad = False


class BaseNet(nn.Module):
    def __init__(self):
        super(BaseNet, self).__init__()

        # register buffer
        self.register_buffer(
            'mean', torch.Tensor([-.030, -.088, -.188])[None, :, None, None])
        self.register_buffer(
            'std', torch.Tensor([.458, .448, .450])[None, :, None, None])

    def set_requires_grad(self, state: bool):
        for param in chain(self.parameters(), self.buffers()):
            param.requires_grad = state

    def z_score(self, x: torch.Tensor):
        return (x - self.mean) / self.std

    def forward(self, x: torch.Tensor):
        x = self.z_score(x)

        output = []
        for i, (_, layer) in enumerate(self.layers._modules.items(), 1):
            x = layer(x)
            if i in self.target_layers:
                output.append(normalize_activation(x))
            if len(output) == len(self.target_layers):
                break
        return output


class VGG16(BaseNet):
    def __init__(self):
        super(VGG16, self).__init__()

        self.layers = vgg16_features()
        self.target_layers = [4, 9, 16, 23, 30]
        self.n_channels_list = [64, 128, 256, 512, 512]

        self.set_requires_grad(False)
