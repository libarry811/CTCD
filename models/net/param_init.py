# Copyright (c) 2022 PaddlePaddle Authors. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import torch.nn as nn
from torch.nn.init import kaiming_normal_, constant_


def normal_init(param, *args, **kwargs):
    """
    Initialize parameters with a normal distribution.

    Args:
        param (Tensor): The tensor that needs to be initialized.

    Returns:
        The initialized parameters.
    """

    return nn.init.normal(*args, **kwargs)(param)


def kaiming_normal_init(param, *args, **kwargs):
    """
    Initialize parameters with the Kaiming normal distribution.

    For more information about the Kaiming initialization method, please refer to
        https://arxiv.org/abs/1502.01852

    Args:
        param (Tensor): The tensor that needs to be initialized.

    Returns:
        The initialized parameters.
    """

    return nn.init.kaiming_normal_(*args, **kwargs)(param)


def constant_init(param, *args, **kwargs):
    """
    Initialize parameters with constants.

    Args:
        param (Tensor): The tensor that needs to be initialized.

    Returns:
        The initialized parameters.
    """

    return nn.init.constant(*args, **kwargs)(param)


class KaimingInitMixin:
    """
    A mix-in that provides the Kaiming initialization functionality.

    Examples:

        from torchlayers.custom_models.cd.models.param_init import KaimingInitMixin

        class CustomNet(nn.Module, KaimingInitMixin):
            def __init__(self, num_channels, num_classes):
                super().__init__()
                self.conv = nn.Conv2d(num_channels, num_classes, kernel_size=3, stride=1, padding=0, bias=False)
                self.bn = nn.BatchNorm2d(num_classes)
                self.init_weight()
    """

    def init_weight(self):
        for layer in self.children():
            if isinstance(layer, nn.Conv2d):
                kaiming_normal_(layer.weight)
            elif isinstance(layer, (nn.BatchNorm2d, nn.SyncBatchNorm)):
                constant_(layer.weight, 1)
                constant_(layer.bias, 0)
