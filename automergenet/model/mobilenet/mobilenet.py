"""BSD 3-Clause License

Copyright (c) Soumith Chintala 2016, 
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

* Redistributions of source code must retain the above copyright notice, this
  list of conditions and the following disclaimer.

* Redistributions in binary form must reproduce the above copyright notice,
  this list of conditions and the following disclaimer in the documentation
  and/or other materials provided with the distribution.

* Neither the name of the copyright holder nor the names of its
  contributors may be used to endorse or promote products derived from
  this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE."""


from functools import partial
from typing import Callable, List, Optional

import torch
from torch import Tensor, nn

from automergenet.model.mergenet import MergeNet

from .utils import ConvBNActivation, InvertedResidual, InvertedResidualConfig


class MobileNetV3(MergeNet):

    def __init__(
            self,
            merge_depth: int,
            merge_strategy: str,
            num_channels: List[int],
            num_classes: int = 1000,
            block: Optional[Callable[..., nn.Module]] = None,
            norm_layer: Optional[Callable[..., nn.Module]] = None,
    ) -> None:
        """
        MobileNet V3 main class
        Args:
            inverted_residual_setting (List[InvertedResidualConfig]): Network structure
            last_channel (int): The number of channels on the penultimate layer
            num_classes (int): Number of classes
            block (Optional[Callable[..., nn.Module]]): Module specifying inverted residual building block for mobilenet
            norm_layer (Optional[Callable[..., nn.Module]]): Module specifying the normalization layer to use
        """
        super().__init__(merge_depth, merge_strategy, 11, num_channels)

        # MOBILENET SMALL SETUP

        reduce_divider = 1
        dilation = 1
        width_mult = 1.0

        bneck_conf = partial(InvertedResidualConfig, width_mult=width_mult)
        adjust_channels = partial(
            InvertedResidualConfig.adjust_channels, width_mult=width_mult)

        inverted_residual_setting = [
            bneck_conf(16, 3, 16, 16, True, "RE", 2, 1),  # C1
            bneck_conf(16, 3, 72, 24, False, "RE", 2, 1),  # C2
            bneck_conf(24, 3, 88, 24, False, "RE", 1, 1),
            bneck_conf(24, 5, 96, 40, True, "HS", 2, 1),  # C3
            bneck_conf(40, 5, 240, 40, True, "HS", 1, 1),
            bneck_conf(40, 5, 240, 40, True, "HS", 1, 1),
            bneck_conf(40, 5, 120, 48, True, "HS", 1, 1),
            bneck_conf(48, 5, 144, 48, True, "HS", 1, 1),
            bneck_conf(48, 5, 288, 96 // reduce_divider,
                       True, "HS", 2, dilation),  # C4
            bneck_conf(96 // reduce_divider, 5, 576 // reduce_divider,
                       96 // reduce_divider, True, "HS", 1, dilation),
            bneck_conf(96 // reduce_divider, 5, 576 // reduce_divider,
                       96 // reduce_divider, True, "HS", 1, dilation),
        ]
        last_channel = adjust_channels(1024 // reduce_divider)  # C5

        if block is None:
            block = InvertedResidual

        if norm_layer is None:
            norm_layer = partial(nn.BatchNorm2d, eps=0.001, momentum=0.01)

        if self.merge_depth == 0:
            layers: List[nn.Module] = []

            # building first layer
            firstconv_output_channels = inverted_residual_setting[0].input_channels
            layers.append(
                ConvBNActivation(
                    len(self.num_channels), 
                    firstconv_output_channels, 
                    kernel_size=3, 
                    stride=2, 
                    norm_layer=norm_layer,
                    activation_layer=nn.Hardswish
                ))

            # building inverted residual blocks
            for cnf in inverted_residual_setting:
                layers.append(block(cnf, norm_layer))

            # building last several layers
            lastconv_input_channels = inverted_residual_setting[-1].out_channels
            lastconv_output_channels = 6 * lastconv_input_channels
            layers.append(
                ConvBNActivation(
                    lastconv_input_channels, 
                    lastconv_output_channels, 
                    kernel_size=1,
                    norm_layer=norm_layer, 
                    activation_layer=nn.Hardswish
                ))
            self.features = nn.Sequential(*layers)
            self.in_branches = None
            self.out_branches = None
        else:
            # building first layer
            self.features = None
            firstconv_output_channels = inverted_residual_setting[0].input_channels

            self.in_branches = nn.ModuleList()

            for i, n_channels in enumerate(self.num_channels):
                branch = []
                branch.append(
                    ConvBNActivation(
                        n_channels, 
                        firstconv_output_channels, 
                        kernel_size=3, 
                        stride=2, 
                        norm_layer=norm_layer,
                        activation_layer=nn.Hardswish
                        ))

                # careful with ranges
                for j in range(0, self.merge_depth):
                    branch.append(
                        block(inverted_residual_setting[j], norm_layer))
                self.in_branches.append(nn.Sequential(*branch))

            self.merge_conv = self._get_merge_conv( inverted_residual_setting[merge_depth-1].out_channels)
            
            if self.merge_strategy == "concat":
                n_merged_channels = inverted_residual_setting[merge_depth-1].out_channels
                if self.merge_depth < 11:
                    inverted_residual_setting[merge_depth].input_channels = adjust_channels(
                        n_merged_channels*len(self.num_channels))

            out_branch = []

            for j in range(self.merge_depth, len(inverted_residual_setting)):
                out_branch.append(
                    block(inverted_residual_setting[j], norm_layer))

            # building last several layers
            if self.merge_depth == 11 and self.merge_strategy == "concat":
                lastconv_input_channels = inverted_residual_setting[-1].out_channels*len(
                    self.num_channels)
            else:
                lastconv_input_channels = inverted_residual_setting[-1].out_channels
            lastconv_output_channels = 6 * lastconv_input_channels
            out_branch.append(
                ConvBNActivation(
                    lastconv_input_channels, 
                    lastconv_output_channels, 
                    kernel_size=1,
                    norm_layer=norm_layer, 
                    activation_layer=nn.Hardswish
                ))
            self.out_branches = nn.Sequential(*out_branch)

        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Linear(lastconv_output_channels, last_channel),
            nn.Hardswish(inplace=True),
            nn.Dropout(p=0.2, inplace=True),
            nn.Linear(last_channel, num_classes),
        )

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.zeros_(m.bias)

    def _forward_impl(self, x: Tensor) -> Tensor:
        if self.merge_depth == 0 and self.features is not None:
            x = self.features(x)

            x = self.avgpool(x)
            x = torch.flatten(x, 1)

            x = self.classifier(x)

        elif self.merge_depth > 0 \
            and self.in_branches is not None \
            and self.out_branches is not None:
            x_list = self.split_into_branches(x)
            x_list = [branch(x_list[i])
                      for i, branch in enumerate(self.in_branches)]
            x = self.merge_branches(x_list)
            x = self.out_branches(x)
            x = self.avgpool(x)
            x = torch.flatten(x, 1)
            x = self.classifier(x)

        return x

    def forward(self, x: Tensor) -> Tensor:
        return self._forward_impl(x)
