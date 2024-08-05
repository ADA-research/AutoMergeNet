"""MIT License

Copyright (c) 2021 murufeng

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE."""


import math
from typing import List

import torch
from torch import nn

from automergenet.model.mergenet import MergeNet

from .modules import EPSABlock


class EPSANet(MergeNet):
    def __init__(self, merge_depth: int, merge_strategy: str, num_channels: List[int], layers: List[int], num_classes: int = 1000):
        super().__init__(merge_depth, merge_strategy, 4, num_channels)

        self.inplanes = 64
        self.block = EPSABlock

        #### build mergable net ######

        # (planes, blocks, stride)
        self.block_params = [(64, layers[0], 1), (128, layers[1], 2), (
            256, layers[2], 2), (512, layers[3], 2)]

        if self.merge_depth == 0:
            self.in_branches = nn.Sequential(nn.Conv2d(sum(self.num_channels), 64, kernel_size=7, stride=2, padding=3, bias=False),
                                             nn.BatchNorm2d(64),
                                             nn.ReLU(inplace=True),
                                             nn.MaxPool2d(
                                                 kernel_size=3, stride=2, padding=1),
                                             self._make_layers(
                                                 64, layers[0], stride=1),
                                             self._make_layers(
                                                 128, layers[1], stride=2),
                                             self._make_layers(
                                                 256, layers[2], stride=2),
                                             self._make_layers(
                                                 512, layers[3], stride=2),
                                             nn.AdaptiveAvgPool2d((1, 1)))
            self.out_branches = None

        else:
            self.in_branches = nn.ModuleList()
            for i, n_channels in enumerate(self.num_channels):
                self.inplanes = 64
                branch = []
                branch.append(nn.Conv2d(n_channels, 64, kernel_size=7,
                              stride=2, padding=3, bias=False))
                branch.append(nn.BatchNorm2d(64))
                branch.append(nn.ReLU(inplace=True))
                branch.append(nn.MaxPool2d(kernel_size=3, stride=2, padding=1))

                for j in range(0, self.merge_depth):
                    branch.append(self._make_layers(
                        self.block_params[j][0], self.block_params[j][1], stride=self.block_params[j][2]))
                self.in_branches.append(nn.Sequential(*branch))

            # set number of channels for merge convolution
    
            if self.merge_depth < 4:
                self.merge_conv = self._get_merge_conv(
                    self.block_params[self.merge_depth][0]*2)
            else:
                # no more blocks after merge, just head
                self.merge_conv = self._get_merge_conv(512*self.block.expansion)


            if self.merge_strategy == "concat":
                multiplier = len(self.num_channels)
            else:
                multiplier = 1
            out_branch = []

            if merge_depth < 4:
    
                out_branch.append(self._make_layers(self.block_params[self.merge_depth][0], self.block_params[self.merge_depth]
                                                    [1], stride=self.block_params[self.merge_depth][2], merge_multiplier=multiplier))

                out_branch.extend([self._make_layers(self.block_params[i][0], self.block_params[i][1],
                                                     stride=self.block_params[i][2]) for i in range(self.merge_depth+1, 4)])

            out_branch.append(nn.AdaptiveAvgPool2d((1, 1)))
            self.out_branches = nn.Sequential(*out_branch)

        if self.merge_depth == 4 and self.merge_strategy == "concat":
            self.fc = nn.Linear(512 * self.block.expansion *
                                len(self.num_channels), num_classes)
        else:
            self.fc = nn.Linear(512 * self.block.expansion, num_classes)

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                n = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
                m.weight.data.normal_(0, math.sqrt(2. / n))
            elif isinstance(m, nn.BatchNorm2d):
                m.weight.data.fill_(1)
                m.bias.data.zero_()

    def _make_layers(self, planes: int, num_blocks: int, stride: int = 1, merge_multiplier: int = 1):
        downsample = None
        if stride != 1 or self.inplanes*merge_multiplier != planes * self.block.expansion:

            downsample = nn.Sequential(
                nn.Conv2d(self.inplanes*merge_multiplier, planes * self.block.expansion,
                          kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(planes * self.block.expansion),
            )

        layers = []
        layers.append(self.block(self.inplanes*merge_multiplier,
                      planes, stride, downsample))
        self.inplanes = planes * self.block.expansion
        for i in range(1, num_blocks):

            layers.append(self.block(self.inplanes, planes))

        return nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.merge_depth == 0:
            x = self.in_branches(x)
            x = torch.flatten(x, 1)
            x = self.fc(x)

        else:
            if self.out_branches is None:
                raise ValueError("out_branches is None")
            x_list = self.split_into_branches(x)
            x_list = [branch(x_list[i])
                      for i, branch in enumerate(self.in_branches)]
            x = self.merge_branches(x_list)
            x = self.out_branches(x)
            x = torch.flatten(x, 1)
            x = self.fc(x)
        return x
