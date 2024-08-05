"""
January 2023

This file contains the model search space for data fusion nas.
based on: https://github.com/danfenghong/IEEE_TGRS_MDL-RS"""
import torch
from torch import nn

from .modules import ConvBlock
from .heads import ClassificationHead

from automergenet.model.mergenet import MergeNet


class FusionNet(MergeNet):
    """DataFusion model for NAS using Raytune.
    Implements merging at different depths."""

    def __init__(self, merge_depth, merge_strategy, num_channels, head_dropout=0.4, layers_out_channels=15, num_head_nodes=70,num_classes=2):
        """Initialize the model.
        inputs:
            num_channels: list of number of channels in each input"""

        super().__init__(merge_depth, merge_strategy, 6, num_channels)

        self.num_classes = num_classes

        self.layers_out_channels = layers_out_channels
        self.num_nodes = num_head_nodes
        self.dropout = head_dropout

        self.block_params = [(1, 16, 1, "False"), (16, 32, 1, "max"), (32, 64, 3, "False"),
                             (64, 128, 1, "max"), (128, 128, 3, "False"), (128, 64, 1, "avg")]

        if self.merge_depth == 0:
            self.in_branches = nn.Sequential(
                # merge 1: marge after this
                ConvBlock(sum(self.num_channels), 16, 3, "False"),
                ConvBlock(*self.block_params[1]),
                ConvBlock(*self.block_params[2]),
                ConvBlock(*self.block_params[3]),
                ConvBlock(*self.block_params[4]),
                ConvBlock(*self.block_params[5]),
                nn.Conv2d(64, self.layers_out_channels,
                          (1, 1), padding='same'),
            )

        else:
            self.in_branches = nn.ModuleList()
            for n_channels in self.num_channels:
                branch = []
                branch.append(ConvBlock(n_channels, 16, 3, "False"))
                for j in range(1, self.merge_depth):
                    branch.append(ConvBlock(*self.block_params[j]))
                self.in_branches.append(nn.Sequential(*branch))

            out_branch = []
            if self.merge_strategy == "concat":
                multiplier = len(self.num_channels)
            else:
                multiplier = 1

            if self.merge_depth == 6:
                n_channels = 64*multiplier
                self.merge_conv = self._get_merge_conv(n_channels)
            else:
                self.merge_conv = self._get_merge_conv(
                    self.block_params[self.merge_depth][0])
                n_channels = 64
                out_branch.append(
                    ConvBlock(
                        self.block_params[self.merge_depth][0]*multiplier,
                        self.block_params[self.merge_depth][1],
                        self.block_params[self.merge_depth][2],
                        self.block_params[self.merge_depth][3]
                    ))
                out_branch.extend([ConvBlock(*self.block_params[i])
                                  for i in range(self.merge_depth+1, len(self.block_params))])

            out_branch.append(
                nn.Conv2d(n_channels, self.layers_out_channels, (1, 1), padding='same'))
            self.out_branches = nn.Sequential(*out_branch)
        self.classification_head = ClassificationHead(
            self.layers_out_channels, 4, 70, dropout=self.dropout, num_classes=self.num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass of the model.
        inputs:
            x: input tensor containing all modalities"""
        if self.merge_depth == 0:
            x = self.in_branches(x)
        else:
            if self.out_branches is None:
                raise ValueError("out_branches is None")

            x_list = self.split_into_branches(x)
            x_list = [branch(x_list[i])
                      for i, branch in enumerate(self.in_branches)]
            x = self.merge_branches(x_list)
            x = self.out_branches(x)

        x = self.classification_head(x)
        return x
