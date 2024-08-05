
import torch
from torch import nn
from typing import List,Optional
from torch import Tensor

class MergeNet(nn.Module):
    """Baseclass for automated data fusion"""

    def __init__(self, merge_depth, merge_strategy, max_merge_depth, num_channels,has_token = False,embed_dim=768):
        """Initialize the model.
        inputs:
            merge_depth: int  depth of the merge network
            merge_strategy: str  strategy to use for merging branches
            max_merge_depth: int  maximum depth of the merge network
            num_channels: list of number of channels in each input
            has_token: bool=False  if True, uses token merge layer
            embed_dim: int=768  embedding dimension for transformers"""
        super().__init__()

        self.max_merge_depth = max_merge_depth
        self.merge_strategy = merge_strategy
        self.merge_depth = merge_depth
        self.validate_merge_params()
        self.num_channels = num_channels
        self.has_token = has_token

        # None or module
        self.in_branches=nn.ModuleList()
        self.out_branches=nn.ModuleList()
    
        # merge layer for tokens (transformers)
        if has_token:
            self.token_merge = nn.Conv1d(len(self.num_channels), 1,kernel_size=1, stride=1, bias=False)
        else:
            self.token_merge = None

        self.merge_conv=None


    def validate_merge_params(self):
        if self.merge_depth > self.max_merge_depth or self.merge_depth < 0:
            raise ValueError("Merge depth must be in [0,4]")

        if self.merge_strategy not in ["add", "1x1conv", "concat"]:
            raise ValueError(
                "Merge strategy must be either add, concat or 1x1conv")

    def split_into_branches(self, x: Tensor, ) -> List[Tensor]:
        """ Split a tensor into a list of tensors, each corresponding to a branch."""

        channel_ids = [sum(self.num_channels[:i])
                       for i in range(len(self.num_channels)+1)]

        x_list = [x[:, channel_ids[i]:channel_ids[i+1], :, :]
             for i in range(len(channel_ids)-1)]
        return x_list
    
    def _get_merge_conv(self,n_channels,use_conv1d =False) -> Optional[nn.Module]:
        """ Get the merge conv layer, if needed. 1x1 conv
        inputs:
            n_channels: int  number of channels in input
            use_conv1d: bool=False  if True, uses 1d conv instead of 2d
        returns:
            nn.Module  merge conv layer"""
    
        if self.merge_strategy == "1x1conv":
            if use_conv1d:
                # for SWIN, where intermediate representation has 3 axes
                return nn.Sequential(nn.Conv1d(n_channels*len(self.num_channels),n_channels,
                              kernel_size=1, stride=1, bias=False))
            else:
                return nn.Sequential(nn.Conv2d(n_channels*len(self.num_channels),n_channels,
                              kernel_size=1, stride=1, bias=False))
        return None

    def merge_branches(self, x_list: List[Tensor],merge_token=False) -> Tensor:
        """ Merge a list of tensors into a single tensor, 
        according to the merge strategy.
        cat_dim: for swin, channels of blocks are last. so we need to concat on dim=-1"""
        if self.merge_strategy == "add":
            x = torch.sum(torch.stack(x_list), dim=0)
        elif self.merge_strategy == "concat":
            x = torch.cat(x_list, dim=1)
            if merge_token and self.token_merge is not None:
                x = self.token_merge(x)
        elif self.merge_strategy == "1x1conv":
            x = torch.cat(x_list, dim=1)
            if self.merge_conv is not None and not merge_token:
                x = self.merge_conv(x)
            elif merge_token and self.token_merge is not None:
                x = self.token_merge(x)
        return x

    def forward(self, x: Tensor) -> Tensor:
        """Forward pass of the model.
        inputs:
            x: input tensor containing all modalities"""
        if self.merge_depth == 0:
            x = self.in_branches(x)
        else:
            if self.out_branches is None:
                raise ValueError("out_branches is None")
            
            x_list = self.split_into_branches(x)
            x_list = [branch(x_list[i]) for i, branch in enumerate(self.in_branches)]
            x = self.merge_branches(x_list)
            x = self.out_branches(x)
        return x