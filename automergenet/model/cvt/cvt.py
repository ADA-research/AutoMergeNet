"""MIT License

Copyright (c) Microsoft Corporation.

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
SOFTWARE"""


from functools import partial

import logging
import os
from typing import List

import numpy as np
import scipy
import torch
import torch.nn as nn
from einops import rearrange

from timm.models.layers import trunc_normal_

from .utils import *  # noqa: F403
from automergenet.model.mergenet import MergeNet

class VisionTransformer(nn.Module):
    """ Vision Transformer with support for patch or hybrid CNN input stage
    """

    def __init__(self,
                 patch_size=16,
                 patch_stride=16,
                 patch_padding=0,
                 in_chans=3,
                 embed_dim=768,
                 depth=12,
                 num_heads=12,
                 mlp_ratio=4.,
                 qkv_bias=False,
                 drop_rate=0.,
                 attn_drop_rate=0.,
                 drop_path_rate=0.,
                 act_layer=nn.GELU,
                 norm_layer=nn.LayerNorm,
                 init='trunc_norm',
                 **kwargs):
        super().__init__()
        # num_features for consistency with other models
        self.num_features = self.embed_dim = embed_dim

        self.rearrage = None

        self.patch_embed = ConvEmbed(
            # img_size=img_size,
            patch_size=patch_size,
            in_chans=in_chans,
            stride=patch_stride,
            padding=patch_padding,
            embed_dim=embed_dim,
            norm_layer=norm_layer
        )

        with_cls_token = kwargs['with_cls_token']
        if with_cls_token:
            self.cls_token = nn.Parameter(
                torch.zeros(1, 1, embed_dim)
            )
        else:
            self.cls_token = None

        self.pos_drop = nn.Dropout(p=drop_rate)
        # stochastic depth decay rule
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]

        blocks = []
        for j in range(depth):
            blocks.append(
                Block(
                    dim_in=embed_dim,
                    dim_out=embed_dim,
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratio,
                    qkv_bias=qkv_bias,
                    drop=drop_rate,
                    attn_drop=attn_drop_rate,
                    trop_path=dpr[j],
                    act_layer=act_layer,
                    norm_layer=norm_layer,
                    **kwargs
                )
            )
        self.blocks = nn.ModuleList(blocks)

        if self.cls_token is not None:
            trunc_normal_(self.cls_token, std=.02)

        if init == 'xavier':
            self.apply(self._init_weights_xavier)
        else:
            self.apply(self._init_weights_trunc_normal)

    def _init_weights_trunc_normal(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, (nn.LayerNorm, nn.BatchNorm2d)):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def _init_weights_xavier(self, m):
        if isinstance(m, nn.Linear):
            nn.init.xavier_uniform_(m.weight)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, (nn.LayerNorm, nn.BatchNorm2d)):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def forward(self, x):
        x = self.patch_embed(x)
        B, C, H, W = x.size()

        x = rearrange(x, 'b c h w -> b (h w) c')

        cls_tokens = None
        if self.cls_token is not None:
            # stole cls_tokens impl from Phil Wang, thanks
            cls_tokens = self.cls_token.expand(B, -1, -1)
            x = torch.cat((cls_tokens, x), dim=1)

        x = self.pos_drop(x)

        for i, blk in enumerate(self.blocks):
            x = blk(x, H, W)

        if self.cls_token is not None:
            cls_tokens, x = torch.split(x, [1, H*W], 1)
        x = rearrange(x, 'b (h w) c -> b c h w', h=H, w=W)

        return x, cls_tokens


class ConvolutionalVisionTransformer(MergeNet):
    def __init__(self,
                 merge_depth: int,
                 merge_strategy: str,
                 num_channels: List[int],
                 num_classes=1000,
                 init='trunc_norm'):
        super().__init__(merge_depth, merge_strategy, 3, num_channels,has_token=True,embed_dim=384)

        self.num_classes = num_classes

        act_layer = QuickGELU
        norm_layer = partial(LayerNorm, eps=1e-5)

        self.num_stages = 3

        ############################################################
        # CVT 13
        kwargs = {
            'in_chans': [3, 64, 192],
            'patch_size': [7, 3, 3],
            'patch_stride': [4, 2, 2],
            'patch_padding': [2, 1, 1],
            'embed_dim': [64, 192, 384],  # what is this??
            'depth': [1, 2, 10],
            'num_heads': [1, 3, 6],
            'mlp_ratio': [4., 4., 4.],
            'qkv_bias': [True, True, True],
            'drop_rate': [0, 0, 0],
            'attn_drop_rate': [0, 0, 0],
            'drop_path_rate': [0, 0, 0.1],
            'with_cls_token': [False, False, True],
            'method': ['dw_bn', 'dw_bn', 'dw_bn'],
            'kernel_size':  [3, 3, 3],
            'padding_q': [1, 1, 1],
            'padding_kv': [2, 2, 2],
            'stride_kv': [2, 2, 2],
            'stride_q': [1, 1, 1],
        }
        stage_args = [{k: v[i] for k, v in kwargs.items()}
                      for i in range(self.num_stages)]
        dim_embed = 384
        self.norm = norm_layer(dim_embed)
        self.cls_token = True

        if self.merge_depth == 0:
            stage_args[0]['in_chans'] = sum(self.num_channels)
            self.in_branches = nn.ModuleList(VisionTransformer(
                init=init,
                act_layer=act_layer,
                norm_layer=norm_layer,
                **stage_args[i]) for i in range(len(stage_args)))
            self.out_branches = None

        else:
            self.in_branches = nn.ModuleList()
            for i, n_channels in enumerate(self.num_channels):
                branch = nn.ModuleList()
                stage_args[0]['in_chans'] = n_channels
                # careful with ranges
                for j in range(0, self.merge_depth):
                    branch.append(
                        VisionTransformer(
                            init=init,
                            act_layer=act_layer,
                            norm_layer=norm_layer,
                            **stage_args[j]))
                self.in_branches.append(branch)

            self.merge_conv=self._get_merge_conv(stage_args[self.merge_depth-1]['embed_dim'])

            if self.merge_strategy == "concat" and self.merge_depth < 3:
                n_merged_channels = len(
                    self.num_channels)*stage_args[self.merge_depth-1]['embed_dim']
                stage_args[self.merge_depth]['in_chans'] = n_merged_channels

            self.out_branches = nn.ModuleList()

            for j in range(self.merge_depth, 3):
                self.out_branches.append(
                    VisionTransformer(
                        init=init,
                        act_layer=act_layer,
                        norm_layer=norm_layer,
                        **stage_args[j]))

        # Classifier head
        self.head = nn.Linear(
            dim_embed, num_classes) if num_classes > 0 else nn.Identity()
        trunc_normal_(self.head.weight, std=0.02)

    def init_weights(self, pretrained='', pretrained_layers=[], verbose=True):
        if os.path.isfile(pretrained):
            pretrained_dict = torch.load(pretrained, map_location='cpu')
            model_dict = self.state_dict()
            pretrained_dict = {
                k: v for k, v in pretrained_dict.items()
                if k in model_dict.keys()
            }
            need_init_state_dict = {}
            for k, v in pretrained_dict.items():
                need_init = (
                    k.split('.')[0] in pretrained_layers
                    or pretrained_layers[0] == '*'
                )
                if need_init:
                    if verbose:
                        logging.info(f'=> init {k} from {pretrained}')
                    if 'pos_embed' in k and v.size() != model_dict[k].size():
                        size_pretrained = v.size()
                        size_new = model_dict[k].size()
                        logging.info(
                            '=> load_pretrained: resized variant: {} to {}'
                            .format(size_pretrained, size_new)
                        )

                        ntok_new = size_new[1]
                        ntok_new -= 1

                        posemb_tok, posemb_grid = v[:, :1], v[0, 1:]

                        gs_old = int(np.sqrt(len(posemb_grid)))
                        gs_new = int(np.sqrt(ntok_new))

                        logging.info(
                            '=> load_pretrained: grid-size from {} to {}'
                            .format(gs_old, gs_new)
                        )

                        posemb_grid = posemb_grid.reshape(gs_old, gs_old, -1)
                        zoom = (gs_new / gs_old, gs_new / gs_old, 1)
                        posemb_grid = scipy.ndimage.zoom(
                            posemb_grid, zoom, order=1
                        )
                        posemb_grid = posemb_grid.reshape(1, gs_new ** 2, -1)
                        v = torch.tensor(
                            np.concatenate([posemb_tok, posemb_grid], axis=1)
                        )

                    need_init_state_dict[k] = v
            self.load_state_dict(need_init_state_dict, strict=False)

    @torch.jit.ignore
    def no_weight_decay(self):
        layers = set()
        for i in range(self.num_stages):
            layers.add(f'stage{i}.pos_embed')
            layers.add(f'stage{i}.cls_token')

        return layers

    def forward_features(self, x):
        if self.merge_depth == 0:
            for i in range(self.num_stages):
                x, cls_tokens = self.in_branches[i](x)

        elif self.merge_depth > 0 and self.out_branches is not None:
            x = self.split_into_branches(x)
            branches = []
            tokens = []
            for i in range(len(self.num_channels)):
                b = x[i]
                for j in range(self.merge_depth):
                    b, cls_tokens = self.in_branches[i][j](b)
                branches.append(b)
                if self.merge_depth == 3:
                    tokens.append(cls_tokens)

            x = self.merge_branches(branches)

            for j in range(self.num_stages-self.merge_depth):
                x, cls_tokens = self.out_branches[j](x)
                if j == self.num_stages-self.merge_depth-1:
                    tokens.append(cls_tokens)
            if len(tokens) > 1:
                cls_tokens = self.merge_branches(tokens,merge_token=True)
            elif len(tokens) == 1:
                cls_tokens = tokens[0]

        if self.cls_token:
            x = self.norm(cls_tokens)
            x = torch.squeeze(x)
        else:
            x = rearrange(x, 'b c h w -> b (h w) c')
            x = self.norm(x)
            x = torch.mean(x, dim=1)

        return x

    def forward(self, x):
        x = self.forward_features(x)
        x = self.head(x)

        return x
