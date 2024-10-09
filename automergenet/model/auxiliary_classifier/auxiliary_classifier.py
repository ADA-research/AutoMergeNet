"""Author: Julia Wasala
November 2022

Implementation of CNN model designed by Berend Schuit.

Used for filtering the images based on the main channel alone (methane, carbon monoxide)"""
import torch
from torch import nn
from typing import Optional

class FilteringCNN(nn.Module):
    """ Original CNN. Dissection and gradient hook are for calculation
    of GradCAM map. """
    def __init__(self):
        super(FilteringCNN, self).__init__()
        self.flatten = nn.Flatten()
        self.num_classes=1

        self.features_conv = nn.Sequential(
            nn.Conv2d(1,96, (3,3),padding='same'),
            nn.ReLU(),
            nn.Conv2d(96,96, (3,3),padding='same'),
            nn.ReLU(),
            nn.MaxPool2d((2,2)),
            nn.Conv2d(96,64, (3,3),padding='same'),
            nn.ReLU(),
            nn.Conv2d(64,64, (3,3),padding='same'),
            nn.ReLU(),
        )

        self.max_pool = nn.MaxPool2d((2,2))

        self.class_layers = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=0.4),
            nn.Linear(8*8*64,70),
            nn.ReLU(),
            nn.Linear(70,1),
        )

        self.gradients=None
    
    def activations_hook(self, grad:torch.Tensor):
        self.gradients=grad

    def forward(self,x:torch.Tensor)->torch.Tensor:
        x = self.features_conv(x)
        if x.requires_grad:
            h= x.register_hook(self.activations_hook)
        x=self.max_pool(x)
        return self.class_layers(x)

    def get_activations_gradient(self)->Optional[torch.Tensor]:
        return self.gradients

    def get_activations(self,x:torch.Tensor)->torch.Tensor:
        return self.features_conv(x)