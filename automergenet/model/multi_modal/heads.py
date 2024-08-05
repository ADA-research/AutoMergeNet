import torch
from torch import nn

class ClassificationHead(nn.Module):
    def __init__(self, in_channels, img_size, out_channels,dropout=0.4,num_classes=1):
        super(ClassificationHead, self).__init__()
        self.num_classes=num_classes
        self.in_channels= in_channels
        self.img_size= img_size
        self.out_channels= out_channels
        self.dropout=dropout
        self.layers=nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=self.dropout),
            nn.Linear(self.in_channels*self.img_size*self.img_size, self.out_channels),
            nn.ReLU(),
            nn.Linear(self.out_channels, self.num_classes),
        )

    def forward(self, x: torch.Tensor)->torch.Tensor:
        return self.layers(x)

