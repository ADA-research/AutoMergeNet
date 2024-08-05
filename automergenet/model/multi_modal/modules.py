from torch import nn


class ConvBlock(nn.Module):
    def __init__(self, channels_in: int, channels_out: int, kernel_size: int, pooling: str):
        super().__init__()
        self.channels_in = channels_in
        self.channels_out = channels_out
        self.kernel_size = kernel_size
        if pooling not in ["False", "max", "avg"]:
            raise ValueError("pooling must be one of False, max, avg")
        self.pooling = pooling

        self.layers = nn.Sequential(
            nn.Conv2d(self.channels_in, self.channels_out,
                      (self.kernel_size, self.kernel_size), padding='same'),
            nn.BatchNorm2d(self.channels_out, momentum=0.9))

    def forward(self, x):
        x = self.layers(x)
        if self.pooling == "max":
            x = nn.MaxPool2d((2, 2))(x)
        elif self.pooling == "avg":
            x = nn.AvgPool2d((2, 2))(x)
        return nn.ReLU()(x)
