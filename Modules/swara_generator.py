import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import weight_norm
from .abel.factory import BlockFactory

class AdaIN1d(nn.Module):
    def __init__(self, style_dim, num_features):
        super().__init__()
        self.norm = nn.InstanceNorm1d(num_features, affine=False)
        self.fc = nn.Linear(style_dim, num_features*2)

    def forward(self, x, s):
        h = self.fc(s)
        h = h.view(h.size(0), h.size(1), 1)
        gamma, beta = torch.chunk(h, chunks=2, dim=1)
        return (1 + gamma) * self.norm(x) + beta

class SwaraResBlock(nn.Module):
    def __init__(self, channels, style_dim=256, kernel_size=3, dilation=(1, 3, 5)):
        super().__init__()
        self.factory = BlockFactory(dim=1)
        
        # Use Abel for the core blocks, but we need to inject AdaIN
        self.adain1 = AdaIN1d(style_dim, channels)
        self.adain2 = AdaIN1d(style_dim, channels)
        
        # Use ConvNormActBlock from Abel
        self.conv1 = nn.ModuleList([
            nn.Conv1d(channels, channels, kernel_size, dilation=d, padding=((kernel_size-1)*d)//2)
            for d in dilation
        ])
        
        self.conv2 = nn.ModuleList([
            nn.Conv1d(channels, channels, kernel_size, dilation=1, padding=(kernel_size-1)//2)
            for _ in dilation
        ])

    def forward(self, x, s):
        for c1, c2 in zip(self.conv1, self.conv2):
            xt = self.adain1(x, s)
            xt = F.leaky_relu(xt, 0.1)
            xt = c1(xt)
            xt = self.adain2(xt, s)
            xt = F.leaky_relu(xt, 0.1)
            xt = c2(xt)
            x = x + xt
        return x

class SwaraGenerator(nn.Module):
    def __init__(self, style_dim=256, upsample_rates=[10, 6], upsample_initial_channel=512):
        super().__init__()
        self.factory = BlockFactory(dim=1)
        
        self.ups = nn.ModuleList()
        curr_ch = upsample_initial_channel
        for r in upsample_rates:
            next_ch = curr_ch // 2
            self.ups.append(
                nn.ConvTranspose1d(curr_ch, next_ch, kernel_size=r*2, stride=r, padding=r//2)
            )
            curr_ch = next_ch
            
        self.resblocks = nn.ModuleList()
        for i in range(len(upsample_rates)):
            ch = upsample_initial_channel // (2**(i+1))
            self.resblocks.append(SwaraResBlock(ch, style_dim=style_dim))
            
        self.conv_post = nn.Conv1d(curr_ch, 1, 7, padding=3)

    def forward(self, x, s):
        # x: [B, 512, T]
        for up, res in zip(self.ups, self.resblocks):
            x = F.leaky_relu(x, 0.1)
            x = up(x)
            x = res(x, s)
        
        x = F.leaky_relu(x, 0.1)
        x = self.conv_post(x)
        return x
