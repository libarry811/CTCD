import torch
import torch.nn as nn
import torch.nn.functional as F


class CDNet(nn.Module):
    def __init__(self, in_channels=6, num_classes=2):
        super(CDNet, self).__init__()
        self.conv1 = Conv7x7(in_channels, 64, norm=True, act=True)
        self.pool1 = nn.MaxPool2d(2, 2, return_indices=True)
        self.conv2 = Conv7x7(64, 64, norm=True, act=True)
        self.pool2 = nn.MaxPool2d(2, 2, return_indices=True)
        self.conv3 = Conv7x7(64, 64, norm=True, act=True)
        self.pool3 = nn.MaxPool2d(2, 2, return_indices=True)
        self.conv4 = Conv7x7(64, 64, norm=True, act=True)
        self.pool4 = nn.MaxPool2d(2, 2, return_indices=True)
        self.conv5 = Conv7x7(64, 64, norm=True, act=True)
        self.upool4 = nn.MaxUnpool2d(2, 2)
        self.conv6 = Conv7x7(64, 64, norm=True, act=True)
        self.upool3 = nn.MaxUnpool2d(2, 2)
        self.conv7 = Conv7x7(64, 64, norm=True, act=True)
        self.upool2 = nn.MaxUnpool2d(2, 2)
        self.conv8 = Conv7x7(64, 64, norm=True, act=True)
        self.upool1 = nn.MaxUnpool2d(2, 2)
        self.conv_out = Conv7x7(64, num_classes, norm=False, act=False)

    def forward(self, t1, t2):
        x = torch.cat([t1, t2], dim=1)
        x, ind1 = self.pool1(self.conv1(x))
        x, ind2 = self.pool2(self.conv2(x))
        x, ind3 = self.pool3(self.conv3(x))
        x, ind4 = self.pool4(self.conv4(x))
        x = self.conv5(self.upool4(x, ind4))
        x = self.conv6(self.upool3(x, ind3))
        x = self.conv7(self.upool2(x, ind2))
        x = self.conv8(self.upool1(x, ind1))
        return [self.conv_out(x)]


class Conv7x7(nn.Module):
    def __init__(self, in_ch, out_ch, norm=False, act=False):
        super(Conv7x7, self).__init__()
        layers = [nn.ReplicationPad2d(3),
                  nn.Conv2d(in_ch, out_ch, 7, bias=not norm)]
        if norm:
            layers.append(nn.BatchNorm2d(out_ch))
        if act:
            layers.append(nn.ReLU())
        self.layers = nn.Sequential(*layers)

    def forward(self, x):
        return self.layers(x)


if __name__ == "__main__":
    t1 = torch.randn((1, 3, 512, 512))
    t2 = torch.randn((1, 3, 512, 512))
    model = CDNet(6, 2)
    pred = model(t1, t2)[0]
    print(pred.shape)
