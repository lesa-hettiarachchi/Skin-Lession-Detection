import torch
import torch.nn as nn
import torchvision
from torchvision.models import Weights, mobilenet

# TODO Task 1c - Implement a SimpleBNConv
class SimpleBNConv(nn.Module):
  def __init__(self,num_classes):
    super().__init__()

    self.seq = nn.Sequential(
      nn.Conv2d(3,8,3, padding=1),
      nn.ReLU(),
      nn.BatchNorm2d(8),
      nn.MaxPool2d(2),

      nn.Conv2d(8,16,3, padding=1),
      nn.ReLU(),
      nn.BatchNorm2d(16),
      nn.MaxPool2d(2),

      nn.Conv2d(16,32,3,padding=1),
      nn.ReLU(),
      nn.BatchNorm2d(32),
      nn.MaxPool2d(2),

      nn.Conv2d(32,64,3,padding=1),
      nn.ReLU(),
      nn.BatchNorm2d(64),
      nn.MaxPool2d(2),

      nn.Conv2d(64,128,3,padding=1),
      nn.ReLU(),
      nn.BatchNorm2d(128),
      nn.MaxPool2d(2)
    )
    self.mlp = nn.Sequential(
      nn.Flatten(),
      nn.Linear(128*7*7,num_classes)
    )

  def forward(self, x):
    a = self.seq(x)
    # print(a.shape)
    b = self.mlp(a)
    return b
# TODO Task 1f - Create a model from a pre-trained model from the torchvision
#  model zoo.
class ResNet18(nn.Module):
  def __init__(self, num_classes):
    super().__init__()

    self.resnet = torchvision.models.resnet18(weights="IMAGENET1K_V1")

    for param in self.resnet.parameters():
        param.requires_grad = True #False

    self.resnet.fc = nn.Linear(2048, num_classes)
    # self.resnet.fc = nn.Sequential(
    #   nn.Dropout(0.2),
    #   nn.Linear(512,num_classes)
    # )

  def forward(self, x):
    return self.resnet(x)

class MobileNetSmall(nn.Module):
  def __init__(self, num_classes):
    super().__init__()

    self.mobilenet = torchvision.models.mobilenet_v3_small(weights="IMAGENET1K_V1")

    for param in self.mobilenet.features.parameters():
        param.requires_grad = False

    self.features = self.mobilenet.features
    
    self.classifier = nn.Sequential(
      nn.Flatten(),
      
      nn.Linear(576* 7 * 7, num_classes)
    ) 

  def forward(self,x):
    x = self.features(x)
    # print(f"{x.shape}")
    x = self.classifier(x)
    return x


class MobileNetLarge(nn.Module):
  def __init__(self, num_classes):
    super().__init__()

    self.mobilenet = torchvision.models.mobilenet_v3_large(weights="IMAGENET1K_V1")

    for param in self.mobilenet.features.parameters():
        param.requires_grad = False

    self.features = self.mobilenet.features
    
    # self.pool = nn.AdaptiveAvgPool2d((1, 1))

    self.classifier = nn.Sequential(
      nn.Flatten(),

      nn.Linear(960*7*7, 1024),
      nn.BatchNorm1d(1024),
      nn.ReLU(),
      nn.Dropout(0.3),

      # nn.Linear(1024, 512),
      # nn.BatchNorm1d(512),
      # nn.ReLU(),
      # nn.Dropout(0.2),

      nn.Linear(1024,num_classes)
    ) 

    # self.classifier = nn.Sequential(
    # nn.Flatten(),
    # nn.Linear(960, 512),
    # nn.BatchNorm1d(512),
    # nn.ReLU(),
    # nn.Dropout(0.3),
    # nn.Linear(512, num_classes)
    # )

  def forward(self,x):
    x = self.features(x)
    # print(f"{x.shape}")
    # x = self.pool(x) #comment this when aduptive pool isnot using
    x = self.classifier(x)
    return x


class EfficientNet(nn.Module):
  def __init__(self,num_classes):
    super().__init__()

    self.efficientNet = torchvision.models.efficientnet_b0(weights="IMAGENET1K_V1")

    for param in self.efficientNet.features.parameters():
        param.requires_grad = True #False

    self.features = self.efficientNet.features

    self.classifier = nn.Sequential(
      nn.Flatten(),
      nn.Linear(1280*7*7, 1024),
      nn.BatchNorm1d(1024),
      nn.ReLU(),
      nn.Dropout(0.3),

      # nn.Linear(1024,512),
      # nn.BatchNorm1d(512),
      # nn.ReLU(),
      # nn.Dropout(0.2),

      nn.Flatten(),
      nn.Linear(1024,num_classes)
    )

  def forward(self,x):
    x = self.features(x)
    # print(f'{x.shape}')
    x = self.classifier(x)
    return x


# TODO Task 1f - Create your own models

class CustomModel(nn.Module):
  def __init__(self,num_classes):
    super().__init__()

    self.seq = nn.Sequential(
      nn.Conv2d(3,24,3, padding=1),
      nn.BatchNorm2d(24),
      nn.ReLU(),
      nn.MaxPool2d(2),

      nn.Conv2d(24,48,3, padding=1),
      nn.BatchNorm2d(48),
      nn.ReLU(),
      nn.MaxPool2d(2),

      nn.Conv2d(48,96,3, padding=1),
      nn.BatchNorm2d(96),
      nn.ReLU(),
      nn.MaxPool2d(2),

      nn.Conv2d(96,192,3, padding=1),
      nn.BatchNorm2d(192),
      nn.ReLU(),
      nn.MaxPool2d(2),

      nn.Conv2d(192,384,3, padding=1),
      nn.BatchNorm2d(384),
      nn.ReLU(),
      nn.MaxPool2d(2),
    )

    self.mlp = nn.Sequential(
      nn.Flatten(),
      nn.Linear(384*7*7,num_classes)
    )

  def forward(self, x):
    a = self.seq(x)
    # print(a.shape)
    b = self.mlp(a)
    return b

