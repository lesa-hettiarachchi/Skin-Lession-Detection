import collections
import csv
from pathlib import Path

import pandas as pd
import numpy as np
import torch
import torchvision.transforms as transforms
from PIL import Image

# TODO Task 1b - Implement LesionDataset
#        You must implement the __init__, __len__ and __getitem__ methods.
#
#        The __init__ function should have the following prototype
#          def __init__(self, img_dir, labels_fname):
#            - img_dir is the directory path with all the image files
#            - labels_fname is the csv file with image ids and their 
#              corresponding labels
#
#        Note: You should not open all the image files in your __init__.
#              Instead, just read in all the file names into a list and
#              open the required image file in the __getitem__ function.
#              This prevents the machine from running out of memory.
# TODO Task 1e - Add augment flag to LesionDataset, so the __init__ function
#                now look like this:
#                   def __init__(self, img_dir, labels_fname, augment=False):
#

class LesionDataset(torch.utils.data.Dataset):
  def __init__(self,img_dir,labels_fname,augment= False):
    self.data = pd.read_csv(labels_fname)
    self.img_dir=img_dir
    self.augment = augment

    self.img_list = self.data["image"].values
    self.labels = self.data.values[:,1:8].argmax(axis=1)


    if self.augment:
      self.transform = transforms.Compose([
        transforms.Resize(224),
        transforms.RandomCrop((224,224)),
        transforms.RandomHorizontalFlip(0.5),
        transforms.ColorJitter(0.2, 0.2, 0.1,0),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
      ])
    else:
      self.transform = transforms.Compose([
        transforms.Resize(224),
        transforms.CenterCrop((224,224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225])
      ])
    
    
  def __len__(self):
    return len(self.data)

  def __getitem__(self, index):
    
    img_path = self.img_dir + f"/{self.img_list[index]}.jpg"
    image = Image.open(img_path)

    label = torch.tensor(self.labels[index])

    image = self.transform(image)

    return image, label

#------------5 Crop Challenge-----------------------------

class LesionDatasetFiveCrop(torch.utils.data.Dataset):
  def __init__(self, img_dir, labels_fname, augment=False):
    self.data = pd.read_csv(labels_fname)
    self.img_dir = img_dir
    self.augment = augment

    self.img_list = self.data["image"].values
    self.labels = self.data.values[:, 1:8].argmax(axis=1)

    if self.augment:
      self.transform = transforms.Compose([
        transforms.Resize(224),
        transforms.RandomCrop((224,224)),
        transforms.RandomHorizontalFlip(0.5),
        transforms.ColorJitter(0.2, 0.2, 0.1,0),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
      ])
    else:
      self.transform = transforms.Compose([
        transforms.Resize(224),
        transforms.FiveCrop(224),
        transforms.Lambda(lambda crops: torch.stack([
          transforms.ToTensor()(crop) for crop in crops
        ])),
        transforms.Lambda(lambda crops: torch.stack([
          transforms.Normalize(mean=[0.485, 0.456, 0.406],
          std=[0.229, 0.224, 0.225])(img) for img in crops
        ]))
    ])

  def __len__(self):
    return len(self.data)

  def __getitem__(self, index):
    img_path = self.img_dir + f"/{self.img_list[index]}.jpg"
    image = Image.open(img_path)

    label = torch.tensor(self.labels[index])

    image = self.transform(image)

    return image, label

