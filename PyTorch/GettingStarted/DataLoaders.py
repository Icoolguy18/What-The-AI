import torch
from matplotlib import pyplot as plt
from torch.utils.data import DataLoader
from torch.utils.data.dataset import Dataset

from torchvision import datasets
from torchvision.transforms import v2

import pandas as pd
import os
from torchvision.io import decode_image

"""
The Main idea for having a DataLoader and Dataset processing code is to keep it decoupled from the main
pipeline. Having a decoupled dataset code allows for a granular control, modularity and readability. 
There are two main data primitives provided by pytorch:
    torch.utils.data.DataLoader.
    torch.utils.data.Dataset.
Each allowing for a pre-loaded access to the datasets.
"""

#-----  Loading a Dataset   -----

training_data = datasets.FashionMNIST(
    root="data",
    train=True,
    download=True,
    transform= v2.Compose([v2.ToImage(), v2.ToDtype(torch.float32, scale=True)]),
)

test_data = datasets.FashionMNIST(
    root="data",
    train=False,
    download=True,
    transform= v2.Compose([v2.ToImage(), v2.ToDtype(torch.float32, scale=True)]),
)

#Discussing the Attributes
#   Args:
#       root (str or ``pathlib.Path``): Root directory of dataset where ``FashionMNIST/raw/train-images-idx3-ubyte``
#           and  ``FashionMNIST/raw/t10k-images-idx3-ubyte`` exist.
#       train (bool, optional): If True, creates dataset from ``train-images-idx3-ubyte``,
#           otherwise from ``t10k-images-idx3-ubyte``.
#       transform (callable, optional): A function/transform that  takes in a PIL image
#           and returns a transformed version. E.g, ``transforms.RandomCrop``
#       target_transform (callable, optional): A function/transform that takes in the
#           target and transforms it.
#       download (bool, optional): If True, downloads the dataset from the internet and
#           puts it in root directory. If dataset is already downloaded, it is not
#           downloaded again.

#-----  Iterating and Visualizing the dataset   -----

labels_map = {
    0: "T-Shirt",
    1: "Trouser",
    2: "Pullover",
    3: "Dress",
    4: "Coat",
    5: "Sandal",
    6: "Shirt",
    7: "Sneaker",
    8: "Bag",
    9: "Ankle Boot",
}
figure = plt.figure(fig_size=(8,8))         #Set the base figure dimensions
cols,rows = 3,3                             #Set the columns and rows inside the set figure
for i in range(1, cols*rows + 1):           # In a For loop run the command 9 times, with i starting from 1
    sample_idx = torch.randint(len(training_data), size = (1,)).item()          #Set random SampleIdx
    img, label = training_data[sample_idx]                                      #Set img and label
    figure.add_subplot(rows, cols, i)                                           #add figures to subplots on their respective `i` position
    plt.title(labels_map[label])
    plt.imshow(img.squeeze(), cmap="gray")
plt.show()

#-----  Creating a Custom Dataset   -----
"""
We can create custom dataset class using pytorch. It is important to have three dunder functions for the class
    1. __init_
    2. __len__
    3. __getitem__

1. __init__
This is run at initialization time, once when the class is called. We initialize the dir containing
images , the annotation file, and both transformers

2. __len__
The __len__ method returns the number of sampled in the dataset

3. __getitem__

"""

class CustomDataset(Dataset):
    def __init__(self, annotation_file, image_dir, transform=None, target_transform=None):
        """
        This is run at initialization time, once when the class is called. We initialize the dir containing
        images , the annotation file, and both transformers
        :param annotation_file: The file with annotated labels for the images in image dir
        :param image_dir: The directory containing the images
        :param transform: Expected Transformation of datasamples
        :param target_transform: Expected Transformation for targets
        """
        self.img_labels = pd.read_csv(annotation_file)
        self.img_dir = image_dir
        self.transform = transform
        self.target_transform = target_transform
    def __len__(self):
        """
        The __len__ method returns the number of sampled in the dataset
        :return: Length of the dataset
        """
        return len(self.img_labels)

    def __getitem__(self, idx):
        """
        The getItem function loads and returns a sample from the dataset at the given index (idx). Based on the Index
        it gets the location of the sample on the disk, decodes it into a tensor, retrieves the corresponding label,
        and returns the tensor image and its corresponding label in a tuple.
        :param idx: Index of the image-annotation pair.
        :return: tuple(torch.tensor(image), torch.tensor(label))
        """
        img_path = os.path.join(self.img_dir, self.img_labels.iloc[idx,0])
        image = decode_image(img_path)
        label = self.img_labels.iloc[idx,1]
        if self.transform is not None:
            image = self.transform(image)
        if self.target_transform is not None:
            label = self.target_transform(label)
        return image, label

#-----  Prepare the data for loading    -----
"""
While the dataset loads and retrieves the data one sample at a time, we prefer to pass the samples as a
minibatch to the model, reshuffling the data at every epoch. This aims to reduce the overfitting of model.
Using python's multiprocessing, to speed up data retrieval and loading
Dataloader is an iterable that abstracts this complexity in an efficient API.
"""

train_dataloader = DataLoader(
    training_data, # A Dataset of class torch.utils.data.dataset.Dataset
    batch_size=64, # Batch size to define the length of `minibatch`
    shuffle=True   # Shuffle to move around the data for iterations
)

test_dataloader = DataLoader(
    test_data,
    batch_size=64,
    shuffle=True
)





