import torch
from torchvision.transforms import v2
import torch.nn.functional as F
from torchvision import datasets, transforms

"""
The raw data is not ideal for model training. We need to transform the data as to perform manipulations 
over it and make it suitable and usable in the updated processes.
Torchvision datasets have two parameters: `Transform` and `Target-Transform`. Transform is used to modify
the feature data, which would be fed to the model for training, while the Target-Transform is meant to modify
labels. Target-Transform accepts callables containing transform logic. 
"""

#-----  Loading the data    -----

ds = datasets.FashionMNIST(
    root="./data",
    train=True,
    download=True,
    transform=v2.Compose([v2.ToImage(), v2.ToDtype(torch.float32, scale=True)]),
    target_transform=v2.Lambda(
        lambda label: F.one_hot(torch.tensor(label), num_classes=10).float()
    ),
)

# Discussing the Attributes
#   transform (callable, optional) [torchvision.dataset]:
#       A function/transform which takes in PIL-image and returns a transformed output
#   target_transform (callable, optional):
#       A function/transform which takes in a target and returns transformed value
#
#   v2.Compose (Sequence([callable])):
#       A composite function which compiles various transforms from one sequence
#   v2.Lambda (lambda(callable)):
#       A user-definable arbitrary function
#
#   v2.ToImage(self):
#       Transforms self-object to class `torchvision.tv_tensors.Image`
#   v2.ToDtype(dtype, scale):
#       Transforms self-object to user-defined dtype | torch.dtype

