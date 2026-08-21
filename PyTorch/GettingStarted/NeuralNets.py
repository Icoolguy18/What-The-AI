import torch
import os
import torch.nn as nn
from torch.utils.data import Dataset
from torchvision import datasets, transforms

"""
torch.nn is a namespace which provides the building blocks required to build a neural-network. Every module
in pytorch subclasses the nn.Module. A neural network is a Module itself which that consists of other modules
(layers). This structure allows for building and managing deep and dense architectures
"""

#-----  Building the Neural Network  -----

# 1. Get the device
"""
We want to be able to build and train a neural network on an accelerator such as CUDA (gpu), MPS, MITA
or XPU. If the current accelerator is given, we can use it or else, can default back to CPU  
"""

device = torch.accelerator.current_accelerator().type if torch.accelerator.is_available() else "cpu"
print(f"Using device: {device}")

# Understanding the attributes
#   accelerator<package>:
#       Supporting package for accelerator access
#   accelerator.current_accelerator() (self):
#       returns the device of the currently configured accelerator unit
#   accelerator.is_available() (self):
#       checks to see all the available accelerator and see if at least one is visible.
#       Tries to load the current available accelerator for runtime
#   device.type (self):
#       returns the type of accelerator device available

# 2. Defining the NeuralNetwork Class

class NeuralNet(nn.Module):
    """
    We define a neural network class by subclassing the nn.Module and initializing the nn.Layers
    in the __init__ dunder function. Every nn.Module subclass implements the operations on the input data
    in the forward method

    Attributes:
        nn.Module: The base class for all neural network classes

    Methods:
        __init__(): Loads modular layers for the Neural Network
        forward(): Runs layerwise operations on the input data and returns the output of the Neural Network
    """
    def __init__(self):
        super(NeuralNet, self).__init__()
        self.flatten = nn.Flatten()
        self.linear_relu_stack = nn.Sequential(
            nn.Linear(28 * 28, 512),
            nn.ReLU(),
            nn.Linear(512, 512),
            nn.ReLU(),
            nn.Linear(512, 10),
        )

    def forward(self, x):
        x = self.flatten(x)
        logits = self.linear_relu_stack(x)
        return logits

model = NeuralNet().to(device)
print(model)

"""
When we use the model, we pass in the input data, which is executed via the model's forward pass
"""

X = torch.rand(1, 28, 28).to(device)
logits = model(X)
pred_probs = nn.Softmax(dim=1)(logits)
y_pred = pred_probs.argmax(dim=1)
print(f"predicted class {y_pred}")

"""
Calling the model on an input returns a two-dimensional tensor with dim=0 corresponding to each output 
of 10 raw predicted classes, and dim=1 corresponds to individual values of each output. By passing the 
predicted logits via the nn.Softmax method, we convert each value into probabilities 
"""

# 2. The Model Layers

#   __init__
imageInput = torch.rand(1, 28, 28).to(device)

# nn.Flatten()
"""
Flattens a contiguous range of dims into a tensor. Converts a two-dimensional input into a contained 
one dimension output with same params / units (An image of (28 x 28) pixels -> (784) pixels)
"""
flat = nn.Flatten()
flatImage = flat(imageInput)
print(f"The shape of image is {imageInput.shape}")

# nn.Linear()
"""
Applies a linear Transformation to the input data  y = xA_T + B. Expects input as a collection of 
    1. input_features: Number of Input Features
    2. output_features: Number of Output Features
    3. Weight: Learnable Params of shape (input_features, output_features))
    4. bais: Learnable Bias of the shape (output_features) 
"""
lin = nn.Linear(in_features=784, out_features=10)
hidden1 = lin(flatImage)
print(hidden1.size())

# nn.ReLU
"""
A standard non-linear transformation. Non-linear activations allow the model to map and generate complex
connections between the models inputs and outputs. They are used to break the `linearity` in the model,
an assumption that all variables are regressable against the target.

ReLU or Rectified Linear unit provides a break in linearity, by reducing the line along `x` to 0 (y = 0)
for x < 0; x = y otherwise
"""

print(f"values before activation: {hidden1}")
relu1 = nn.ReLU()(hidden1)
print(f"values after activation: {relu1}")

# nn.Sequential
"""
nn.Sequential is a sequential container which calls the modules in a defined sequential manner. Also 
accepts an order dict of modules as an input which defines the run order for the modules within. It takes 
in an input and forwards it to the first module described in the sequence. This allows a chained call 
to the underlying modules.
"""
seq = nn.Sequential(
    flat,
    lin,
    nn.ReLU(),
    nn.Linear(784, 10)
)
input_image = torch.rand(1, 28, 28)
logits = seq(input_image)

# nn.Softmax
"""
Applies a Softmax transformation over the input data. The function takes exponential of each logit, and
sums those to return a total value. Then the exponent-logits each are divided by the same to get the 
probabilities for each dim (input)
"""
soft = nn.Softmax(dim=10)
pred_prob = soft(logits)