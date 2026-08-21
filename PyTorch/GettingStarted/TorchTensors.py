import torch
import numpy as np

"""
Tensors are a specialized data structures, which are similar to arrays (List). Tensors are the general
format used in Input and Output of a model as well as to hold and generate model parameters. 
Tensors are similar to NumPy ndarrays. While ndarrays reside in the system memory, Tensors can run on 
gpus or other hardware accelerators. 
"""

#-----  initializing a tensor   -----
"""
There are number of ways in which one can init a Torch Tensor. 
"""
# 1. From Data
data = [[1,2], [2,3]]
t_data = torch.tensor(data)
print(f"This is the tensor-data {t_data} of type {type(t_data)}.")

# 2. From numpy.ndarray
np_data = np.array(data)
t_np_dat = torch.tensor(np_data)
print(f"This is the tensor-data {t_np_dat} of type {type(t_np_dat)}.")

# 3. From another tensor
t_ones = torch.ones_like(t_data)
print(f"This is the tensor-ones {t_ones} of type {type(t_ones)}.")

t_random = torch.rands(t_data.shape)
print(f"This is the tensor-random {t_random} of type {type(t_random)}.")

# 4. Random values based on the shape
t_shape = (2,3)
t_rand_shape = torch.rand(t_shape)
print(f"This is the tensor-shape {t_rand_shape} of shape {t_rand_shape}.")
t_ones_shape = torch.ones(t_data)
print(f"This is the tensor-ones {t_ones} of type {type(t_ones)}.")
t_zeros_shape = torch.zeros(t_data)

#-----  Attributes of a Tensor -----
"""
Attributes of a Tensor are describing factors of the tensor
"""
print(f"The Shape attribute (torch.tensor.shape) of the tensor talks about its shape. For tensor {t_data}, the shape is {t_data.shape}.")
print(f"The Data Type attribute (torch.tensor.dtype) of the tensor talks about its DataType. For tensor {t_data} the dtype is {t_data.dtype}.")
print(f"The Device attribute (torch.tensor.device) of the tensor is used to get the information about where the tensor resides. For tensor {t_data}, the device is {t_data.device}.")

#-----  Operations on a Tensor -----#
"""
There are over 1200 Tensor operations which one can perform. These include arithmetic, linAlg (linear algebra) matrix 
manipulation sampling and others. By default a custom tensor is created on CPU, unless mentioned explicitly. 
Otherwise we need to move the tensors to the GPUs.
"""

if torch.accelerator.is_available():
    print(f"This Accelerator: {torch.accelerator}")
    t_data = t_data.to(torch.accelerator.current_accelerator())
else:
    print(f"No Accelerator is found, defaulting to CPU")

#Few of the torch.tensor operations are similar to Lists or arrays, with similar syntax
new_tensor = torch.rand((10,10))
print(f"A new tensor: {new_tensor}, of shape: {new_tensor.shape}")
print(f"The First row of the tensor is {new_tensor[0]}")
print(f"The First column of the tensor is {new_tensor[:,0]}")
print(f"The Last column of the tensor is {new_tensor[..., -1]}")

#We can also join two tensors using torch.cat (concatenate) method along the specified/given dimension.
t1 = torch.cat([new_tensor, new_tensor], dim=-1)
print(f"The concatenation of the tensors {new_tensor} is {t1}")

#Compute Matrix Multiplications between two tensors
y1 = t_data @ t_data.T
y2 = t_data.matmul(t_data.T)

y3 = torch.rand_like(t_data)
torch.matmul(t_data, t_data.T, out = y3)

#Compute Element wise product.
z1 = t_data * t_data
z2 = t_data.mul(t_data)

z3 = torch.rand_like(t_data)
torch.mul(t_data, t_data, out = z3)

#If we aggregate a tensor into a one-element tensor, we may convert it into a python numerical value using .item()
agg = t_data.sum()
aggre = agg.item()
print(type(agg), aggre, type(aggre))

#In Place operations are operations performed directly on the tensor. They are denoted by a `_` as suffix
print(t_data)
t_data.add_(5)
print(t_data)
t_data.mul_(5)
print(t_data)

