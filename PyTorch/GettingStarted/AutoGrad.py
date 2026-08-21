import torch

"""
Autograd is a built in function in the PyTorch Library which supports the computation of the gradientsThe training of 
Neural Network is based on the back-propagation technique. We adjust the parameters (model weights) according to the 
gradient of the loss function with respect to the given parameter. 
"""

x = torch.ones(5)
y = torch.zeros(3)
w = torch.randn(5, 3)
b = torch.randn(3, requires_grad=True)
z = torch.matmul(x, w) + b
loss = torch.nn.functional.binary_cross_entropy_with_logits(z, y)

# Understanding the attributes
#   randn
#       Returns a tensor of numbers filled from a Normal Distribution ( μ = 0, σ = 1)
#   binary_cross_entropy_with_logits
#       Computes Binary Cross Entropy between target and input logits

#-----  Tensors, Functions and Computational Graphs     -----

"""
https://docs.pytorch.org/tutorials/beginner/basics/autogradqs_tutorial.html#:~:text=%2C%20y)-,Tensors%2C%20Functions%20and%20Computational%20graph,-%23
In the linked network, w & b are the parameters (weights and bias) which we need to optimize. Thus, we need to be able to 
compute the gradient of loss functions with respect to those variables. For this, we set the `requires_grads` property. 
This property may be set at the instantiation { b = torch.tensor(require_grads=true) }, or later, by
{ b.require_grads(true) }

A function that we apply to tensors to construct computational graph is an object of class `nn.Functional`. The class
Functional, can compute the function in ~forward~ direction, and also compute the derivative during the back-propagation. 
We store the reference to the backward propagation, in the grad_fn property of the tensor. 
"""

print(f"Gradient Function for z = {z.grad_fn}")
print(f"Gradient Function for loss = {loss.grad_fn}")

#-----  Computing the Gradients   -----
"""
To optimize the weights of the parameters in the neural network, we need to compute the derivative of our loss function
with respect to the parameters, namely δloss/δw and δloss/δb (compute the gradient of loss against the parameters (w = weight
b = bias)) under some fixed value x, y. To compute this derivative, we call loss.backward(). and then retrieve the values
from w.grad and b.grad 
"""

loss.backward()
print(w.grad, b.grad)

# understanding the attributes
#   backward(self,gradient, retain_graph, create_graph, inputs) -> Any | None
#       Computes the gradient of the current tensor with respect to graph leaves. The graph is differentiated using chain
#       rule. Given a non-scalar tensor, and requires gradient, the function additionally requires specifying a `gradient`.

#-----  Disabling Gradient Tracking    -----
"""
In cases when we do not need to compute the gradient of the tensor, we may set the `requires_grads` property to False, 
or by surrounding our computation code with torch.no_grad(). These are the cases where we do not want to compute the gradient
like forward only pass or no training expected.
"""

z = torch.matmul(x, w) + b
print(z.requires_grad)

with torch.no_grad():
    x = torch.matmul(x, w) + b
print(x.requires_grad) # --> False


# Similar result can be obtained by the detach method
z = torch.matmul(x, w) + b
z_det = z.detach()
print(z_det.requires_grad) # --> False




