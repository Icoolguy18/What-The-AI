import torch
from torch import nn
from torch.utils.data import  DataLoader
from torchvision import datasets
from torchvision.transforms import v2

"""
Optimization of the model parameter is another way to put in the training step for the model. Training is an iterative 
process, wherein each iteration the model tries to make a best guess for the feature input. We compare this against the 
specific target output and calculate its error (loss), collect the derivatives of the error with respect to the params
(gradient) and optimize the parameters using gradient descent following a backward propogation. 
"""

training_data = datasets.FashionMNIST(
    root="./data",
    train=True,
    download=True,
    transform=v2.Compose[(v2.ToImage(), v2.ToDtype(torch.float32, scale=True))],
)

test_data = datasets.FashionMNIST(
    root="./data",
    train=False,
    download=True,
    transform=v2.Compose[(v2.ToImage(), v2.ToDtype(torch.float32, scale=True))],
)

train_loader = DataLoader(training_data, batch_size=64)
test_loader = DataLoader(test_data, batch_size=64)

class NeuralNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.flat = nn.Flatten()
        self.linear_relu_stack = nn.Sequential(
            nn.Linear(28 * 28, 512),
            nn.ReLU(),
            nn.Linear(512, 512),
            nn.ReLU(),
            nn.Linear(512, 10),
        )

    def forward(self, x):
        x = self.flat(x)
        logits = self.linear_relu_stack(x)
        return logits

model = NeuralNet()

#-----  1. Hyperparameters Tuning   -----
"""
Hyperparameters are the adjustable parameters which let us control and optimize model training process. The different 
hyperparameter values affect the model training and convergence in their own ways (Hyperparameter Tuning). 
"""

learning_rate = 1e-3
batch_size = 64
epochs = 10

#-----   2. Optimization loop  -----
"""
Once we establish our model hyperparameters, we train the model with an optimization loop. Each iteration of the loop is 
called Epoch
The steps of each epoch are 
    1. Train Loop: iterate over training data and back-propagate with gradient to achieve convergence
    2. Validation Loop: Test the model (forward pass) against test data to verify and track unseen data performance
 """

#   2.1. Loss Function
"""
Loss function is the error calculator for the model. The loss function is a function which defines how or what we want to
check when we compare the model outputs againsts the original values. We treat loss function like a negative  degree of 
correctness, the larger the value, the further we stray from the actual values. This is what feeds the model the "punishment"
mechanism, where a greater loss means higher punishment. This is why the loss function is subjective to the training model
and the expected output. Using MSE is not correct when we are trying to map a 10 class classification
"""
input_tensor = torch.randn(2,3)
output_tensor = torch.ranhd(3)
binCrsEntLoss = nn.functional.binary_cross_entropy_with_logits(input_tensor, output_tensor)
crossEntLoss = nn.functional.binary_cross_entropy_with_logits()

#   2.3 Optimizer
"""
The optimizer is a guide in the process of optimization. Optimizer or Optimization Algorithms are algorithms which define 
the process of optimization. The most common which we discuss is the gradient decent, which based on the calculated gradient
of the loss try to find the minima of the hypothetical multi-dimensional plot of loss function. 
"""

optimizerAdam = torch.optim.Adam(    # Adam is a part of `Ada` family of optimizers which uses Stochastic Gradient Decent
    model.parameters(),
    lr=learning_rate
)


#-----  Implementation  -----

def train_loop(dataloader, model, loss_fn, optimizer):
    """
    Initializing the training loop with a set of default methods
    :param dataloader: A data loader class
    :param model: A neural network class inheriting from the nn.Module
    :param loss_fn: A loss function defined to calculate the loss
    :param optimizer: An optimization algorithm
    :return: None. This trains the model in return
    """
    model.train()
    for batch, (X, y) in enumerate(dataloader):
        pred = model(X)
        loss = loss_fn(pred, y)

        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
        #clears the gradient of all optimized tensors. Ran after both the loss.backward() and optim.step() are run

        if batch % 100 == 0:
            loss, current = loss.item(), batch * batch_size + len(X)
            print(f"loss: {loss}, current: {current}, total: {current+len(X)}")


def test_loop(loss_fn, dataloader, model):
    """
    Initializing a test loop with a set of default methods
    We set the model to evaluation mode
    :param dataloader:
    :param model:
    :param loss_fn:
    :return:
    """

    model.eval()
    size = len(dataloader.dataset)
    num_batches = len(dataloader)
    test_loss, correct = 0, 0

    # Evaluating the model with torch.no_grad() ensures that no gradients are computed during test mode
    # also serves to reduce unnecessary gradient computations and memory usage for tensors with requires_grad=True
    with torch.no_grad():
        for X, y in dataloader:
            pred = model(X)
            test_loss += loss_fn(pred, y).item()
            correct += (pred.argmax(1) == y).type(torch.float).sum().item()


    test_loss /= num_batches
    correct /= size
    print(f"Test Error: \n Accuracy: {(100*correct):>0.1f}%, avg loss: {test_loss:>8f}\n")


loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.SGD(model.parameters(), lr=learning_rate)
for epoch in range(epochs):
    print(f"------------    Epoch {epoch+1}     ------------")
    train_loop(dataloader=train_loader, model=model, loss_fn=loss_fn, optimizer=optimizer)
    test_loop(loss_fn=loss_fn, dataloader=test_loader, model=model)

print("done")

