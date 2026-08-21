import torch
from torch import nn
from torch.nn import functional as F
from torch import optim


class TransformerModel(nn.Module):
    """
    Defining a base transformer model class to make a reusable transformer model. The class is expandable
    to accommodate the later versions and change which might be tested against the base model
    """
    def __init__(self):
        super(TransformerModel, self).__init__()
