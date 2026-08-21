import torch
import torchvision.models as models

"""
After the model are trained, we save and export those for further use. This step allows us to either use the raw models 
or further train it (Supervised-Fine Tuning) to induce specific task based approach.  

PyTorch models store the learned parameters in an internal state dictionary, called the `state_dict`. These can be persisted
via torch.save method
"""

model = models.resnet18(weights='imagenet')
torch.save(model.state_dict(), 'model_weights.pth')

"""
To load a model's weights, we need to recreate the model instance first, which then allows us to load the weights using
the load_state_dict() method
"""

new_model = models.resnet18()
loaded_model = torch.load_state_dict(torch.load('model_weights.pth', weights_only=True))
loaded_model.eval() # Allows us to run the inference by setting norm and dropout layers to eval mode

"""
We can also save the models with its entire state. Saving the model solely with weights might be inconsistent when 
dealing with custom models outside the scope of the model training. We may use the save(), while passing the entire model
as an argument. This allows us to save the model class as a packed structure and weights combination.
"""
torch.save(model, "model_path.pth")

load_new_model = torch.load("model_path.pth", weights_only=False)

