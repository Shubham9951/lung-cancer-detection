import torch
from model import CNN3D

model = CNN3D()
model.load_state_dict(torch.load("saved_model.pth"))
model.eval()

# Dummy input test
x = torch.randn(1, 1, 64, 128, 128)
pred = model(x)

print("Prediction:", pred.item())