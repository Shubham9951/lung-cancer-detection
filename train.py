import torch
from torch.utils.data import DataLoader
from dataset import LungDataset
from model import CNN3D

# Example labels (replace with real)
import os

data_dir = "data/"
folders = os.listdir(data_dir)

labels = {}
for i, folder in enumerate(folders):
    labels[folder] = i % 2   # temporary labels (0/1)

dataset = LungDataset("data/", labels)
loader = DataLoader(dataset, batch_size=2, shuffle=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = CNN3D().to(device)
criterion = torch.nn.BCELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

for epoch in range(2):
    model.train()
    total_loss = 0

    for data, labels in loader:
        data, labels = data.to(device), labels.to(device).unsqueeze(1)

        outputs = model(data)
        loss = criterion(outputs, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    print(f"Epoch {epoch+1}, Loss: {total_loss:.4f}")

torch.save(model.state_dict(), "saved_model.pth")