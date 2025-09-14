import torch
import torch.optim as optim
import torch.nn as nn
from model import SimpleCNN
from data_loader import train_loader, val_loader

# Set device
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Number of classes (update as needed)
num_classes = len(train_loader.dataset.classes)

# Model, loss, optimizer
model = SimpleCNN(num_classes).to(device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# Training loop
num_epochs = 10
for epoch in range(num_epochs):
    model.train()
    running_loss = 0.0
    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        running_loss += loss.item() * images.size(0)
    epoch_loss = running_loss / len(train_loader.dataset)
    print(f'Epoch {epoch+1}/{num_epochs}, Loss: {epoch_loss:.4f}')

# Save model
torch.save(model.state_dict(), '../models/simple_cnn.pth')
print('Model saved to models/simple_cnn.pth')
