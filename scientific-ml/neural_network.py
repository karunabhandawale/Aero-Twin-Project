
import torch
import torch.nn as nn

# Neural network
class TemperatureModel(nn.Module):

    def __init__(self):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(2, 16),
            nn.Tanh(),
            nn.Linear(16, 16),
            nn.Tanh(),
            nn.Linear(16, 1)
        )

    def forward(self, x):
        return self.network(x)


# Create model
model = TemperatureModel()

# Sample training data
coordinates = torch.tensor([
    [0.0, 0.0],
    [1.0, 0.0],
    [0.0, 1.0],
    [1.0, 1.0],
    [0.5, 0.5]
])

temperatures = torch.tensor([
    [100.0],
    [80.0],
    [80.0],
    [60.0],
    [75.0]
])

# Loss and optimizer
loss_function = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

# Training
for epoch in range(1000):

    predictions = model(coordinates)

    loss = loss_function(predictions, temperatures)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

print("Training completed!")

# Test prediction
test_point = torch.tensor([[0.5, 0.5]])

prediction = model(test_point)

print("Predicted Temperature:", prediction.item())
