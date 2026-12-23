
import torch
import torch.nn as nn
import torch.optim as optim

# 1. Create sample input data
# Columns: X position, Y position, Time

X = torch.rand(100, 3)

# 2. Create sample temperature values
# This is our example temperature formula

Y = (
    100 * torch.exp(-5 * ((X[:, 0] - 0.5)**2 +
                          (X[:, 1] - 0.5)**2))
    * torch.exp(-X[:, 2])
).reshape(-1, 1)

# 3. Create neural network
class TemperatureModel(nn.Module):

    def __init__(self):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(3, 32),
            nn.Tanh(),
            nn.Linear(32, 32),
            nn.Tanh(),
            nn.Linear(32, 1)
        )

    def forward(self, x):
        return self.network(x)


# 4. Create model
model = TemperatureModel()

# 5. Define loss function
criterion = nn.MSELoss()

# 6. Define optimizer
optimizer = optim.Adam(model.parameters(), lr=0.01)

# 7. Train model
epochs = 1000

for epoch in range(epochs):

    prediction = model(X)

    loss = criterion(prediction, Y)

    optimizer.zero_grad()

    loss.backward()

    optimizer.step()

    if (epoch + 1) % 100 == 0:
        print(
            f"Epoch [{epoch+1}/{epochs}], "
            f"Loss: {loss.item():.6f}"
        )

# 8. Test model
test_input = torch.tensor([[0.5, 0.5, 0.2]])

with torch.no_grad():
    predicted_temperature = model(test_input)

print("\nAeroTwin Temperature Prediction:")
print(predicted_temperature.item())

torch.save(model.state_dict(), "temperature_model.pth")

print("Model saved successfully!")