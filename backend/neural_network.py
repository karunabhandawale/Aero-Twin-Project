
import torch
import torch.nn as nn

# Create a neural network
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


# Create the model
model = TemperatureModel()

# Give input: x, y, time
input_data = torch.tensor([[0.5, 0.5, 0.1]])

# Predict temperature
prediction = model(input_data)

print("AeroTwin Temperature Prediction:")
print(prediction.item())
