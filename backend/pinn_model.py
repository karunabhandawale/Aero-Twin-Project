
import torch
import torch.nn as nn

class PINN(nn.Module):

    def __init__(self):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(2, 32),
            nn.Tanh(),

            nn.Linear(32, 32),
            nn.Tanh(),

            nn.Linear(32, 32),
            nn.Tanh(),

            nn.Linear(32, 1)
        )

    def forward(self, inputs):
        return self.network(inputs)


if __name__ == "__main__":

    model = PINN()

    test_input = torch.tensor(
        [[0.5, 0.2]],
        dtype=torch.float32
    )

    output = model(test_input)

    print("PINN model created successfully!")
    print("Predicted temperature:", output.item())
