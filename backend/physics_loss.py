
import torch
from derivatives import calculate_derivatives

alpha = 0.01

def calculate_physics_loss(model, x, t):

    # Calculate temperature and derivatives
    T, T_t, T_x, T_xx = calculate_derivatives(
        model, x, t
    )

    # Heat equation residual
    residual = T_t - alpha * T_xx

    # Calculate mean squared physics error
    loss = torch.mean(residual ** 2)

    return loss
