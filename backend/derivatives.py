
import torch

def calculate_derivatives(model, x, t):

    inputs = torch.cat((x, t), dim=1)

    T = model(inputs)

    # First derivative with respect to x
    T_x = torch.autograd.grad(
        T,
        x,
        torch.ones_like(T),
        create_graph=True
    )[0]

    # Second derivative with respect to x
    T_xx = torch.autograd.grad(
        T_x,
        x,
        torch.ones_like(T_x),
        create_graph=True
    )[0]

    # First derivative with respect to time
    T_t = torch.autograd.grad(
        T,
        t,
        torch.ones_like(T),
        create_graph=True
    )[0]

    return T, T_t, T_x, T_xx
