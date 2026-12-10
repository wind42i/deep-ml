import torch
import torch.nn as nn

def train_neuron(features: torch.Tensor, labels: torch.Tensor, initial_weights: torch.Tensor, initial_bias: float, learning_rate: float, epochs: int) -> tuple[list[float], float, list[float]]:
    w = initial_weights.clone().detach().float().requires_grad_(True)
    b = torch.tensor(initial_bias).float().requires_grad_(True)
    x = features.float()
    y = labels.float()
    optimizer = torch.optim.SGD([w, b], lr=learning_rate)
    mse_values = []

    for _ in range(epochs):
        z = torch.matmul(x, w) + b
        probs = torch.sigmoid(z)
        mse = torch.mean((probs - y) ** 2)
        mse_values.append(round(mse.item(), 4))
        optimizer.zero_grad()
        mse.backward()
        optimizer.step()

    w_rounded = []
    for val in w.tolist():
        w_rounded.append(round(val, 4))

    b_rounded = round(b.item(), 4)
    return w_rounded, b_rounded, mse_values
    pass