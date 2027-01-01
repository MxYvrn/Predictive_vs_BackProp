"""The shared MLP used by both algorithms.

Both backprop and predictive coding use exactly this network: same layer
sizes, same He initialization, same random seed. Only the training rule
differs (backprop.py vs pc.py).

Notation (matches the explanation in the README):
    x_0          = the image (784 pixels)
    mu_l         = W_l . ReLU(x_{l-1}) + b_l     prediction of layer l
    x_L          = output logits (10 values)

In plain feedforward mode, x_l = mu_l for every layer. Python lists are
0-based, so weights[i] is W_{i+1}: it maps layer i to layer i+1.
"""

import math

import torch


def relu(x):
    return torch.clamp_min(x, 0.0)


def relu_grad(x):
    return (x > 0).to(x.dtype)


class MLP:
    def __init__(self, sizes, seed=0, dtype=torch.float32):
        """sizes: e.g. [784, 256, 256, 10] = 2 hidden layers of 256."""
        self.sizes = list(sizes)
        self.L = len(sizes) - 1  # number of weight layers
        g = torch.Generator().manual_seed(seed)
        self.weights, self.biases = [], []
        for n_in, n_out in zip(sizes[:-1], sizes[1:]):
            # He (Kaiming) normal init, the standard choice for ReLU
            w = torch.randn(n_out, n_in, generator=g, dtype=dtype) * math.sqrt(2.0 / n_in)
            b = torch.zeros(n_out, dtype=dtype)
            self.weights.append(w.requires_grad_())
            self.biases.append(b.requires_grad_())

    def parameters(self):
        return self.weights + self.biases

    def forward(self, x0, keep_states=False):
        """Feedforward pass. Returns the logits, or every layer's state x_l
        if keep_states=True (used by PC to initialise inference)."""
        states = [x0]
        x = x0
        for w, b in zip(self.weights, self.biases):
            x = relu(x) @ w.T + b
            states.append(x)
        return states if keep_states else x

    def num_params(self):
        return sum(p.numel() for p in self.parameters())

    @torch.no_grad()
    def accuracy(self, x, y, chunk=10000):
        correct = 0
        for i in range(0, len(x), chunk):
            logits = self.forward(x[i: i + chunk])
            correct += (logits.argmax(1) == y[i: i + chunk]).sum().item()
        return correct / len(x)


def make_sizes(depth, width, n_in=784, n_out=10):
    """depth hidden layers of `width` neurons each."""
    return [n_in] + [width] * depth + [n_out]
