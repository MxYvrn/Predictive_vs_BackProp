"""Predictive coding training step, written out by hand (no autograd).

One training step on a batch:
    1. Clamp     x_0 = image, x_L = one-hot label
    2. Init      hidden x_l = feedforward prediction (so hidden errors start at 0)
    3. Inference repeat T times: nudge hidden x_l downhill on the energy
    4. Learn     update weights and biases once, from the settled errors

Energy:      F = 1/2 * sum_l ||eps_l||^2,     eps_l = x_l - mu_l
Inference:   x_l += eta_x * ( -eps_l + ReLU'(x_l) * W_{l+1}^T eps_{l+1} )
Learning:    dF/dW_l = -eps_l ReLU(x_{l-1})^T     dF/db_l = -eps_l
             (averaged over the batch and handed to Adam as the "gradient")

Every update uses only quantities from adjacent layers: that locality is the
point of predictive coding, and why autograd is not used here.
"""

import torch
import torch.nn.functional as F

from models import relu, relu_grad


def compute_errors(model, x):
    """eps[l] = x_l - mu_l for l = 1..L (eps[0] is unused and set to None).
    Also returns the activations a[l] = ReLU(x_l) for l = 0..L-1."""
    a = [relu(xl) for xl in x[:-1]]
    eps = [None]
    for l, (w, b) in enumerate(zip(model.weights, model.biases)):
        eps.append(x[l + 1] - (a[l] @ w.T + b))
    return eps, a


def energy(eps):
    """Mean over the batch of 1/2 * sum of squared errors over all layers."""
    return sum(0.5 * (e ** 2).sum(1).mean() for e in eps[1:])


def inference_step(model, x, eps, eta_x):
    """One nudge of every hidden layer (x_0 and x_L stay clamped). In place."""
    L = model.L
    for l in range(1, L):
        # model.weights[l] is W_{l+1}; in row-batch form W^T eps = eps @ W
        pull_from_above = relu_grad(x[l]) * (eps[l + 1] @ model.weights[l])
        x[l] = x[l] + eta_x * (-eps[l] + pull_from_above)


def local_weight_grads(eps, a):
    """dF/dW and dF/db for every layer, from settled errors (batch mean)."""
    B = a[0].shape[0]
    gw = [-(eps[l + 1].T @ a[l]) / B for l in range(len(a))]
    gb = [-eps[l + 1].mean(0) for l in range(len(a))]
    return gw, gb


@torch.no_grad()
def pc_train_step(model, opt, xb, yb, T, eta_x, compare_bp=False):
    L = model.L
    target = F.one_hot(yb, model.sizes[-1]).to(xb.dtype)

    # 1 + 2: feedforward init, then clamp the output to the label
    x = model.forward(xb, keep_states=True)
    logits = x[L]
    acc = (logits.argmax(1) == yb).float().mean().item()
    x = [s.detach().clone() for s in x]
    x[L] = target

    # 3: inference
    energies = []
    for _ in range(T):
        eps, _ = compute_errors(model, x)
        energies.append(energy(eps).item())
        inference_step(model, x, eps, eta_x)
    eps, a = compute_errors(model, x)  # errors at the settled state
    energies.append(energy(eps).item())

    # 4: local learning
    gw, gb = local_weight_grads(eps, a)

    out = {
        "acc": acc,
        "ff_loss": 0.5 * ((target - logits) ** 2).sum(1).mean().item(),
        "energies": energies,  # T+1 values: before each nudge, plus final
        "layer_err": [(e ** 2).sum(1).mean().item() for e in eps[1:]],
        "grad_norms": [g.norm().item() for g in gw],
    }

    if compare_bp:
        out["bp_cosine"] = bp_cosine(model, xb, target, gw)

    for w, b, g_w, g_b in zip(model.weights, model.biases, gw, gb):
        w.grad, b.grad = g_w, g_b
    opt.step()
    return out


def bp_cosine(model, xb, target, gw):
    """Cosine similarity, per layer, between PC's weight update and the true
    backprop gradient of the same objective (MSE at the output). 1.0 means PC
    computed exactly backprop's direction; 0.0 means no useful signal."""
    with torch.enable_grad():
        ws = [w.detach().clone().requires_grad_() for w in model.weights]
        h = xb
        for w, b in zip(ws, model.biases):
            h = relu(h) @ w.T + b.detach()
        loss = 0.5 * ((target - h) ** 2).sum(1).mean()
        true = torch.autograd.grad(loss, ws)
    cos = []
    for g_pc, g_bp in zip(gw, true):
        denom = g_pc.norm() * g_bp.norm()
        cos.append((g_pc * g_bp).sum().div(denom).item() if denom > 0 else 0.0)
    return cos
