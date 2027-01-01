"""Backprop training step: forward pass -> loss -> autograd -> Adam."""

import torch
import torch.nn.functional as F


def loss_fn(logits, y, kind="ce"):
    if kind == "ce":
        return F.cross_entropy(logits, y)
    if kind == "mse":
        # Same objective PC uses at its output layer:
        # 1/2 * ||onehot - logits||^2, summed over classes, averaged over batch
        onehot = F.one_hot(y, logits.shape[1]).to(logits.dtype)
        return 0.5 * ((onehot - logits) ** 2).sum(1).mean()
    raise ValueError(kind)


def bp_train_step(model, opt, xb, yb, loss_kind="ce"):
    opt.zero_grad(set_to_none=True)
    logits = model.forward(xb)
    loss = loss_fn(logits, yb, loss_kind)
    loss.backward()
    opt.step()

    with torch.no_grad():
        acc = (logits.argmax(1) == yb).float().mean().item()
        grad_norms = [w.grad.norm().item() for w in model.weights]
    return {"loss": loss.item(), "acc": acc, "grad_norms": grad_norms}
