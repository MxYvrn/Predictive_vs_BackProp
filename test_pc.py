"""Correctness checks for the hand-written predictive coding math.

Run:  python test_pc.py

1. The inference nudge equals -eta * dF/dx (autograd on the energy).
2. The local weight/bias update equals dF/dW, dF/db (autograd on the energy).
3. With no inference steps (T=0) only the top layer gets a signal, and it
   exactly equals backprop's top-layer gradient.
4. Theory check: with a tiny output nudge and inference run to convergence,
   PC's weight updates match backprop's gradients in every layer.
"""

import torch
import torch.nn.functional as F

from models import MLP, relu
from pc import compute_errors, energy, inference_step, local_weight_grads

torch.manual_seed(0)
DT = torch.float64


def setup(sizes=(6, 5, 5, 5, 3), B=4):
    model = MLP(sizes, seed=1, dtype=DT)
    xb = torch.rand(B, sizes[0], dtype=DT)
    yb = torch.randint(0, sizes[-1], (B,))
    target = F.one_hot(yb, sizes[-1]).to(DT)
    with torch.no_grad():
        x = [s.clone() for s in model.forward(xb, keep_states=True)]
    return model, xb, target, x


def random_state(model, x, target):
    """Perturb hidden states so errors are nonzero everywhere."""
    x = [s.clone() for s in x]
    for l in range(1, model.L):
        x[l] = x[l] + 0.3 * torch.randn_like(x[l])
    x[-1] = target
    return x


def autograd_energy(model, x, wrt_states=True):
    xs = [s.clone().requires_grad_(wrt_states) for s in x]
    ws = [w.detach().clone().requires_grad_() for w in model.weights]
    bs = [b.detach().clone().requires_grad_() for b in model.biases]
    Fval = 0
    for l in range(model.L):
        mu = relu(xs[l]) @ ws[l].T + bs[l]
        Fval = Fval + 0.5 * ((xs[l + 1] - mu) ** 2).sum(1).mean()
    return Fval, xs, ws, bs


def check(name, a, b, tol=1e-10):
    err = max((p - q).abs().max().item() for p, q in zip(a, b))
    status = "PASS" if err < tol else "FAIL"
    print(f"[{status}] {name}: max abs difference {err:.2e}")
    return err < tol


def test_inference_matches_autograd():
    model, xb, target, x = setup()
    x = random_state(model, x, target)
    eta = 0.1
    with torch.no_grad():
        eps, _ = compute_errors(model, x)
        x_new = [s.clone() for s in x]
        inference_step(model, x_new, eps, eta)
    manual = [x_new[l] - x[l] for l in range(1, model.L)]

    Fval, xs, _, _ = autograd_energy(model, x)
    # energy() averages over the batch; the per-sample update is B * dF/dx
    B = x[0].shape[0]
    grads = torch.autograd.grad(Fval, xs[1:model.L])
    auto = [-eta * B * g for g in grads]
    return check("inference nudge == -eta * dF/dx", manual, auto)


def test_weight_grads_match_autograd():
    model, xb, target, x = setup()
    x = random_state(model, x, target)
    with torch.no_grad():
        eps, a = compute_errors(model, x)
        gw, gb = local_weight_grads(eps, a)
    Fval, _, ws, bs = autograd_energy(model, x, wrt_states=False)
    auto = torch.autograd.grad(Fval, ws + bs)
    ok1 = check("local weight update == dF/dW", gw, auto[: model.L])
    ok2 = check("local bias update   == dF/db", gb, auto[model.L:])
    return ok1 and ok2


def bp_grads(model, xb, target):
    ws = [w.detach().clone().requires_grad_() for w in model.weights]
    h = xb
    for w, b in zip(ws, model.biases):
        h = relu(h) @ w.T + b.detach()
    loss = 0.5 * ((target - h) ** 2).sum(1).mean()
    return torch.autograd.grad(loss, ws)


def test_T0_top_layer_equals_backprop():
    model, xb, target, x = setup()
    x[-1] = target
    with torch.no_grad():
        eps, a = compute_errors(model, x)
        gw, _ = local_weight_grads(eps, a)
    true = bp_grads(model, xb, target)
    ok = check("T=0: top-layer PC update == backprop gradient", [gw[-1]], [true[-1]])
    lower_zero = all(g.abs().max().item() == 0 for g in gw[:-1])
    print(f"[{'PASS' if lower_zero else 'FAIL'}] T=0: lower layers get no signal yet")
    return ok and lower_zero


def settle(model, x, target, beta, soft, steps=3000, eta=0.1):
    """Run inference to convergence with a small nudge toward the label.

    soft=True : the output layer stays free and feels an extra pull
                beta * (target - x_L)   (the equilibrium-propagation nudge)
    soft=False: the output is hard-clamped to mu_L + beta * (target - mu_L)
    """
    x = [s.clone() for s in x]
    mu_L = x[-1].clone()
    if not soft:
        x[-1] = mu_L + beta * (target - mu_L)
    for _ in range(steps):
        eps, _ = compute_errors(model, x)
        if soft:
            x_L = x[-1] + eta * (-eps[-1] + beta * (target - x[-1]))
        inference_step(model, x, eps, eta)
        if soft:
            x[-1] = x_L
    eps, a = compute_errors(model, x)
    gw, _ = local_weight_grads(eps, a)
    return [g / beta for g in gw]


def compare(gw, true):
    rows = []
    for p, q in zip(gw, true):
        rows.append((((p * q).sum() / (p.norm() * q.norm())).item(),
                     ((p - q).norm() / q.norm()).item()))
    return rows


def test_small_nudge_equals_backprop():
    model, xb, target, x = setup()
    beta = 1e-4
    true = bp_grads(model, xb, target)
    ok = True
    with torch.no_grad():
        soft = compare(settle(model, x, target, beta, soft=True), true)
        hard = compare(settle(model, x, target, beta, soft=False), true)
    for l, (cos, rel) in enumerate(soft, start=1):
        good = cos > 0.9999 and rel < 1e-3
        ok &= good
        print(f"[{'PASS' if good else 'FAIL'}] soft nudge, layer {l}: "
              f"cosine {cos:.6f}, relative error {rel:.1e}")
    print("       (for comparison, hard clamp as used in training is only approximate:)")
    for l, (cos, rel) in enumerate(hard, start=1):
        print(f"[INFO] hard clamp, layer {l}: cosine {cos:.4f}, relative error {rel:.2f}")
    return ok


if __name__ == "__main__":
    results = [
        test_inference_matches_autograd(),
        test_weight_grads_match_autograd(),
        test_T0_top_layer_equals_backprop(),
        test_small_nudge_equals_backprop(),
    ]
    print("\nALL PASSED" if all(results) else "\nSOME CHECKS FAILED")
    raise SystemExit(0 if all(results) else 1)
