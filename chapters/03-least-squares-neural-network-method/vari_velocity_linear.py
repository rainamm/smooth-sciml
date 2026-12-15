#!/usr/bin/env python3
"""Least-squares ReLU network for a variable-velocity advection-reaction PDE.

Notebook conversion: beta=(1, 2*x), gamma=1, f=0 on (0, 1)^2.
The exact solution jumps across y=x**2+0.2. Outputs are saved to files,
so the script runs without Jupyter or an interactive matplotlib backend.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib import cm
from matplotlib.lines import Line2D
from torch import nn
from torch.nn import functional as F


class DirectionalInputLayer(nn.Module):
    """2D input layer with angular parameterization of its weight vectors."""

    def __init__(self, width: int):
        super().__init__()
        self.thetas = nn.Parameter(torch.empty(1, width))
        self.bias = nn.Parameter(torch.empty(width))

    def forward(self, points: torch.Tensor) -> torch.Tensor:
        w1 = torch.sin(self.thetas)
        w2 = -torch.cos(self.thetas)
        return points[:, :1] @ w1 + points[:, 1:2] @ w2 + self.bias


class TwoLayerDNN(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.fc1mu = DirectionalInputLayer(width)
        self.fc2mu = nn.Linear(width, width)
        self.fc3mu = nn.Linear(width, 1)

    def forward(self, points: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.fc1mu(points))
        return self.fc3mu(F.relu(self.fc2mu(x)))


def initialize_input_layer(model: TwoLayerDNN, *, original_init: bool):
    width = model.fc1mu.bias.numel()
    x_count = width // 2
    y_count = width - x_count
    with torch.no_grad():
        model.fc1mu.thetas[0, :x_count] = math.pi / 2
        # The source notebook uses theta=0 and nonpositive bias, giving
        # -y-b and inactive y-oriented ReLUs for y>=0; use +y-b by default.
        model.fc1mu.thetas[0, x_count:] = 0 if original_init else math.pi
        model.fc1mu.bias[:x_count] = -torch.arange(
            x_count, device=model.fc1mu.bias.device, dtype=model.fc1mu.bias.dtype
        ) / x_count
        model.fc1mu.bias[x_count:] = -torch.arange(
            y_count, device=model.fc1mu.bias.device, dtype=model.fc1mu.bias.dtype
        ) / y_count


def exact_solution(points: torch.Tensor) -> torch.Tensor:
    x, y = points[:, 0], points[:, 1]
    base = torch.exp(-x) * (y - x.square())
    return torch.where(y < x.square() + 0.2, base, base + 2 * torch.exp(-x))


def inflow_data(points: torch.Tensor) -> torch.Tensor:
    x, y = points[:, 0], points[:, 1]
    base = torch.exp(-x) * (y - x.square())
    return torch.where(y >= 0.2, base + 2 * torch.exp(-x), base)[:, None]


def velocity(points: torch.Tensor) -> torch.Tensor:
    return torch.stack((torch.ones_like(points[:, 0]), 2 * points[:, 0]), dim=-1)


def make_points(n: int, *, device, dtype):
    h = 1 / n
    centers = (torch.arange(n, device=device, dtype=dtype) + 0.5) * h
    xx, yy = torch.meshgrid(centers, centers, indexing="ij")
    interior = torch.stack((xx.flatten(), yy.flatten()), dim=-1)
    zeros = torch.zeros_like(centers)
    boundary_x0 = torch.stack((zeros, centers), dim=-1)
    boundary_y0 = torch.stack((centers, zeros), dim=-1)
    return interior, boundary_x0, boundary_y0, h


def directional_derivative(model, points: torch.Tensor, *, step: float, normalized: bool):
    beta = velocity(points)
    beta_norm = torch.linalg.vector_norm(beta, dim=1, keepdim=True)
    direction = beta / beta_norm
    du_dn = (model(points) - model(points - step * direction)) / step
    return du_dn if normalized else du_dn * beta_norm


def losses(model, interior, boundary_x0, boundary_y0, *, h: float, step: float):
    du_beta = directional_derivative(model, interior, step=step, normalized=False)[:, 0]
    u = model(interior)[:, 0]
    bulk = (du_beta + u).square().sum() * h * h  # f=0, gamma=1.
    bcx = ((model(boundary_x0) - inflow_data(boundary_x0))[:, 0]).square().sum() * h
    bcy = (((model(boundary_y0) - inflow_data(boundary_y0))[:, 0]).square()
           * 2 * boundary_y0[:, 0]).sum() * h
    return bulk, bcx, bcy


def metrics(model, interior, boundary_x0, boundary_y0, *, h: float, step: float):
    with torch.no_grad():
        true = exact_solution(interior)
        prediction = model(interior)[:, 0]
        norm = torch.sqrt((true.square().sum()) * h * h)
        err_l2 = torch.sqrt(((prediction - true).square().sum()) * h * h) / norm
        normalized_beta = directional_derivative(model, interior, step=step, normalized=True)[:, 0]
        beta_norm = torch.linalg.vector_norm(velocity(interior), dim=1)
        true_deriv = -true / beta_norm  # beta dot grad u + u = 0, away from jump.
        e2 = ((true - prediction).square() + (true_deriv - normalized_beta).square()).sum() * h * h
        norm2 = (true.square() + true_deriv.square()).sum() * h * h
        relative_beta = torch.sqrt(e2 / norm2)
        bulk, bcx, bcy = losses(model, interior, boundary_x0, boundary_y0, h=h, step=step)
    return {"relative_l2_error": float(err_l2), "relative_beta_graph_error": float(relative_beta),
            "bulk_loss": float(bulk), "inflow_x0_loss": float(bcx), "inflow_y0_loss": float(bcy),
            "total_loss": float(bulk + bcx + bcy)}


def save_plots(model, output: Path, *, n: int, device, dtype, loss_record):
    # Grid for 3D plots (the notebook reshapes with x as the outer index).
    xs = torch.linspace(0, 1, n + 1, device=device, dtype=dtype)
    ys = torch.linspace(0, 1, n + 1, device=device, dtype=dtype)
    xx, yy = torch.meshgrid(xs, ys, indexing="xy")
    test = torch.stack((xx.flatten(), yy.flatten()), dim=-1)
    with torch.no_grad():
        pred = model(test).reshape(n + 1, n + 1).cpu().numpy()
        true = exact_solution(test).reshape(n + 1, n + 1).cpu().numpy()
        first = model.fc1mu(test)
        second = model.fc2mu(F.relu(first))
        first = first.cpu().numpy()
        second = second.cpu().numpy()
    X, Y = xx.cpu().numpy(), yy.cpu().numpy()

    for label, z in [("exact", true), ("predicted", pred)]:
        fig = plt.figure(figsize=(7, 5))
        ax = fig.add_subplot(111, projection="3d")
        ax.plot_surface(X, Y, z, cmap=cm.coolwarm, linewidth=0, antialiased=False)
        ax.view_init(elev=30, azim=-50)
        ax.set(xlabel="x", ylabel="y", zlabel="u", title=f"{label.title()} solution")
        fig.savefig(output / f"linear_{label}_surface.png", dpi=160, bbox_inches="tight")
        plt.close(fig)

    # Diagonal profile (x, 1-x) retained from the notebook.
    line = torch.linspace(0, 1, n + 1, device=device, dtype=dtype)
    diag = torch.column_stack((line, 1 - line))
    with torch.no_grad():
        numerical = model(diag)[:, 0].cpu().numpy()
        analytical = exact_solution(diag).cpu().numpy()
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(line.cpu().numpy(), numerical, label="NN approximation")
    ax.plot(line.cpu().numpy(), analytical, "--", label="Exact solution")
    ax.set(xlabel="x", ylabel="u(x,1-x)", title="Diagonal profile")
    ax.legend()
    fig.savefig(output / "linear_diagonal_profile.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    # First/second layer activation boundaries, plus exact discontinuity curve.
    fig, ax = plt.subplots(figsize=(6, 6))
    for arr, color, style in ((first, "tab:blue", "--"), (second, "tab:red", "-")):
        for j in range(arr.shape[1]):
            z = arr[:, j].reshape(n + 1, n + 1)
            if z.min() < 0 < z.max():
                ax.contour(X, Y, z, levels=[0], colors=[color], linewidths=0.55, linestyles=style)
    curve_x = np.linspace(0, math.sqrt(0.8), 300)
    ax.plot(curve_x, curve_x**2 + 0.2, color="tab:green", lw=2, ls="--")
    ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="x", ylabel="y", title="Neuron break lines and interface")
    ax.set_aspect("equal")
    ax.legend(handles=[Line2D([0], [0], color="tab:blue", linestyle="--", label="First layer"),
                       Line2D([0], [0], color="tab:red", label="Second layer"),
                       Line2D([0], [0], color="tab:green", linestyle="--", label="Interface")], loc="upper left")
    fig.savefig(output / "linear_neuron_partitions.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    if loss_record:
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.semilogy(np.arange(1, len(loss_record) + 1), np.maximum(loss_record, 1e-30))
        ax.set(xlabel="Epoch", ylabel="Least-squares loss", title="Training history")
        fig.savefig(output / "linear_loss.png", dpi=160, bbox_inches="tight")
        plt.close(fig)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--epochs", type=int, default=200000, help="Training steps (as in notebook).")
    p.add_argument("--n", type=int, default=100, help="Quadrature cells along each spatial axis.")
    p.add_argument("--width", type=int, default=60, help="Neurons in each hidden layer.")
    p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    p.add_argument("--dtype", choices=("float32", "float64"), default="float32")
    p.add_argument("--lr", type=float, default=1e-2)
    p.add_argument("--lr-decay-every", type=int, default=20000)
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--log-every", type=int, default=1000)
    p.add_argument("--original-init", action="store_true",
                   help="Reproduce original sign choice for y-oriented input neurons.")
    p.add_argument("--output-dir", type=Path, default=Path("results/variable_velocity_linear"))
    p.add_argument("--evaluate-only", action="store_true", help="Load existing checkpoint and generate figures.")
    p.add_argument("--smoke-test", action="store_true", help="Small CPU run to check execution end-to-end.")
    return p.parse_args()


def main():
    args = parse_args()
    if args.smoke_test:
        args.epochs, args.n, args.width, args.device = 2, 12, 12, "cpu"
        args.log_every = 1
    if args.n < 2 or args.width < 2 or args.epochs < 0:
        raise ValueError("n>=2, width>=2, epochs>=0 are required")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable. Try --device cpu.")
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else
                          "cpu" if args.device == "auto" else args.device)
    dtype = torch.float32 if args.dtype == "float32" else torch.float64
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    interior, boundary_x0, boundary_y0, h = make_points(args.n, device=device, dtype=dtype)
    step = h / 10  # Notebook's backward-difference step.
    model = TwoLayerDNN(args.width).to(device=device, dtype=dtype)
    initialize_input_layer(model, original_init=args.original_init)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    checkpoint = args.output_dir / "best_model.pt"
    best_loss, best_epoch = float("inf"), None
    history = []
    print(f"Device={device}; parameters={sum(p.numel() for p in model.parameters())}; "
          f"quadrature={args.n}x{args.n}; step={step:g}")

    if not args.evaluate_only:
        for epoch in range(args.epochs):
            if epoch and args.lr_decay_every > 0 and epoch % args.lr_decay_every == 0:
                if checkpoint.exists():
                    model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
                if epoch <= 100000:  # Original scheduler condition.
                    for group in optimizer.param_groups:
                        group["lr"] *= 0.5
            optimizer.zero_grad(set_to_none=True)
            bulk, bc_x, bc_y = losses(model, interior, boundary_x0, boundary_y0, h=h, step=step)
            loss = bulk + bc_x + bc_y
            value = float(loss.detach())
            history.append(value)
            if value < best_loss:
                best_loss, best_epoch = value, epoch
                torch.save(model.state_dict(), checkpoint)
            if epoch % max(args.log_every, 1) == 0 or epoch == args.epochs - 1:
                print(f"epoch {epoch:>6d} | loss={value:.6e} | best={best_loss:.6e}", flush=True)
            loss.backward()
            optimizer.step()
    if not checkpoint.exists():
        raise FileNotFoundError(f"No checkpoint at {checkpoint}. Train first or remove --evaluate-only.")
    model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
    model.eval()
    measures = metrics(model, interior, boundary_x0, boundary_y0, h=h, step=step)
    measures.update({"device": str(device), "epochs": args.epochs, "n": args.n, "width": args.width,
                     "best_epoch": best_epoch, "best_training_loss": best_loss if best_epoch is not None else None})
    (args.output_dir / "metrics.json").write_text(json.dumps(measures, indent=2) + "\n", encoding="utf-8")
    save_plots(model, args.output_dir, n=100 if not args.smoke_test else 24,
               device=device, dtype=dtype, loss_record=history)
    print(f"Relative L2 error: {measures['relative_l2_error']:.6e}")
    print(f"Relative beta-graph norm error: {measures['relative_beta_graph_error']:.6e}")
    print(f"Saved checkpoint, metrics, and figures in {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
