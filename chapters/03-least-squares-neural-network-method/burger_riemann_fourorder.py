#!/usr/bin/env python3
"""Least-squares neural network for a scalar Riemann shock.

Updated from burger_riemann_fourorder(1).ipynb. The flux is f(u)=u**4/4
by default, matching both the updated notebook's equation and executed code.
For comparison, --flux-power 3 selects the cubic-flux variant used in an
older version of the notebook.

As in the notebook, only the first time block [0, 0.2] is solved.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # Work with Python scripts and headless machines.
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib import cm
from torch import nn
from torch.nn import functional as F


class DirectionalInputLayer(nn.Module):
    """Reparameterized 2-D input weights used by the original notebook."""

    def __init__(self, width: int):
        super().__init__()
        self.thetas = nn.Parameter(torch.empty(1, width))
        self.bias = nn.Parameter(torch.empty(width))

    def forward(self, points: torch.Tensor) -> torch.Tensor:
        wx = torch.sin(self.thetas)
        wt = -torch.cos(self.thetas)
        return points[:, :1] @ wx + points[:, 1:2] @ wt + self.bias


class TwoLayerDNN(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.fc1mu = DirectionalInputLayer(width)
        self.fc2mu = nn.Linear(width, width)
        self.fc3mu = nn.Linear(width, 1)

    def forward(self, points: torch.Tensor) -> torch.Tensor:
        return self.fc3mu(F.relu(self.fc2mu(F.relu(self.fc1mu(points)))))


def initialize_input_layer(model: TwoLayerDNN, *, original_init: bool) -> None:
    """Initialize neuron breakpoints; optionally reproduce source sign choices."""
    width = model.fc1mu.bias.numel()
    x_count = width // 2
    t_count = width - x_count
    with torch.no_grad():
        # x neurons: x - b_x; time neurons: t - b_t (corrected), or
        # -t - b_t (original, which can leave those ReLU units inactive).
        model.fc1mu.thetas[0, :x_count] = math.pi / 2
        model.fc1mu.thetas[0, x_count:] = 0.0 if original_init else math.pi
        model.fc1mu.bias[:x_count] = -torch.linspace(
            -1, 1, x_count + 1, device=model.fc1mu.bias.device,
            dtype=model.fc1mu.bias.dtype,
        )[:-1]
        model.fc1mu.bias[x_count:] = -torch.linspace(
            0, 0.4, t_count + 1, device=model.fc1mu.bias.device,
            dtype=model.fc1mu.bias.dtype,
        )[:-1]


def quadrature_grid(nx: int, nt: int, end_time: float, *, device, dtype):
    hx, ht = 2.0 / nx, end_time / nt
    xx = -1 + (torch.arange(nx, device=device, dtype=dtype) + 0.5) * hx
    tt = (torch.arange(nt, device=device, dtype=dtype) + 0.5) * ht
    tgrid, xgrid = torch.meshgrid(tt, xx, indexing="ij")
    points = torch.stack((xgrid.reshape(-1), tgrid.reshape(-1)), dim=-1)
    return points, hx, ht


def exact_solution(points: torch.Tensor, flux_power: int) -> torch.Tensor:
    # Rankine-Hugoniot speed for left=1, right=0: (f(1)-f(0))/(1-0).
    shock_speed = 1.0 / flux_power
    return (points[:, 0] <= shock_speed * points[:, 1]).to(points.dtype)[:, None]


def segment_integral(model, p1, p2, *, steps: int, flux_power: int, exact: bool, space: bool):
    """Differentiable trapezoidal integral of u (space) or f(u) (time)."""
    tau = torch.linspace(0, 1, steps + 1, device=p1.device, dtype=p1.dtype)
    sample = p1[:, None, :] + (p2 - p1)[:, None, :] * tau[None, :, None]
    values = exact_solution(sample.reshape(-1, 2), flux_power) if exact else model(sample.reshape(-1, 2))
    values = values.reshape(len(p1), steps + 1)
    if not space:
        values = values.pow(flux_power) / flux_power
    w = torch.ones(steps + 1, device=p1.device, dtype=p1.dtype)
    w[0] = w[-1] = 0.5
    side_length = (p2[:, 0] - p1[:, 0]) if space else (p2[:, 1] - p1[:, 1])
    return ((values * w).sum(dim=1, keepdim=True) / steps) * side_length[:, None]


def discrete_divergence(model, points, *, nx: int, hx: float, ht: float, steps: int, flux_power: int):
    ex = torch.tensor([hx / 2, 0.0], device=points.device, dtype=points.dtype)
    et = torch.tensor([0.0, ht / 2], device=points.device, dtype=points.dtype)
    bl, br = points - ex - et, points + ex - et
    tl, tr = points - ex + et, points + ex + et
    bottom = segment_integral(model, bl, br, steps=steps, flux_power=flux_power, exact=False, space=True)
    top = segment_integral(model, tl, tr, steps=steps, flux_power=flux_power, exact=False, space=True)
    left = segment_integral(model, bl, tl, steps=steps, flux_power=flux_power, exact=False, space=False)
    right = segment_integral(model, br, tr, steps=steps, flux_power=flux_power, exact=False, space=False)
    # Initial data at t=0 and inflow data at x=-1.
    bottom_data = segment_integral(model, bl[:nx], br[:nx], steps=steps, flux_power=flux_power, exact=True, space=True)
    left_data = segment_integral(model, bl[::nx], tl[::nx], steps=steps, flux_power=flux_power, exact=True, space=False)
    bottom = torch.cat((bottom_data, bottom[nx:]), dim=0)
    # Replace the first cell of each temporal row, without modifying the autograd graph in-place.
    left = torch.cat((left_data[:, None, :], left.reshape(-1, nx, 1)[:, 1:, :]), dim=1).reshape(-1, 1)
    return (top - bottom + right - left) / (hx * ht)


def relative_l2(model, points, flux_power: int) -> float:
    """Discrete relative L2 error on a supplied set of sample points."""
    with torch.no_grad():
        prediction = model(points)[:, 0]
        truth = exact_solution(points, flux_power)[:, 0]
        return float(torch.linalg.vector_norm(prediction - truth) / torch.linalg.vector_norm(truth))


def evaluation_grid(nx: int, nt: int, t_end: float, *, device, dtype) -> torch.Tensor:
    """Uniform endpoint grid used by the updated notebook for figures/error."""
    x = torch.linspace(-1, 1, nx + 1, device=device, dtype=dtype)
    t = torch.linspace(0, t_end, nt + 1, device=device, dtype=dtype)
    tt, xx = torch.meshgrid(t, x, indexing="ij")
    return torch.stack((xx.reshape(-1), tt.reshape(-1)), dim=-1)


def save_plots(model, output: Path, *, flux_power: int, nx: int, nt: int, t_end: float, device, dtype):
    x = torch.linspace(-1, 1, nx + 1, device=device, dtype=dtype)
    t = torch.linspace(0, t_end, nt + 1, device=device, dtype=dtype)
    tt, xx = torch.meshgrid(t, x, indexing="ij")
    points = torch.stack((xx.reshape(-1), tt.reshape(-1)), dim=-1)
    with torch.no_grad():
        predicted = model(points).reshape(nt + 1, nx + 1).cpu().numpy()
        exact = exact_solution(points, flux_power).reshape(nt + 1, nx + 1).cpu().numpy()
    xnp, tnp = xx.cpu().numpy(), tt.cpu().numpy()
    for label, values in [("exact", exact), ("predicted", predicted)]:
        fig = plt.figure(figsize=(7, 5))
        ax = fig.add_subplot(111, projection="3d")
        ax.plot_surface(xnp, tnp, values, cmap=cm.coolwarm, linewidth=0, antialiased=False)
        ax.set(xlabel="x", ylabel="t", zlabel="u", title=f"{label.title()} solution")
        fig.savefig(output / f"burgers_{label}_surface.png", dpi=160, bbox_inches="tight")
        plt.close(fig)

    t_slice = t_end
    # Updated notebook: 400 midpoint samples in x at t=0.2.
    xpoints = -1 + (torch.arange(400, device=device, dtype=dtype) + 0.5) * (2.0 / 400)
    points_slice = torch.column_stack((xpoints, torch.full_like(xpoints, t_slice)))
    with torch.no_grad():
        pred_slice = model(points_slice)[:, 0].cpu().numpy()
        true_slice = exact_solution(points_slice, flux_power)[:, 0].cpu().numpy()
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(xpoints.cpu().numpy(), pred_slice, label="NN approximation")
    ax.plot(xpoints.cpu().numpy(), true_slice, label="Exact Riemann solution", linestyle="--")
    ax.set(xlabel="x", ylabel="u", title=f"Solution at t={t_slice:g}")
    ax.legend()
    fig.savefig(output / "burgers_time_slice.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--epochs", type=int, default=50000, help="Training steps (as in notebook).")
    p.add_argument("--nx", type=int, default=200, help="Spatial quadrature cells.")
    p.add_argument("--nt", type=int, default=20, help="Time quadrature cells.")
    p.add_argument("--width", type=int, default=10, help="Neurons in each hidden layer.")
    p.add_argument("--flux-power", type=int, choices=(3, 4), default=4,
                   help="4 matches updated notebook (u^4/4); 3 selects the older cubic-flux variant.")
    p.add_argument("--integration-steps", type=int, default=6, help="Trapezoidal subintervals per cell edge.")
    p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    p.add_argument("--dtype", choices=("float32", "float64"), default="float32")
    p.add_argument("--lr", type=float, default=1e-2)
    p.add_argument("--lr-decay-every", type=int, default=10000)
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--log-every", type=int, default=500)
    p.add_argument("--original-init", action="store_true",
                   help="Reproduce sign choice in source initialization (some time neurons may be inactive).")
    p.add_argument("--output-dir", type=Path, default=Path("results/burgers_riemann"))
    p.add_argument("--evaluate-only", action="store_true", help="Load existing checkpoint and generate figures.")
    p.add_argument("--smoke-test", action="store_true", help="Tiny CPU run to verify the script end-to-end.")
    return p.parse_args()


def main():
    args = parse_args()
    if args.smoke_test:
        args.epochs, args.nx, args.nt, args.device = 2, 12, 6, "cpu"
        args.log_every = 1
    if args.nx < 2 or args.nt < 1 or args.width < 2 or args.integration_steps < 1 or args.epochs < 0:
        raise ValueError("nx>=2, nt>=1, width>=2, integration-steps>=1, epochs>=0 are required")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested, but PyTorch cannot access a CUDA GPU. Try --device cpu.")
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else
                          "cpu" if args.device == "auto" else args.device)
    dtype = torch.float32 if args.dtype == "float32" else torch.float64
    args.output_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    t_end = 0.4 / 2  # The original notebook only solves the first of two time blocks.
    data, hx, ht = quadrature_grid(args.nx, args.nt, t_end, device=device, dtype=dtype)
    model = TwoLayerDNN(args.width).to(device=device, dtype=dtype)
    initialize_input_layer(model, original_init=args.original_init)
    checkpoint = args.output_dir / "best_model.pt"
    loss_record = []
    best_loss = float("inf")
    best_epoch = None
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    print(f"Device={device}; parameters={sum(p.numel() for p in model.parameters())}; "
          f"flux=u^{args.flux_power}/{args.flux_power}; domain t in [0,{t_end}]")

    if not args.evaluate_only:
        for epoch in range(args.epochs):
            if epoch and args.lr_decay_every > 0 and epoch % args.lr_decay_every == 0:
                if checkpoint.exists():
                    model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
                for group in optimizer.param_groups:
                    group["lr"] *= 0.5
            optimizer.zero_grad(set_to_none=True)
            loss = (discrete_divergence(model, data, nx=args.nx, hx=hx, ht=ht,
                                        steps=args.integration_steps, flux_power=args.flux_power).square().sum()
                    * hx * ht)
            value = float(loss.detach())
            loss_record.append(value)  # Store scalars, not graphs (the notebook retained graphs).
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
    training_error = relative_l2(model, data, args.flux_power)
    eval_nx = 400 if not args.smoke_test else 32
    eval_nt = 40 if not args.smoke_test else 16
    fine_points = evaluation_grid(eval_nx, eval_nt, t_end, device=device, dtype=dtype)
    evaluation_error = relative_l2(model, fine_points, args.flux_power)
    summary = {"device": str(device), "flux_power": args.flux_power, "epochs": args.epochs,
               "nx": args.nx, "nt": args.nt, "width": args.width, "time_interval": [0, t_end],
               "best_training_loss": best_loss if best_epoch is not None else None,
               "best_epoch": best_epoch,
               "relative_l2_error": training_error,
               "evaluation_grid": {"nx": eval_nx, "nt": eval_nt},
               "evaluation_grid_relative_l2_error": evaluation_error}
    (args.output_dir / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    if loss_record:
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.semilogy(np.arange(len(loss_record)) + 1, np.maximum(loss_record, 1e-30))
        ax.set(xlabel="Epoch", ylabel="Least-squares loss", title="Training history")
        fig.savefig(args.output_dir / "burgers_loss.png", dpi=160, bbox_inches="tight")
        plt.close(fig)
    save_plots(model, args.output_dir, flux_power=args.flux_power, nx=eval_nx,
               nt=eval_nt, t_end=t_end, device=device, dtype=dtype)
    print(f"Relative L2 error on training quadrature grid: {training_error:.6e}")
    print(f"Relative L2 error on evaluation grid:        {evaluation_error:.6e}")
    print(f"Saved checkpoint, metrics, and figures in {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
