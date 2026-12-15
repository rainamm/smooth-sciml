# Companion code: least-squares neural networks for hyperbolic PDEs

This directory contains standalone Python conversions of two Jupyter notebooks for least-squares neural network (LSNN) approximation of hyperbolic equations. The scripts use **PyTorch**, create the numerical quadrature/collocation points themselves, and save numerical diagnostics and figures to disk. **No Jupyter installation, downloaded data, or GPU is required for a smoke test.**

## Files and examples

| File | Problem | Notebook-based full training settings |
| --- | --- | --- |
| `burger_riemann_fourorder.py` | Scalar Riemann problem with **quartic flux** `f(u)=u^4/4`; discrete space–time divergence residual | 2 hidden layers of width 10; 200 spatial × 20 time cells; 50,000 Adam steps; first time block `[0, 0.2]` |
| `vari_velocity_linear.py` | Advection–reaction equation with variable velocity `beta(x,y)=(1,2x)` and discontinuous solution across `y=x²+0.2` | 2 hidden layers of width 60; 100 × 100 midpoint cells; 200,000 Adam steps |
| `requirements.txt` | Pinned Python dependencies used for conversion and smoke testing | Python 3.11 |

The first script implements a discrete-divergence least-squares loss with trapezoidal edge integration. The second script implements a backward directional finite-difference least-squares residual with weighted inflow-boundary terms. Both use the original networks' angularly parameterized first-layer weights, two ReLU hidden layers, and Adam training.

## 1. Python environment and installation

**Tested:** Python **3.11**, `torch==2.10.0+cpu`, `numpy==2.3.5`, and `matplotlib==3.10.8` on CPU. The requirements file specifies the corresponding published PyTorch version without the local `+cpu` suffix.

Open a terminal (Git Bash, PowerShell, or VS Code's terminal) in the directory containing these files, then create a clean environment:

**Windows (PowerShell):**

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

**Windows (Git Bash):**

```bash
py -3.11 -m venv .venv
source .venv/Scripts/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

**macOS/Linux:**

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The `py -3.11` command requires Python 3.11 installed on Windows. If Python 3.11 is your default Python, `python -m venv .venv` is also acceptable. You can verify the installation:

```bash
python -c "import torch, numpy, matplotlib; print(torch.__version__, numpy.__version__, matplotlib.__version__)"
```

**CUDA:** The scripts automatically select a CUDA GPU when a CUDA-enabled PyTorch installation is available; otherwise they use CPU. For an NVIDIA GPU, install a PyTorch build compatible with your CUDA driver using the official instructions at <https://pytorch.org/get-started/locally/>. A fresh `pip install -r requirements.txt` may replace a previously installed GPU build, so install/check your intended GPU PyTorch build **after** installing the remaining requirements if necessary. Force CPU with `--device cpu`, or require an available GPU with `--device cuda`.

## 2. Quick verification (recommended first)

Run each script in a small **2-epoch** CPU configuration to check that installation, training, plotting, and file creation work:

```bash
python burger_riemann_fourorder.py --smoke-test
python vari_velocity_linear.py --smoke-test
```

Each command creates a subfolder under `results/` containing `best_model.pt`, `metrics.json`, and `.png` figures. **Smoke-test errors are not scientific convergence results:** two training epochs are only sufficient to verify execution.

## 3. Run the numerical experiments

### Example A: scalar Riemann problem

To run the **updated notebook's numerical implementation** (`burger_riemann_fourorder(1).ipynb`), including the quartic flux and 50,000 training steps:

```bash
python burger_riemann_fourorder.py --epochs 50000
```

The script now defaults to `--flux-power 4`. The **older** notebook (`burger_riemann_fourorder.ipynb`) used `f(u)=u^3/3` in its numerical code; to reproduce that earlier flux, explicitly run:

```bash
python burger_riemann_fourorder.py --flux-power 3 --epochs 50000
```

To check a shorter run on CPU:

```bash
python burger_riemann_fourorder.py --device cpu --nx 40 --nt 10 --epochs 100
```

The mathematical problem has left and right states `u_L=1`, `u_R=0`, and flux `f(u)=u^p/p`, with exact Rankine–Hugoniot shock speed `1/p`. In the **updated notebook**, both the written PDE and the executed flux integrals use `f(u)=u^4/4`, with shock speed `1/4`. As in the notebook, the script trains **only on the first time block** `[0,0.2]` of the described `[0,0.4]` domain. The second block is not implemented.

The updated notebook evaluates the solution on a **400 × 40** space-time grid (401 × 41 nodes) and uses **400** spatial midpoint samples for the time-`0.2` profile. These settings are reproduced in the script's standard plotting and diagnostics. `metrics.json` provides both the original training-grid error (`relative_l2_error`) and the fine evaluation-grid error (`evaluation_grid_relative_l2_error`); the latter corresponds to the updated notebook's final relative-L2 calculation.

Default output directory: `results/burgers_riemann/`. Outputs include the trained model, `metrics.json`, exact/predicted surfaces, the time-`0.2` profile, and training-loss history.

### Example B: linear advection with variable velocity

The equation is `beta · grad(u) + u = 0` on `(0,1)^2`, with `beta=(1,2x)` and inflow conditions on `x=0` and `y=0`. The exact solution jumps across `y=x²+0.2`.

Full notebook-based grid and training schedule:

```bash
python vari_velocity_linear.py --n 100 --width 60 --epochs 200000
```

Shorter CPU example:

```bash
python vari_velocity_linear.py --device cpu --n 20 --width 20 --epochs 100
```

Default output directory: `results/variable_velocity_linear/`. Outputs include a checkpoint, error metrics, exact/predicted surfaces, a diagonal solution profile, first-/second-layer break lines alongside the interface, and loss history.

### Other useful command-line options

```bash
python burger_riemann_fourorder.py --help
python vari_velocity_linear.py --help
```

Both scripts support `--output-dir PATH`, `--seed INT`, `--dtype float64`, `--device cpu|cuda|auto`, `--lr FLOAT`, and `--evaluate-only`. The `--evaluate-only` option loads an existing `best_model.pt` from the specified output directory; it does not retrain. Results depend on the random seed, device, numerical precision, and optimizer behavior.

## 4. Changes from the uploaded notebooks

The conversion preserves the principal numerical loss formulations and model architectures while making these implementation adjustments:

1. **Noninteractive plots:** Notebook-specific `%matplotlib notebook` and `%matplotlib widget` commands were removed; the scripts use the noninteractive `Agg` backend and save PNG files instead of requiring a Jupyter frontend.
2. **Device selection:** Hard-coded `device='cuda'` was replaced by `--device auto` (GPU if available, CPU otherwise).
3. **Checkpointing and memory use:** Each script saves the best network parameters to its output directory, records scalar losses rather than PyTorch computation graphs, and supports evaluation from an existing checkpoint.
4. **Input neuron initialization:** In both notebooks, input neurons initialized with `theta=0` have the first-layer preactivation `-y-b` (or `-t-b`) with nonpositive bias, which can make these ReLU units inactive throughout the positive-coordinate domain. By default, the scripts initialize these neurons with `theta=pi` to create `+y-b` or `+t-b`. For the **original notebook initialization**, add `--original-init`. This is a behavior change that can affect reported results.
5. **Updated Riemann flux:** The new notebook consistently uses `u^4/4`, including the boundary flux integrals and exact shock speed `1/4`. The script defaults to `--flux-power 4`; `--flux-power 3` remains available to reproduce the *older* notebook's executed flux. The time-slice plotting resolution was increased from 200 to 400 points, and the fine-grid relative-L2 diagnostic was added.
6. **Numerical diagnostics:** Relative `L²` errors are included in the JSON metrics. For the linear advection example, the normalized-directional-derivative graph error follows the notebook's diagnostic away from the discontinuity. Neither script has been verified to reproduce the original long-run figures and reported errors.

For a strict notebook-style execution, use `--original-init` along with the original epoch counts and grid sizes. For the updated Riemann notebook, use the default `--flux-power 4`; use `--flux-power 3` only when deliberately reproducing the earlier notebook version.

## 5. Hardware and expected runtimes

- **CPU:** Both smoke tests run on CPU. Full runs may be computationally expensive, particularly the 200,000-step variable-velocity example.
- **GPU:** An NVIDIA GPU with compatible CUDA-enabled PyTorch is recommended for the full experiments, but not mandatory.
- **Memory:** The original variable-velocity experiment uses 10,000 interior quadrature points and a width-60 network. Memory consumption varies with device and precision; use a smaller `--n` for limited hardware.
- **Runtimes:** The two-epoch smoke tests were executed successfully in a CPU environment. **Full 50,000- and 200,000-step runs were not benchmarked** here, so no reliable full-run timing is given. Runtime depends strongly on the computer and chosen settings.
- **External resources:** No extra software, external datasets, or pre-existing checkpoints are needed for a fresh training run.

## 6. Adding these files to the book's GitHub repository

Copy `burger_riemann_fourorder.py`, `vari_velocity_linear.py`, `README.md`, and `requirements.txt` into your **existing numbered chapter folder** under `chapters/` in your fork of <https://github.com/searhein/smooth-sciml>. Preserve the folder's existing name and `CITATION.cff`. Verify its title and author names. Place the files so the example commands above work when run from that chapter folder.

Avoid committing the generated `results/`, local virtual environments, caches, or model checkpoints. A `.gitignore` is included for this purpose. Follow the editors' pull-request instructions when submitting.

## 7. Licensing and attribution

These scripts were converted from the chapter notebooks provided by the chapter author. The Burgers/Riemann script was subsequently synchronized with the revised `burger_riemann_fourorder(1).ipynb`, with the adjustments described above. They use PyTorch, NumPy, and Matplotlib; no external datasets are bundled. The hosting book repository uses **GNU GPL v3.0**; confirm that the source notebooks and any reused code are compatible with that license before committing. The book repository's license and your chapter's `CITATION.cff` should control final attribution and licensing.
