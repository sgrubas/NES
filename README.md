# Neural Eikonal Solver
[![tests](https://github.com/sgrubas/NES/actions/workflows/tests.yml/badge.svg)](https://github.com/sgrubas/NES/actions/workflows/tests.yml)

[**Neural Eikonal Solver (NES)**](https://github.com/sgrubas/NES) is framework for solving factored eikonal equation using physics-informed neural network, for details see our paper: [early arXiv version](https://arxiv.org/abs/2205.07989) and [published final version](https://doi.org/10.1016/j.jcp.2022.111789). **NES** can simulate traveltimes of seismic waves in complex inhomogeneous velocity models.

## Description
See quick introduction on [Google Colab](https://colab.research.google.com/github/sgrubas/NES/blob/main/notebooks/NES_Introduction.ipynb)

NES has two solvers:
1.   **One-Point NES (NES-OP)** is to solve conventional one-point eikonal ([NES-OP tutorial](https://github.com/sgrubas/NES/blob/main/notebooks/NES-OP_Tutorial.ipynb))

$$\Vert \nabla \tau(\textbf{x}) \Vert = \frac{1}{v(\textbf{x})}$$

3.   **Two-Point NES (NES-TP)** is to solve generalized two-point eikonal ([NES-TP tutorial](https://github.com/sgrubas/NES/blob/main/notebooks/NES-TP_Tutorial.ipynb))

$$\Vert \nabla_r T(\textbf{x}_s, \textbf{x}_r) \Vert = \frac{1}{v(\textbf{x}_r)}$$

$$\Vert \nabla_s T(\textbf{x}_s, \textbf{x}_r) \Vert = \frac{1}{v(\textbf{x}_s)}$$

So far, NES outperforms all existing neural-network based solutions. Table shows average performance results on a smoothed part of Marmousi model (NES-OP vs. PINNeik and NES-TP vs. EikoNet). RMAE is relative mean-absolute error with respect to the reference solution (second-order factored Fast Marching Method). The tests were performed on GPU Tesla P100-PCIE with NES 0.2 (TensorFlow 2), as reported in the paper; they have not been re-measured for 0.3.

|Solver   	|RMAE, %   	|Training time, sec   	|Network size   	|
|---	|---	|---	|---	|
|**NES-OP** (ours)   	|**0.2**  	|**240**   	|**7856**   	|
|[PINNeik](https://doi.org/10.1016/j.cageo.2021.104833)   	|12.4   	|330   	|4061   	|
|**NES-TP** (ours)  	|**0.4**   	|**300**   	|**51308**   	|
|[EikoNet](https://doi.org/10.1109/TGRS.2020.3039165)   	|5.4   	|9600  	|7913249   	|

For detailed comparisons see our colab notebooks [EikoNet](https://github.com/sgrubas/NES/blob/main/notebooks/EikoNet_NES-TP_Marmousi.ipynb) and [PINNeik](https://github.com/sgrubas/NES/blob/main/notebooks/PINNeik_NES-OP_Marmousi.ipynb).

## Installation
```bash
pip install "NES[jax] @ git+https://github.com/sgrubas/NES.git"   # or NES[tensorflow], NES[torch]
```
NES is built on [Keras 3](https://keras.io/keras_3/) and runs on the **JAX**, **TensorFlow** or **PyTorch** backend (install at least one; Google Colab has all three). The extras `hpo` (Optuna) and `test` (pytest) are optional.
Select the backend before importing NES, e.g. `os.environ["KERAS_BACKEND"] = "jax"` (default is `"tensorflow"`).

### Double precision
NES computes in float32 by default. For float64, set it before building any model:
```python
import os
os.environ["KERAS_BACKEND"] = "jax"
import keras
keras.config.set_x64_mode("explicit_x64")   # Keras >= 3.16, see below for older versions
keras.config.set_floatx("float64")
keras.config.set_dtype_policy("float64")    # Keras fixes the layer dtype policy when the first layer is built
import NES
```
Without the x64 mode, Keras >= 3.16 computes in float32 on JAX and PyTorch, whatever `floatx` is. Older versions of Keras do not have it: leave the line out and, on JAX, enable 64-bit arrays with `jax.config.update("jax_enable_x64", True)` instead.

# Quick example
```python
import os
os.environ["KERAS_BACKEND"] = "jax"  # or "tensorflow", "torch"
import NES

Vel = NES.velocity.MarmousiSmoothedPart()
Eik = NES.NES_TP(velocity=Vel)
Eik.build_model()
h = Eik.train(x_train=100000, epochs=1000, batch_size=25000)

grid = NES.utils.RegularGrid(Vel)
Xs = grid((5, 5)); Xr = grid((100, 100))
X = grid.sou_rec_pairs(Xs, Xr)
T = Eik.Traveltime(X)
```

## Version 0.3 (Keras 3)
Highlights below; all changes are in [CHANGELOG.md](CHANGELOG.md).
* Same API as 0.2 (`NES_OP`, `NES_TP`, `build_model`, `train`, `Traveltime`, `GradientR`, ...). Models saved by 0.2 (TensorFlow/Keras 2) load with `NES_TP.load` / `NES_OP.load`.
* `reciprocity` of `NES_TP.build_model` can be `'output'` (default, as in the paper: network outputs averaged over the source-receiver swap), `'first_layer'` (first hidden layer averaged over the swap, the rest evaluated once) or `'invariant'` (single pass on swap-invariant features). The last two train 1.7-2.4x faster per epoch; for the same number of epochs `'output'` was the most accurate on the Luneburg lens. Compare them on your model with `benchmarks/reciprocity.py` or let `NES.hpo` choose.
* `NES_TP.predict(x, ('T', 'Gs'))` returns several outputs from one pass.
* Custom eikonal layers receive the gradient as one tensor `(N, dim)` instead of a list of `(N, 1)` tensors.
* Analytic test models with closed-form two-point traveltimes: `NES.velocity.LuneburgLens` (local lens, low or high velocity) and `NES.velocity.MaxwellFishEye` (low-velocity fish-eye with a focal point, or its high-velocity hyperbolic twin). See the [gallery](#2d-examples-on-analytic-models) below.
* Hyperparameter search for any velocity model: `NES.hpo` (Optuna >= 5, two objectives: loss and FLOPs, median stopping rule, PED-ANOVA importance). Tutorial: `notebooks/NES_HPO_Optuna.ipynb`, with the wavefronts of the tuned solvers on the Luneburg lens and two Gaussian anomalies.
* float64 mode keeps full precision on all backends (see [Double precision](#double-precision)).
* Tests: `KERAS_BACKEND=jax pytest tests`.

# 2D examples of NES-OP
Isochrones of solutions. RMAE is shown above each figure. The NES solutions are *white dashed isochrones*, the reference solutions are *black isochrones*. 

<img src="https://github.com/sgrubas/NES/blob/main/NES/data/NES_OP_Sinus_0.06.png" alt="0.06%" width="400"/> <img src="https://github.com/sgrubas/NES/blob/main/NES/data/NES_OP_GaussianPlus_0.12.png" alt="0.12%" width="400"/>

<img src="https://github.com/sgrubas/NES/blob/main/NES/data/NES_OP_Flower_0.42.png" alt="0.42%" width="400"/> <img src="https://github.com/sgrubas/NES/blob/main/NES/data/NES_OP_Boxes_0.28.png" alt="0.28%" width="400"/>

<img src="https://github.com/sgrubas/NES/blob/main/NES/data/NES_OP_Layered_0.33.png" alt="0.33%" width="400"/> <img src="https://github.com/sgrubas/NES/blob/main/NES/data/NES_OP_LayeredBoxGauss_0.34.png" alt="0.34%" width="400"/>

# 2D examples on analytic models
NES-OP on the analytic velocity models of `NES.velocity`, all with the same network and training (3000 epochs, about a minute each on a laptop CPU). RMAE is shown above each figure. The NES solutions are *white dashed isochrones*. The *black isochrones* are the exact traveltimes wherever a closed form exists: in the whole domain for the vertical gradient, Maxwell's fish-eye and the hyperbolic lens, and inside the lens for the Luneburg lenses. Elsewhere (Gaussian anomalies, outside the Luneburg lenses) they are the 2nd-order factored FMM. Reproduce with `KERAS_BACKEND=jax python benchmarks/analytic_models.py`.

<img src="NES/data/NES_OP_GaussLow.png" alt="Gaussian low-velocity anomaly, 0.01%" width="400"/> <img src="NES/data/NES_OP_GaussHigh.png" alt="Gaussian high-velocity anomaly, 0.003%" width="400"/>

<img src="NES/data/NES_OP_LuneburgLow.png" alt="Luneburg lens, low velocity, 0.008%" width="400"/> <img src="NES/data/NES_OP_LuneburgHigh.png" alt="Luneburg lens, high velocity, 0.007%" width="400"/>

<img src="NES/data/NES_OP_FishEye.png" alt="Maxwell's fish-eye, 0.01%" width="400"/> <img src="NES/data/NES_OP_HyperbolicLens.png" alt="Hyperbolic lens, 0.01%" width="400"/>

<img src="NES/data/NES_OP_VerticalGradient.png" alt="Vertical gradient, 0.02%" width="400"/> <img src="NES/data/NES_OP_LuneburgRim.png" alt="Luneburg lens, source on the rim, 0.03%" width="400"/>

The low-velocity Gaussian anomaly focuses the rays, so the wavefront behind it has a kink (caustic). A Luneburg lens turns a point source on its rim into a plane wave.

# Citation
If you find NES useful for your research, please cite our paper and this repo:
```
@article{grubas2023NES,
title = {Neural Eikonal solver: Improving accuracy of physics-informed neural networks for solving eikonal equation in case of caustics},
journal = {Journal of Computational Physics},
volume = {474},
pages = {111789},
year = {2023},
issn = {0021-9991},
doi = {https://doi.org/10.1016/j.jcp.2022.111789},
url = {https://www.sciencedirect.com/science/article/pii/S002199912200852X},
author = {Serafim Grubas and Anton Duchkov and Georgy Loginov},
keywords = {Physics-informed neural network, Eikonal equation, Seismic, Traveltimes, Caustics}
}

@article{grubas2023NESpython,
title = {Neural Eikonal Solver},
journal = {GitHub},
url = {https://github.com/sgrubas/NES},
doi = {10.5281/zenodo.12588345},
year = {2023},
author = {Serafim Grubas and Anton Duchkov and Georgy Loginov}
}
```

# Future plans
*  Anisotropic eikonal
*  Ray tracing
*  Wave amplitudes
*  Earthquake localization
*  Traveltime tomography

# Developers
Serafim Grubas <br>
Nikolay Shilov <br>
Anton Duchkov <br>
Georgy Loginov
