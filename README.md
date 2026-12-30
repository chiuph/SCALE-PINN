# Scale-PINN

[![Python 3.12.6](https://img.shields.io/badge/python-3.12.6-brightgreen)](https://www.python.org/)

## **Learning Efficient Physics-Informed Neural Networks Through Sequential Correction**

__Pao-Hsiung Chiu, Jian Cheng Wong, Chin Chun Ooi, Chang Wei, Yuchen Fan, Yew-Soon Ong__

# Install
[![jax-0.4.33](https://img.shields.io/badge/jax-0.4.33-yellowgreen)](https://github.com/google/jax) [![evojax-0.2.17](https://img.shields.io/badge/evojax-0.2.17-orange)](https://github.com/google/evojax) [![evosax-0.1.6](https://img.shields.io/badge/evosax-0.1.6-red)](https://github.com/RobertTLange/evosax) [![flax-0.9.0](https://img.shields.io/badge/flax-0.9.0-lightgrey)](https://github.com/google/flax) [![optax-0.2.3](https://img.shields.io/badge/optax-0.2.3-blue)](https://github.com/google-deepmind/optax) [![numpy-2.1.1](https://img.shields.io/badge/numpy-2.1.1-green)](https://github.com/numpy/numpy) [![pandas-2.2.3](https://img.shields.io/badge/pandas-2.2.3-yellow)](https://github.com/pandas-dev/pandas) [![matplotlib-3.9.2](https://img.shields.io/badge/matplotlib-3.9.2-purple)](https://github.com/matplotlib/matplotlib) [![scipy-1.14.1](https://img.shields.io/badge/scipy-1.14.1-blueviolet)](https://github.com/scipy/scipy)

The GPU development environment used `jaxlib` 0.4.33 with CUDA 12 (`jax-cuda12-plugin` and `jax-cuda12-pjrt`, both 0.4.33).

# Usage
You can download this repo and run the demo tasks on your computing machine.

# Data
All data in this repository were generated with in-house solvers, except the reference data used for comparison, which are taken from the literature cited in the paper.

# Time cost
Typical install time should be under 30 minutes for all the above packages.

Expected time required for training in the provided scripts should be under 10 minutes on a workstation with Intel Xeon W-2275 CPU and Nvidia Gefore RTX 3090 GPU.

# License

This project is released under the [MIT License](LICENSE).

Copyright (c) 2026 Sustainability Directorate, Institute of Advanced Intelligence and Computing (IAIC), Agency for Science, Technology and Research (A*STAR).

# Archived version

The version used in the paper (v1.0.0) is archived at Zenodo: https://doi.org/10.5281/zenodo.25780092

# Citation

Pao-Hsiung Chiu, Jian Cheng Wong, Chin Chun Ooi, Chang Wei, Yuchen Fan, Yew-Soon Ong, _"Scale-PINN: Learning Efficient Physics-Informed Neural Networks Through Sequential Correction"_. https://arxiv.org/abs/2602.19475
