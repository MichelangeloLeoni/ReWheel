# ReWheel

A lightweight feedforward neural network simulator and toolkit.

**Because reinventing the wheel is fun!**

---

ReWheel is a lightweight feedforward neural network simulator implemented from scratch in Python using NumPy.

## Features

- Fully connected feedforward neural networks
- Configurable network architectures and activation functions
- Forward and backward propagation
- Multiple loss functions: HMSE, Binary Cross-Entropy and Categorical Cross-Entropy
- Batch and mini-batch gradient descent
- Momentum and L2 regularization
- Configurable training, weight-update and stopping parameters
- Multiple stopping criteria, including validation-based early stopping
- Training logs and model persistence
- Retraining of previously trained models
- Autoencoder support with encoder-decoder splitting
- Model evaluation with classification metrics
- Visualization tools for training loss, validation loss and confusion matrices

## Installation

### Install from PyPI

```bash
pip install ReWheel
```

### Install from source

Clone the repository:

```bash
git clone <repository-url>
cd ReWheel
```

Install the package and its dependencies:

```bash
pip install .
```

## Documentation

For a complete description of the available classes, methods, parameters and functions, refer to the source code docstrings.