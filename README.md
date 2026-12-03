# Learning the Lorenz System Using a Manual Neural Network

**Synium Dynamics | Computational Science & Engineering**

## Overview

This project investigates the application of neural networks to nonlinear dynamical system identification.

A fully connected neural network is implemented from scratch using NumPy and trained on time-series data from the Lorenz system. The objective is to approximate the underlying vector field and reconstruct the characteristic butterfly-shaped attractor through numerical integration.

No dedicated machine learning frameworks such as TensorFlow or PyTorch are used.

## Mathematical objective

Rather than directly predicting future system states, the neural network learns the relationship between the current state and its temporal derivatives.

The learned vector field is subsequently integrated numerically to reconstruct the system dynamics.

## Neural network architecture

| Component | Configuration |
|---|---|
| Input layer | 3 neurons |
| First hidden layer | 64 neurons |
| Second hidden layer | 64 neurons |
| Third hidden layer | 64 neurons |
| Output layer | 3 neurons |
| Hidden activation function | Hyperbolic tangent |
| Output activation function | Linear |
| Trainable parameters | 8,771 |

Forward propagation, activation functions, analytical derivatives, loss computation, backpropagation and gradient descent are implemented explicitly using NumPy.

## Training methodology

- Chronological 80/20 training and testing split.
- Independent numerical differentiation of training and testing data.
- Normalization using training dataset statistics.
- Mean squared error as the optimization objective.
- Sample-wise gradient descent with manually computed gradients.

| Training parameter | Value |
|---|---|
| Epochs | 100 |
| Learning rate | 0.01 |
| Dataset time step | 0.05 |
| Random seed | 42 |

Initial experiments with sigmoid activation produced less satisfactory results than hyperbolic tangent activation. Sigmoid remains available for future experimentation.

## Results

The trained neural network achieved the following results on the held-out test dataset:

| Metric | Result |
|---|---:|
| Normalized test MSE | 0.0010499543 |
| Normalized test RMSE | 0.0324030 |
| Numerical integration | Successful |

### Derivative comparison

Comparison between the numerically estimated and neural network-predicted derivatives along the x-axis.

![Derivative comparison](results/derivative_comparison.png)

### Reconstructed Lorenz attractor

The learned vector field is integrated using the RK45 numerical integration method.

| Integration parameter | Value |
|---|---|
| Integration interval | 0–50 |
| Evaluation points | 10,000 |
| Relative tolerance | 1e-6 |
| Absolute tolerance | 1e-8 |

![Learned Lorenz attractor](results/lorenz_attractor.png)

The evaluation focuses on vector field approximation and attractor reconstruction rather than long-term pointwise trajectory prediction.

## Installation and execution

Install the required Python dependencies:

```bash
pip install -r requirements.txt
```

Download the original dataset and place `X1train.csv` inside the `data` directory.

Dataset download instructions and attribution are provided in [data/README.md](data/README.md).

Execute the script:

```bash
python lorenz_nn.py
```

## Dependencies

- NumPy
- Pandas
- SciPy
- Matplotlib

## References

**Educational reference**

3Blue1Brown — Neural Networks

https://youtube.com/playlist?list=PLZHQObOWTQDNU6R1_67000Dx_ZCJB-3pi

**Dataset**

CTF4Science Lorenz Official DS — dynamics-ai, Kaggle

https://www.kaggle.com/datasets/dynamics-ai/ctf4science-lorenz-official-ds

## Research context

This project explores data-driven dynamical system identification through the explicit mathematical implementation of neural networks, combining numerical mathematics, machine learning and computational science.

---

**Synium Dynamics**

Understanding physical systems has economic value.