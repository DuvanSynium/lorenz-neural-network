# ============================================================
# Learning the Lorenz System Using a Manual Neural Network
# Synium Dynamics | Computational Science & Engineering
# ============================================================
#
# This script implements and trains a fully connected neural
# network from scratch using NumPy. No TensorFlow or PyTorch.
#
# The objective is to approximate the nonlinear dynamics of
# the Lorenz system from time-series data and reconstruct its
# characteristic butterfly-shaped attractor through numerical
# integration of the learned vector field.
#
# Forward propagation, activation functions, loss computation,
# backpropagation and gradient descent are implemented explicitly
# without dedicated machine learning frameworks.
#
# Educational reference:
# 3Blue1Brown - Neural Networks
# https://youtube.com/playlist?list=PLZHQObOWTQDNU6R1_67000Dx_ZCJB-3pi
#
# Dataset: Lorenz attractor time-series data from Kaggle.
# ============================================================

import numpy as np                    # Numerical and matrix operations
import pandas as pd                   # Dataset loading and handling
import matplotlib.pyplot as plt       # Scientific visualization
from scipy.integrate import solve_ivp # Numerical integration of ODEs
from pathlib import Path              # Platform-independent file paths

# --- 1. Load and prepare dataset ---
# Load Lorenz dataset
path = Path(__file__).resolve().parent / "data" / "X1train.csv"
X = pd.read_csv(path, header=None).to_numpy()

# Time step
dt = 0.05

# Split chronologically
split = int(0.8 * len(X))
X_train, X_test = X[:split], X[split:]

# Estimate derivatives independently
dX_train = np.gradient(X_train, dt, axis=0)
dX_test = np.gradient(X_test, dt, axis=0)

# Normalize X using training statistics
X_mean = X_train.mean(axis=0)
X_std = X_train.std(axis=0)

X_train_norm = (X_train - X_mean) / X_std
X_test_norm = (X_test - X_mean) / X_std

# Optional: Normalize dX as well for stable training gradients
dX_mean = dX_train.mean(axis=0)
dX_std = dX_train.std(axis=0)

dX_train_norm = (dX_train - dX_mean) / dX_std
dX_test_norm = (dX_test - dX_mean) / dX_std

# --- 2. Build and train Neural Network ---

# Activation functions and activation function selection

def Sigmoid(z):
    return 1 / (1 + np.exp(-z))

def Sigmoid_derivative(z):
    return Sigmoid(z) * (1 - Sigmoid(z))

def Tanh(z):
    return np.tanh(z)

def Tanh_derivative(z):
    return 1 - Tanh(z)**2

def Linear(z):
    return z

def Linear_derivative(z):
    return np.ones_like(z)

# Additional activation functions may be implemented and tested.
# Initial experiments with sigmoid activation produced less
# satisfactory results than hyperbolic tangent activation.
# Sigmoid is retained for future experiments.

Activation = Tanh
Activation_derivative = Tanh_derivative

# Network dimensions

Input_Size = 3
Hidden_1 = 64
Hidden_2 = 64
Hidden_3 = 64
Output_Size = 3

np.random.seed(42)

# Input layer and first hidden layer (3 -> 64 neurons)

X = X_train_norm[0]

Weights = np.random.randn(Hidden_1, Input_Size) * np.sqrt(1 / Input_Size)

b_1 = np.zeros(Hidden_1)
z_1 = np.dot(Weights, X) + b_1

Otpt_1 = Activation(z_1)

# Second hidden layer (64 neurons)

Weights_2 = np.random.randn(Hidden_2, Hidden_1) * np.sqrt(1 / Hidden_1)

a_2 = Otpt_1
b_2 = np.zeros(Hidden_2)

z_2 = np.dot(Weights_2, a_2) + b_2
Otpt_2 = Activation(z_2)

# Third hidden layer (64 neurons)

Weights_3 = np.random.randn(Hidden_3, Hidden_2) * np.sqrt(1 / Hidden_2)

a_3 = Otpt_2
b_3 = np.zeros(Hidden_3)

z_3 = np.dot(Weights_3, a_3) + b_3
Otpt_3 = Activation(z_3)

# Output layer (3 neurons)

Weights_4 = np.random.randn(Output_Size, Hidden_3) * np.sqrt(1 / Hidden_3)

a_4 = Otpt_3
b_4 = np.zeros(Output_Size)

z_4 = np.dot(Weights_4, a_4) + b_4
y_pred = Linear(z_4)

# --- 3. Cost function ---

def Cost(y_pred, y_actual):
    return np.mean((y_pred - y_actual)**2)

def Cost_derivative(y_pred, y_actual):
    return (2 / len(y_actual)) * (y_pred - y_actual)

y_actual = dX_train_norm[0]

J = Cost(y_pred, y_actual)

# --- 4. Start training ---

# Gradient descent function

def SGD(parameter, gradient, learning_rate):
    return parameter - learning_rate * gradient

# Training loop

def train_loop(epochs, learning_rate, verbose=True):
    global Weights, Weights_2, Weights_3, Weights_4
    global b_1, b_2, b_3, b_4

    for epoch in range(epochs):

        total_loss = 0.0

        for step, (X, y_actual) in enumerate(
            zip(X_train_norm, dX_train_norm), start=1
        ):

            # Forward propagation

            z_1 = np.dot(Weights, X) + b_1
            Otpt_1 = Activation(z_1)

            z_2 = np.dot(Weights_2, Otpt_1) + b_2
            Otpt_2 = Activation(z_2)

            z_3 = np.dot(Weights_3, Otpt_2) + b_3
            Otpt_3 = Activation(z_3)

            z_4 = np.dot(Weights_4, Otpt_3) + b_4
            y_pred = Linear(z_4)

            # Loss

            J = Cost(y_pred, y_actual)
            total_loss += J

            # Backpropagation

            dJ = Cost_derivative(y_pred, y_actual)

            gradient_W4 = np.outer(dJ, Otpt_3)
            gradient_b4 = dJ

            dJ_3 = np.dot(Weights_4.T, dJ) * Activation_derivative(z_3)

            gradient_W3 = np.outer(dJ_3, Otpt_2)
            gradient_b3 = dJ_3

            dJ_2 = np.dot(Weights_3.T, dJ_3) * Activation_derivative(z_2)

            gradient_W2 = np.outer(dJ_2, Otpt_1)
            gradient_b2 = dJ_2

            dJ_1 = np.dot(Weights_2.T, dJ_2) * Activation_derivative(z_1)

            gradient_W1 = np.outer(dJ_1, X)
            gradient_b1 = dJ_1

            # Update parameters

            Weights_4 = SGD(Weights_4, gradient_W4, learning_rate)
            b_4 = SGD(b_4, gradient_b4, learning_rate)

            Weights_3 = SGD(Weights_3, gradient_W3, learning_rate)
            b_3 = SGD(b_3, gradient_b3, learning_rate)

            Weights_2 = SGD(Weights_2, gradient_W2, learning_rate)
            b_2 = SGD(b_2, gradient_b2, learning_rate)

            Weights = SGD(Weights, gradient_W1, learning_rate)
            b_1 = SGD(b_1, gradient_b1, learning_rate)

            # Verbose output

            if verbose:
                print(
                    f"\rEpoch {epoch + 1}/{epochs} | "
                    f"Step {step}/{len(X_train_norm)} | "
                    f"Loss: {J:.6f} | "
                    f"Average loss: {total_loss / step:.6f}",
                    end="",
                    flush=True
                )

        # Epoch summary

        average_loss = total_loss / len(X_train_norm)

        if verbose:
            print()

        print(f"Epoch {epoch + 1} completed | Loss: {average_loss:.6f}")


def Predict(X):
    z_1 = np.dot(Weights, X) + b_1
    Otpt_1 = Activation(z_1)

    z_2 = np.dot(Weights_2, Otpt_1) + b_2
    Otpt_2 = Activation(z_2)

    z_3 = np.dot(Weights_3, Otpt_2) + b_3
    Otpt_3 = Activation(z_3)

    z_4 = np.dot(Weights_4, Otpt_3) + b_4

    return Linear(z_4)

train_loop(epochs=100, learning_rate=0.01, verbose=True)

# --- 5. Model evaluation ---

y_pred = Predict(X_test_norm[0])
y_actual = dX_test_norm[0]

J = Cost(y_pred, y_actual)
               
print("Neural Network Prediction:", y_pred)
print("Truth From Data:", y_actual)
print("Loss Is:", J)

# Evaluate entire test dataset

predictions = np.array([Predict(x) for x in X_test_norm])

test_loss = Cost(predictions, dX_test_norm)

print("Normalized Test MSE:", test_loss)

# Plot results

predictions = predictions * dX_std + dX_mean

# Learned Lorenz system

def Learned_Lorenz(t, X):
    X_norm = (X - X_mean) / X_std
    dX_pred_norm = Predict(X_norm)
    dX_pred = dX_pred_norm * dX_std + dX_mean

    return dX_pred

# --- 6. Numerical integration ---

T = 50
t_span = (0, T)
t_eval = np.linspace(0, T, 10000)

integration = solve_ivp(
    Learned_Lorenz,
    t_span,
    X_test[0],
    t_eval=t_eval,
    method="RK45",
    rtol=1e-6,
    atol=1e-8
)

print("Integration successful:", integration.success)
print("Solver message:", integration.message)

# --- 7. Plot visualization ---
plt.figure(figsize=(8, 4))
plt.plot(dX_test[:, 0], label="Actual dx/dt", alpha=0.7)
plt.plot(predictions[:, 0], label="Predicted dx/dt", alpha=0.7)
plt.legend()
plt.title("Derivative Comparison (x-axis)")

fig = plt.figure(figsize=(8, 6))
ax = fig.add_subplot(111, projection="3d")

ax.plot(
    integration.y[0],
    integration.y[1],
    integration.y[2],
    color="purple"
)

ax.set_xlabel("x")
ax.set_ylabel("y")
ax.set_zlabel("z")
ax.set_title("Learned Lorenz Attractor (Integrated via NumPy + solve_ivp)")

# Save results

results_dir = Path(__file__).resolve().parent / "results"
results_dir.mkdir(exist_ok=True)

plt.figure(1).savefig(
    results_dir / "derivative_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

fig.savefig(
    results_dir / "lorenz_attractor.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()