# mini-torch

A tiny deep learning library with reverse-mode automatic differentiation, built from scratch in NumPy. It has a PyTorch-style API and trains a neural network on MNIST to 97% test accuracy in about 10 seconds on a laptop CPU.

I built this to understand what really happens inside loss.backward() and optimizer.step().

```python
from minitorch import functional as F
from minitorch import nn, optim
from minitorch.data import DataLoader, load_mnist
from minitorch.tensor import Tensor
 
x_train, y_train, x_test, y_test = load_mnist()
loader = DataLoader(x_train, y_train, batch_size=128)
 
model = nn.Sequential(nn.Linear(784, 128), nn.ReLU(), nn.Linear(128, 10))
optimizer = optim.Adam(model.parameters(), lr=1e-3)
 
for xb, yb in loader:
    loss = F.cross_entropy(model(Tensor(xb)), yb)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
```

## Results 

**MNIST** (MLP 784-128-10, Adam, batch size 128, CPU):
 
```
$ python -m examples.train
Test accuracy before training: 13.23%
 
epoch 1 | loss 0.4152 | test acc 93.64% | 2.1s
epoch 2 | loss 0.1997 | test acc 95.19% | 2.0s
epoch 3 | loss 0.1471 | test acc 96.25% | 2.0s
epoch 4 | loss 0.1146 | test acc 96.30% | 1.9s
epoch 5 | loss 0.0926 | test acc 97.03% | 1.9s
```

**XOR** — a problem a single neuron cannot solve. A network with one hidden layer of 8 `tanh` neurons learns the decision boundary:

![Decision boundary learned for XOR](docs/images/xor.png)

## How autograd works
 
Every operation creates a new `Tensor` that remembers its inputs (`_parents`) and a small function (`_backward`) that applies the chain rule for that one operation:
 
```python
def _backward():
    # d/da (a * b) = b
    # d/db (a * b) = a
    self._accumulate(out.grad * other.data)
    other._accumulate(out.grad * self.data)
```

`loss.backward()` sorts the graph topologically and calls these functions in reverse order, so every node has received all of its gradient before passing it on.
 
```mermaid
graph LR
    a((a = 2)) --> mul["* <br/> a·b = 6"]
    b((b = 3)) --> mul
    mul --> add["+ <br/> 6 + c = 7"]
    c((c = 1)) --> add
    add --> pow["** 2 <br/> loss = 49"]
 
    pow -. "∂loss/∂add = 2·7 = 14" .-> add
    add -. "14" .-> c
    add -. "14" .-> mul
    mul -. "14 · b = 42" .-> a
    mul -. "14 · a = 28" .-> b
```
 
Solid arrows are the forward pass (values), dashed arrows the backward pass (gradients).
 
A few details that took the most thought:

- **Gradients are summed, not overwritten.** In `x * x * x`, `x` receives gradients along three paths; they must add up to 3x².
- **Broadcasting in reverse.** When a bias of shape `(10,)` is added to a batch of shape `(128, 10)`, its gradient is summed over the batch axis. `_unbroadcast()` handles this once for every operation.
- **Numerical stability.** `log_softmax` subtracts the row maximum before exponentiating (log-sum-exp trick), so logits like 1000 don't overflow to `nan`.
- **Matrix multiplication.** For `C = A @ B`: `dA = dC @ Bᵀ` and `dB = Aᵀ @ dC`. The shapes alone determine the formula.
 
## What's implemented
 
| Component | Contents |
| --- | --- |
| **Autograd** | Dynamic computation graph, topological-sort backprop, gradient accumulation, broadcasting-aware gradients |
| **Tensor ops** | `+ - * / **`, `exp`, `log`, `tanh`, `relu`, `sigmoid`, `sum`, `mean`, `@`, `reshape`, `transpose` |
| **Layers** | `Linear`, `ReLU`, `Tanh`, `Sigmoid`, `Sequential` |
| **Losses** | Cross-entropy (stable log-softmax), MSE |
| **Optimizers** | SGD with momentum, Adam with bias correction |
| **Data** | Shuffling mini-batch `DataLoader`, MNIST loader without extra dependencies |
| **Tools** | Computation-graph visualization as Mermaid diagram |

## Testing
 
Every operation's gradient is checked against a numerical estimate (central finite differences):
 
```
f'(x) ≈ (f(x + ε) − f(x − ε)) / 2ε
```
 
```bash
python -m pytest -v
```
 
## Quick start
 
```bash
git clone https://github.com/samuelHoferDev/mini-torch.git
cd mini-torch
python -m venv .venv
.venv\Scripts\activate          # Windows; on macOS/Linux: source .venv/bin/activate
pip install numpy pytest
 
python -m examples.xor          # learns XOR in a second
python -m examples.train        # MNIST, downloads ~11 MB on first run
```
 
## Project structure
 
```
minitorch/
├── tensor.py       # Tensor + autograd engine
├── nn.py           # Module, Linear, activations, Sequential
├── functional.py   # softmax, cross-entropy, MSE
├── optim.py        # SGD, Adam
├── data.py         # DataLoader, MNIST
└── viz.py          # computation graph as Mermaid diagram
examples/           # XOR and MNIST training scripts
tests/              # gradient checks for every operation
```
 
## Roadmap
 
- [ ] Compare results against PyTorch on identical initial weights
- [ ] `Conv2d` and `MaxPool2d`
- [ ] `Dropout` and `BatchNorm1d`
- [ ] Continuous integration with GitHub Actions
