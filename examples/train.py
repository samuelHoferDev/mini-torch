import time

import numpy as np

from minitorch import functional as F
from minitorch import nn, optim
from minitorch.data import DataLoader, load_mnist
from minitorch.tensor import Tensor

np.random.seed(0)

# --- data ---
x_train, y_train, x_test, y_test = load_mnist()
loader = DataLoader(x_train, y_train, batch_size=128)

# --- model: 784 -> 128 -> 10 ---
model = nn.Sequential(
    nn.Linear(784, 128),
    nn.ReLU(),
    nn.Linear(128, 10)
)
optimizer = optim.Adam(model.parameters(), lr=1e-3)


def evaluate():
    """Accuracy on the test set."""
    # TODO 1: logits = model(...) für alle Testbilder auf einmal
    # TODO 2: predicted = argmax über Achse 1
    # TODO 3: return Anteil der richtigen Vorhersagen
    logits = model(Tensor(x_test))
    predicted = logits.data.argmax(axis=1)
    return (predicted == y_test).mean()

print(f"Test accuracy before training: {evaluate():.2%}\n")   # ~10% (random guessing)

for epoch in range(1, 6):
    start = time.time()
    total_loss = 0.0

    for xb, yb in loader:
        logits = model(Tensor(xb))
        loss = F.cross_entropy(logits, yb)
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.data

    print(
        f"epoch {epoch} | loss {total_loss / len(loader):.4f} | "
        f"test acc {evaluate():.2%} | {time.time() - start:.1f}s"
    )

