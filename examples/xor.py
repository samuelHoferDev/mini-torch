import numpy as np

from minitorch.tensor import Tensor
from minitorch import nn

from minitorch import optim

np.random.seed(0)

x = Tensor([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
y = Tensor([[0.0], [1.0], [1.0], [0.0]])

model = nn.Sequential(
    nn.Linear(2, 8),
    nn.Tanh(),
    nn.Linear(8, 1),
    nn.Sigmoid(),
)

learning_rate = 1.0

optimizer = optim.SGD(model.parameters(), lr=1.0, momentum=0.9)
#optimizer = optim.Adam(model.parameters(), lr=0.05)

for epoch in range(2000):
    pred = model(x)

    loss = ((pred - y) ** 2).mean()

    optimizer.zero_grad()
    loss.backward()

    optimizer.step()

    if epoch % 200 == 0:
        print(f"epoch: {epoch:4d} | loss: {loss.data:.4f}")

pred = model(x)
print("\nPredictions")
for inp, out in zip(x.data, pred.data):
    print(f" {inp} -> {out[0]:.3f}")

import matplotlib.pyplot as plt

# evaluate the trained network on a 200 x 200 grid of points
xs = np.linspace(-0.5, 1.5, 200)
grid = np.array([[a, b] for b in xs for a in xs])
values = model(Tensor(grid)).data.reshape(200, 200)

plt.imshow(values, extent=(-0.5, 1.5, -0.5, 1.5), origin="lower",
           cmap="RdBu_r", vmin=0, vmax=1)
plt.colorbar(label="network output")
plt.contour(xs, xs, values, levels=[0.5], colors="black", linestyles="dashed")
plt.scatter([0, 1], [0, 1], c="navy", s=120, edgecolors="white", label="XOR = 0")
plt.scatter([0, 1], [1, 0], c="darkred", s=120, edgecolors="white", label="XOR = 1")
plt.legend(loc="upper right")
plt.title("What mini-torch learned for XOR")
plt.savefig("docs/images/xor.png", dpi=150, bbox_inches="tight")
print("Saved docs/images/xor.png")