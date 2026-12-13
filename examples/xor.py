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