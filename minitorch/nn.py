import numpy as np

from .tensor import Tensor


class Parameter(Tensor):
    """A tensor that should be trained (weight or bias)."""

    def __init__(self, data):
        super().__init__(data, requires_grad=True)


class Module:
    """Base class for all layers and models."""

    def forward(self, *args):
        raise NotImplementedError

    def __call__(self, *args):
        return self.forward(*args)

    def parameters(self):
        params = []
        for value in vars(self).values():   # all attributes, e.g. self.weight, self.bias
            if isinstance(value, Parameter):
                params.append(value)
            elif isinstance(value, Module):
                params.extend(value.parameters())
            elif isinstance(value, list):
                for item in value:
                    if isinstance(item, Parameter):
                        params.append(item)
                    elif isinstance(item, Module):
                        params.extend(item.parameters())
        
        return params

    def zero_grad(self):
        for param in self.parameters():
            param.grad = None


class Linear(Module):
    """y = x @ W + b"""

    def __init__(self, in_features, out_features):
        bound = 1 / np.sqrt(in_features)

        self.weight = Parameter(np.random.uniform(-bound, bound, size=(in_features, out_features)))
        self.bias = Parameter(np.zeros(out_features))

    def forward(self, x):
        return x @ self.weight + self.bias


class ReLU(Module):
    def forward(self, x):
        return x.relu()


class Tanh(Module):
    def forward(self, x):
        return x.tanh()


class Sigmoid(Module):
    def forward(self, x):
        return x.sigmoid()


# --- containers ---

class Sequential(Module):
    """Runs the input through a list of layers, one after another."""

    def __init__(self, *layers):
        self.layers = list(layers)
        
    def forward(self, x):
        for layer in self.layers:
            x = layer(x)

        return x