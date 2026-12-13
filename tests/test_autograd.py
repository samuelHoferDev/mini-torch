import numpy as np
import pytest
from minitorch.tensor import Tensor

def numerical_grad(f, x, eps=1e-6):
    """Derives f at positon x numerical"""
    return (f(x + eps) - f(x - eps)) / (2 * eps)


def test_add():
    a = Tensor(2.0, requires_grad=True)
    b = Tensor(3.0, requires_grad=True)
    (a + b).backward()

    np.testing.assert_allclose(a.grad, numerical_grad(lambda x: x + 3.0, 2.0), rtol=1e-5)
    np.testing.assert_allclose(b.grad, numerical_grad(lambda x: 2.0 + x, 3.0), rtol=1e-5)



def test_mul():
    a = Tensor(2.0, requires_grad=True)
    b = Tensor(3.0, requires_grad=True)
    (a * b).backward()

    np.testing.assert_allclose(a.grad, numerical_grad(lambda x: x * 3.0, 2.0), rtol=1e-5)
    np.testing.assert_allclose(b.grad, numerical_grad(lambda x: 2.0 * x, 3.0), rtol=1e-5)



def test_x_cubed():
    x = Tensor(3.0, requires_grad=True)
    (x * x * x).backward()

    np.testing.assert_allclose(x.grad, numerical_grad(lambda v: v * v * v, 3.0), rtol=1e-5)

def numerical_grad_array(f, x, eps=1e-6):
    """Numerical gradient for arrays: nudge every element separately."""
    grad = np.zeros_like(x)
    for i in np.ndindex(x.shape):          # every position, e.g. (0,0), (0,1), ...
        old = x[i]
        x[i] = old + eps
        plus = f(x)
        x[i] = old - eps
        minus = f(x)
        x[i] = old                         # restore the original value
        grad[i] = (plus - minus) / (2 * eps)
    return grad


@pytest.mark.parametrize("name, op", [
    ("sum",        lambda t: t.sum()),
    ("sum_axis0",  lambda t: (t.sum(axis=0) * Tensor([1.0, 2.0, 3.0])).sum()),
    ("sum_axis1",  lambda t: (t.sum(axis=1) * Tensor([10.0, 100.0])).sum()),
    ("mean",       lambda t: t.mean()),
    ("broadcast",  lambda t: (t + Tensor([1.0, 2.0, 3.0])).tanh().sum()),
    ("matmul",     lambda t: (t @ Tensor(np.arange(6.0).reshape(3, 2))).sum()),
    ("reshape",    lambda t: (t.reshape(3, 2) * Tensor(np.arange(6.0).reshape(3, 2))).sum()),
    ("transpose",  lambda t: (t.T * Tensor(np.arange(6.0).reshape(3, 2))).sum()),
    ("relu_mat",   lambda t: (t.relu() * 3).sum()),
])
def test_matrix_ops(name, op):
    x0 = np.array([[0.5, -1.2, 2.0],
                   [1.5,  0.3, -0.7]])
    x = Tensor(x0.copy(), requires_grad=True)
    op(x).backward()

    expected = numerical_grad_array(lambda v: op(Tensor(v)).data.item(), x0.copy())
    np.testing.assert_allclose(x.grad, expected, rtol=1e-5, atol=1e-8)


def test_bias_gradient_is_summed_over_batch():
    """The most important broadcasting case in every neural net: y = x @ W + b"""
    x = Tensor(np.ones((4, 3)))                     # batch of 4
    W = Tensor(np.ones((3, 2)), requires_grad=True)
    b = Tensor(np.zeros(2), requires_grad=True)
    (x @ W + b).sum().backward()

    np.testing.assert_allclose(b.grad, [4.0, 4.0])  # one contribution per sample
    assert b.grad.shape == b.data.shape