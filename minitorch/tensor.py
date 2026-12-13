import numpy as np

def _unbroadcast(grad, shape):
    """Sum grad back down to `shape`, undoing NumPy broadcasting"""

    while grad.ndim > len(shape):
        grad = grad.sum(axis=0)

    for axis, size in enumerate(shape):
        if size == 1 and grad.shape[axis] != 0:
            grad = grad.sum(axis=axis, keepdims=True)

    return grad

class Tensor:
    def __init__(self, data, requires_grad=False, _parents=(), _op="", label=""):
        self.data = np.asarray(data, dtype=np.float64)
        self.requires_grad = requires_grad
        self.grad = None
        self._parents = _parents        # tensors this one was created from
        self._backward = lambda: None   # passes the gradient on to the parents
        self._op = _op                  # name of the operation (for visualization)
        self.label = label              # optional name (for visualization)

    def __repr__(self):
        return f"Tensor({self.data}, grad={self.grad})"

    def _accumulate(self, grad):
        """Sum up gradients (a tensor can receive gradients from several paths)."""
        grad = _unbroadcast(grad, self.data.shape)
        if self.grad is None:
            self.grad = np.zeros_like(self.data)
        self.grad += grad

    def __add__(self, other):
        other = other if isinstance(other, Tensor) else Tensor(other)
        out = Tensor(
            self.data + other.data,
            requires_grad=self.requires_grad or other.requires_grad,
            _parents=(self, other),
            _op="+",
        )

        def _backward():
            # d/da (a + b) = 1
            # d/db (a + b) = 1
            self._accumulate(out.grad)
            other._accumulate(out.grad)

        out._backward = _backward
        return out

    def __mul__(self, other):
        other = other if isinstance(other, Tensor) else Tensor(other)
        out = Tensor(
            self.data * other.data,
            requires_grad=self.requires_grad or other.requires_grad,
            _parents=(self, other),
            _op="*",
        )

        def _backward():
            # d/da (a * b) = b
            # d/db (a * b) = a
            self._accumulate(out.grad * other.data)
            other._accumulate(out.grad * self.data)

        out._backward = _backward
        return out

    def __pow__(self, n):
        out = Tensor(
            self.data ** n,
            requires_grad=self.requires_grad,
            _parents=(self,),
            _op=f"**{n}",
        )

        def _backward():
            # d/dx x^n = n * x^(n-1)
            self._accumulate(out.grad * n * self.data ** (n - 1))

        out._backward = _backward
        return out

    def exp(self):
        result = np.exp(self.data)

        out = Tensor(
            result,
            requires_grad=self.requires_grad,
            _parents=(self,),
            _op="exp",
        )

        def _backward():
            # d/dx e^x = e^x
            self._accumulate(out.grad * result)

        out._backward = _backward
        return out

    def log(self):
        out = Tensor(
            np.log(self.data),
            requires_grad=self.requires_grad,
            _parents=(self,),
            _op="log",
        )

        def _backward():
            # d/dx ln(x) = 1/x
            self._accumulate(out.grad * (1 / self.data))

        out._backward = _backward
        return out

    # --- activation functions ---

    def tanh(self):
        t = np.tanh(self.data)

        out = Tensor(
            t,
            requires_grad=self.requires_grad,
            _parents=(self,),
            _op="tanh",
        )

        def _backward():
            # d/dx tanh(x) = 1 - tanh(x)^2
            self._accumulate(out.grad * (1 - t ** 2))

        out._backward = _backward
        return out

    def relu(self):
        mask = self.data > 0

        out = Tensor(
            self.data * mask,
            requires_grad=self.requires_grad,
            _parents=(self,),
            _op="relu",
        )

        def _backward():
            # d/dx relu(x) = 1 if x > 0, else 0
            self._accumulate(out.grad * mask)

        out._backward = _backward
        return out

    def sigmoid(self):
        s = 1 / (1 + np.exp(-self.data))

        out = Tensor(
            s,
            requires_grad=self.requires_grad,
            _parents=(self,),
            _op="sigmoid",
        )

        def _backward():
            # d/dx sigmoid(x) = sigmoid(x) * (1 - sigmoid(x))
            self._accumulate(out.grad * s * (1 - s))

        out._backward = _backward
        return out

    # --- built from +, * and ** (no own _backward needed) ---

    def __neg__(self):
        # -a = a * (-1)          d/da (-a) = -1
        return self * -1

    def __sub__(self, other):
        # a - b = a + (-b)       d/da = 1,  d/db = -1
        return self + (-other)

    def __truediv__(self, other):
        # a / b = a * b^(-1)     d/da = 1/b,  d/db = -a/b^2
        other = other if isinstance(other, Tensor) else Tensor(other)
        return self * other ** -1

    def __radd__(self, other):      # 2 + a
        return self + other

    def __rmul__(self, other):      # 2 * a
        return self * other

    def __rsub__(self, other):      # 2 - a  =  -a + 2
        return -self + other

    def __rtruediv__(self, other):  # 2 / a  =  2 * a^(-1)
        return self ** -1 * other

    # --- reductions ---
    def sum(self, axis=None, keepdims=False):
        out = Tensor(
            self.data.sum(axis=axis, keepdims=keepdims),
            requires_grad=self.requires_grad,
            _parents=(self,),
            _op="sum",
        )

        def _backward():
            # d/dx_i sum(x) = 1  ->  every element receives out.grad
            g = out.grad

            if axis is not None and not keepdims:
                g = np.expand_dims(g, axis)

            self._accumulate(np.broadcast_to(g, self.data.shape))

        out._backward = _backward
        return out

    def mean(self, axis=None, keepdims=False):
        # mean(x) = sum(x) / n      d/dx_i mean(x) = 1/n
        if axis is None:
            n = self.data.size
        else:
            n = self.data.shape[axis]
        return self.sum(axis=axis, keepdims=keepdims) / n

    # --- linear algebra ---
    def __matmul__(self, other):
        other = other if isinstance(other, Tensor) else Tensor(other)
        out = Tensor(  
            self.data @ other.data,
            requires_grad=self.requires_grad or other.requires_grad,
            _parents=(self, other),
            _op="@",
        )   

        def _backward():
            # C = A @ B
            # d/dA  ->  grad_A = grad_C @ B^T
            # d/dB  ->  grad_B = A^T @ grad_C
            self._accumulate(out.grad @ other.data.T)
            other._accumulate(self.data.T @ out.grad)

        out._backward = _backward
        return out        
        
    # --- shape operations (only reorder values, derivative = 1) ---
    def reshape(self, *shape):
        out = Tensor(
            self.data.reshape(shape),
            requires_grad=self.requires_grad,
            _parents=(self,),
            _op="reshape",
        )

        def _backward():
            # reshape only moves values: d/dx = 1
            # -> bring the gradient back into the original shape
            self._accumulate(out.grad.reshape(self.data.shape))
            
        out._backward = _backward
        return out

    def transpose(self):
        out = Tensor(
            self.data.T,
            requires_grad=self.requires_grad,
            _parents=(self,),
            _op="transpose",
        )

        def _backward():
            # transpose only moves values: d/dx = 1
            # -> transpose the gradient back
            self._accumulate(out.grad.T)

        out._backward = _backward
        return out

    @property
    def T(self):
        return self.transpose()


    def backward(self):
        order = []
        visited = set()

        def build(node):
            if node not in visited:
                visited.add(node)
                for parent in node._parents:
                    build(parent)
                order.append(node)

        build(self)

        # d/dx x = 1  (the gradient of the output with respect to itself)
        self.grad = np.ones_like(self.data)

        for node in reversed(order):
            node._backward()