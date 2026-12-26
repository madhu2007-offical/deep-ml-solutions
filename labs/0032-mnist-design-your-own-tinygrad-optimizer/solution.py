from tinygrad import Tensor, dtypes
from tinygrad.nn.optim import Optimizer

class MyOptimizer(Optimizer):
    """
    Custom AdamW optimizer in tinygrad with bias correction,
    first/second moment estimates, and decoupled weight decay.
    """
    def __init__(self, params, lr=1e-3, b1=0.9, b2=0.999, eps=1e-8, weight_decay=0.01):
        super().__init__(params, lr)
        self.b1 = b1
        self.b2 = b2
        self.eps = eps
        self.wd = weight_decay
        self.t = Tensor([0], requires_grad=False, device=self.device, dtype=dtypes.float32)

        # Allocate per-parameter first (m) and second (v) moment buffers
        self.m = [
            Tensor.zeros(*p.shape, device=p.device, dtype=dtypes.float32, requires_grad=False)
            for p in self.params
        ]
        self.v = [
            Tensor.zeros(*p.shape, device=p.device, dtype=dtypes.float32, requires_grad=False)
            for p in self.params
        ]

    def schedule_step(self):
        # Increment timestep as a lazy tensor op
        self.t.assign(self.t + 1)
        
        # Bias correction factors
        bc1 = 1.0 - self.b1 ** self.t
        bc2 = 1.0 - self.b2 ** self.t

        for i, p in enumerate(self.params):
            assert p.grad is not None, f"Gradient is None for parameter {i}"
            g = p.grad.cast(dtypes.float32)

            # Update biased first and second raw moment estimates
            self.m[i].assign(self.b1 * self.m[i] + (1.0 - self.b1) * g)
            self.v[i].assign(self.b2 * self.v[i] + (1.0 - self.b2) * (g * g))

            # Compute bias-corrected moments
            m_hat = self.m[i] / bc1
            v_hat = self.v[i] / bc2

            # Decoupled weight decay + adaptive Adam update
            update = m_hat / (v_hat.sqrt() + self.eps)
            p.assign((p.cast(dtypes.float32) - self.lr * (update + self.wd * p.cast(dtypes.float32))).cast(p.dtype))

        return [self.t, *self.params, *self.m, *self.v]