from tinygrad import Tensor
from tinygrad.nn.state import get_parameters


def train_step(model, x_batch, y_batch, lr):
  """
    Perform ONE step of gradient descent training.
    """
  params = get_parameters(model)

  # 1. Enable gradient tracking and zero existing gradients
  for p in params:
    p.requires_grad = True
    p.grad = None

  # 2. Forward pass
  logits = model(x_batch)

  # 3. Compute loss
  loss = logits.sparse_categorical_crossentropy(y_batch)

  # 4. Backward pass
  loss.backward()

  # 5. Update each parameter manually
  for p in params:
    p.assign(p.detach() - lr * p.grad)

  # 6. Materialize the updated parameters and return the scalar loss
  Tensor.realize(*params)
  return loss.item()