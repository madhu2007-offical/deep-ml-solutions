# --- cell 1 ---
import numpy as np
from tinygrad import Tensor
from tinygrad.nn.optim import Adam
from tinygrad.nn.state import get_parameters


def train_model(
    model, X_train, y_train, X_val, y_val, epochs, batch_size, lr
):
  """
    Train a tinygrad model and return per-epoch metrics.
    """
  opt = Adam(get_parameters(model), lr=lr)
  history = []

  # Keep NumPy copies for fast, zero-overhead shuffling and slicing
  X_train_np = X_train.numpy() if isinstance(X_train, Tensor) else np.asarray(X_train)
  y_train_np = y_train.numpy() if isinstance(y_train, Tensor) else np.asarray(y_train)
  X_val_np = X_val.numpy() if isinstance(X_val, Tensor) else np.asarray(X_val)
  y_val_np = y_val.numpy() if isinstance(y_val, Tensor) else np.asarray(y_val)

  n_samples = X_train_np.shape[0]
  n_val = X_val_np.shape[0]

  for epoch in range(1, epochs + 1):
    # a. Shuffle in NumPy (avoids huge tinygrad gather graphs on 60k MNIST rows)
    perm = np.random.permutation(n_samples)
    X_shuffled = X_train_np[perm]
    y_shuffled = y_train_np[perm]

    # b. Iterate mini-batches
    Tensor.training = True
    Tensor.no_grad = False
    total_loss = 0.0

    for i in range(0, n_samples, batch_size):
      xb = Tensor(X_shuffled[i : i + batch_size])
      yb = Tensor(y_shuffled[i : i + batch_size])
      curr_batch_size = xb.shape[0]

      opt.zero_grad()
      logits = model(xb)
      loss = logits.sparse_categorical_crossentropy(yb)
      loss.backward()
      opt.step()

      total_loss += loss.item() * curr_batch_size

    train_loss = total_loss / n_samples

    # c. Evaluate on validation set
    Tensor.training = False
    Tensor.no_grad = True
    val_loss_total = 0.0
    val_correct = 0

    for i in range(0, n_val, batch_size):
      xv = Tensor(X_val_np[i : i + batch_size])
      yv = Tensor(y_val_np[i : i + batch_size])
      curr_val_size = xv.shape[0]

      val_logits = model(xv)
      batch_val_loss = val_logits.sparse_categorical_crossentropy(yv).item()
      batch_correct = (val_logits.argmax(axis=-1) == yv).sum().item()

      val_loss_total += batch_val_loss * curr_val_size
      val_correct += batch_correct

    Tensor.no_grad = False

    val_loss = val_loss_total / n_val
    val_accuracy = val_correct / n_val

    # d. Append epoch metrics
    history.append({
        'epoch': epoch,
        'train_loss': float(train_loss),
        'val_loss': float(val_loss),
        'val_accuracy': float(val_accuracy),
    })

  return history