import numpy as np

def optimizer_step(param, grad, state, lr):
    '''
    Update a parameter using its gradient with Adam.
    
    Args:
        param: numpy array - current parameter values (any shape)
        grad: numpy array - gradient of loss w.r.t. param (same shape)
        state: dict - persists between calls, stores 't', 'm', and 'v'
        lr: float - learning rate
    
    Returns:
        new_param: numpy array - updated parameter (same shape as param)
        state: dict - updated state dictionary
    '''
    # Hyperparameters (standard Adam defaults)
    beta1 = 0.9
    beta2 = 0.999
    eps = 1e-8

    # Initialize state on the first call for this parameter
    if not state:
        state["t"] = 0
        state["m"] = np.zeros_like(param, dtype=np.float64)
        state["v"] = np.zeros_like(param, dtype=np.float64)

    # Increment time step
    state["t"] += 1
    t = state["t"]

    # Update biased first moment estimate (momentum)
    state["m"] = beta1 * state["m"] + (1.0 - beta1) * grad

    # Update biased second raw moment estimate (RMS of gradients)
    state["v"] = beta2 * state["v"] + (1.0 - beta2) * (grad ** 2)

    # Compute bias-corrected moment estimates
    m_hat = state["m"] / (1.0 - beta1 ** t)
    v_hat = state["v"] / (1.0 - beta2 ** t)

    # Compute updated parameter
    new_param = param - lr * m_hat / (np.sqrt(v_hat) + eps)

    return new_param, state