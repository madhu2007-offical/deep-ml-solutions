import numpy as np

def chances(scores, temperature):
    # scores: one number per word, higher = more likely
    # temperature: how bold to be (1 = the model as it is)
    # return one chance per word
    scaled = np.asarray(scores, dtype=float) / temperature
    shifted = scaled - np.max(scaled)
    exp_scores = np.exp(shifted)
    return exp_scores / np.sum(exp_scores)