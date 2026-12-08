import numpy as np

def chance_yes(score):
    # score: one number, positive leans yes, negative leans no
    # return the chance of yes
    return float(1 / (1 + np.exp(-score)))