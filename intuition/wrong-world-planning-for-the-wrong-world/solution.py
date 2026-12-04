import math


def wasted(true_chances, planned_chances):
    # true_chances: how often each outcome really happens
    # planned_chances: the chances you set your questions up for
    # return the extra yes/no questions per outcome, on average
    total = 0.0
    for p, q in zip(true_chances, planned_chances):
        if p == 0:
            continue
        if q == 0:
            return float("inf")
        total += p * math.log2(p / q)
    return total