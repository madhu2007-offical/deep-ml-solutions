import math


def pass_at_k(tries, correct, k):
    # If there are fewer wrong answers than k, we are guaranteed to pick at least one right answer
    if tries - correct < k:
        return 1.0
    
    # Probability that all k picked answers are wrong: comb(wrong, k) / comb(tries, k)
    return 1.0 - math.comb(tries - correct, k) / math.comb(tries, k)