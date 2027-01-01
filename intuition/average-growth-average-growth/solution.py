import math


def average_growth(factors):
  if not factors:
    return 1.0
  product = math.prod(factors)
  return product ** (1 / len(factors))