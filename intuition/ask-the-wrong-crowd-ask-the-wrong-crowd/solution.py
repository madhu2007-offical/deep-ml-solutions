def estimate(ratings, asked_chances, wanted_chances):
  # Compute importance-weighted ratings: r_i * (wanted_i / asked_i)
  weighted_sum = sum(
      r * (w / a) for r, a, w in zip(ratings, asked_chances, wanted_chances)
  )

  # Divide by n (number of answers), NOT sum(weights), to keep it unbiased
  return weighted_sum / len(ratings)