"""DerSimonian–Laird random effects for independent estimates on one scale."""

import math


def pool(rows):
    if not 2 <= len(rows) <= 1000:
        raise ValueError("Provide 2–1000 independent estimates")
    keys = set()
    effects = []
    variances = []
    for row in rows:
        key = row["study"].strip().casefold()
        if not key or key in keys:
            raise ValueError("Duplicate or missing study")
        keys.add(key)
        effect, se = float(row["effect"]), float(row["se"])
        if not (abs(effect) <= 1e10 and 1e-10 <= se <= 1e10):
            raise ValueError("Check effects and standard errors")
        effects.append(effect)
        variances.append(se * se)
    w = [1 / v for v in variances]

    def mean(weights):
        return math.fsum(x * y for x, y in zip(weights, effects)) / math.fsum(weights)

    fixed = mean(w)
    q = math.fsum(x * (y - fixed) ** 2 for x, y in zip(w, effects))
    df = len(w) - 1
    c = sum(w) - sum(x * x for x in w) / sum(w)
    if c <= 0:
        raise ValueError("Unstable weights")
    tau = max(0, (q - df) / c)
    random = [1 / (v + tau) for v in variances]
    estimate = mean(random)
    margin = 1.959964 / math.sqrt(sum(random))
    return {
        "method": "DerSimonian-Laird, normal CI",
        "inputs": rows,
        "estimate": estimate,
        "ci95": [estimate - margin, estimate + margin],
        "Q": q,
        "tau_squared": tau,
        "I_squared_percent": 100 * max(0, (q - df) / q) if q else 0,
    }
