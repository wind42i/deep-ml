import math
def softmax(scores: list[float]) -> list[float]:
    max_score = max(scores)
    exp_scores = []
    for x in scores:
        exp_scores.append(math.exp(x - max_score))
    total = sum(exp_scores)
    probabilities = []
    for e in exp_scores:
       probabilities.append(e / total)
    return probabilities
