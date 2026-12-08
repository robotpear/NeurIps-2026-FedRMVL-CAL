def compute_nonconformity_scores(evidence, eta=1.0, conflict_prior=None):
    """Compute the class-wise trust deficit, modulated by a conflict prior."""
    positive = evidence.clamp_min(0.0)
    belief = positive / (positive + 1.0).sum(dim=1, keepdim=True)
    scores = 1.0 - belief
    if conflict_prior is not None:
        scores = scores * (1.0 + eta * conflict_prior.reshape(-1, 1).clamp_min(0.0))
    return scores


def compute_loss_scores_nonconformity(
    evidence,
    true_labels,
    tau=0.1,
    eta=1.0,
    conflict_prior=None,
    quantile_tracker=None,
    update_tracker=True,
):
    """Compute the accuracy-conditioned pinball loss against a streaming quantile."""
    scores = compute_nonconformity_scores(evidence, eta, conflict_prior)
    true_scores = scores.gather(1, true_labels[:, None]).squeeze(1)

    quantile = tau
    if quantile_tracker is not None:
        if update_tracker:
            quantile_tracker.update(true_scores)
        quantile = quantile_tracker.current_value(default=tau)

    # Correct predictions use both pinball terms. Wrong predictions only penalize overconfidence.
    correct = evidence.detach().argmax(dim=1) == true_labels
    residual = true_scores - quantile
    over = residual.clamp_max(0.0) * (tau - 1.0)
    under = residual.clamp_min(0.0) * tau * correct
    return (over + under).mean()
