import torch
import torch.nn as nn
import torch.nn.functional as F


def KL(alpha, c):
    """KL divergence from a Dirichlet distribution to the uniform prior."""
    beta = alpha.new_ones((1, c))
    s_alpha = alpha.sum(dim=1, keepdim=True)
    s_beta = beta.sum(dim=1, keepdim=True)
    ln_b = torch.lgamma(s_alpha) - torch.lgamma(alpha).sum(dim=1, keepdim=True)
    ln_b_uniform = torch.lgamma(beta).sum(dim=1, keepdim=True) - torch.lgamma(s_beta)
    digamma_diff = torch.digamma(alpha) - torch.digamma(s_alpha)
    return ((alpha - beta) * digamma_diff).sum(dim=1, keepdim=True) + ln_b + ln_b_uniform


def ce_loss(p, alpha, c, global_step, annealing_step):
    """Evidential cross-entropy with an annealed KL regularizer."""
    label = F.one_hot(p, num_classes=c)
    strength = alpha.sum(dim=1, keepdim=True)
    classification = (label * (torch.digamma(strength) - torch.digamma(alpha))).sum(dim=1, keepdim=True)
    annealing = min(1, global_step / annealing_step)
    adjusted_alpha = (alpha - 1) * (1 - label) + 1
    return classification + annealing * KL(adjusted_alpha, c)


class Client(nn.Module):
    def __init__(self, classes, classifier_dims, lambda_epochs):
        super().__init__()
        self.classes = classes
        self.lambda_epochs = lambda_epochs
        self.Classifiers = Classifier(classifier_dims, classes)

    def infer(self, inputs):
        return self.Classifiers(inputs)

    def forward(self, inputs, targets, global_step):
        evidence = self.infer(inputs)
        alpha = evidence + 1
        loss = ce_loss(targets, alpha, self.classes, global_step, self.lambda_epochs)
        return alpha, evidence, loss


class Classifier(nn.Module):
    def __init__(self, classifier_dims, classes):
        super().__init__()
        self.fc1 = nn.Linear(classifier_dims, 64)  # Hidden layer width.
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(64, classes)
        self.softplus = nn.Softplus()

    def forward(self, x):
        return self.softplus(self.fc2(self.relu(self.fc1(x))))
