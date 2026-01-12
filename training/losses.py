import torch


def discriminator_loss(real_scores, fake_scores):
    """
    Wasserstein Discriminator (Critic) Loss.

    LD = E[D(real)] - E[D(fake)]

    Args:
        real_scores (Tensor): Critic scores for real images [B, 1]
        fake_scores (Tensor): Critic scores for fake images [B, 1]

    Returns:
        Tensor: Scalar discriminator loss
    """
    loss = torch.mean(fake_scores) - torch.mean(real_scores)
    return loss


def generator_loss(fake_scores):
    """
    Wasserstein Generator Loss.

    LG = -E[D(fake)]

    Args:
        fake_scores (Tensor): Critic scores for generated images [B, 1]

    Returns:
        Tensor: Scalar generator loss
    """
    loss = -torch.mean(fake_scores)
    return loss
