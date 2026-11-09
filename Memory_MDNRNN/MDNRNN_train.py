import torch 
import torch.nn.functional as F
from memory_MDNRNN import Memory_MDNRNN
import torch.distributions as dist



def mdn_loss_function(pi,mu,sigma,target, eps=1e-8):
    """
    pi : (batch_size, seq_len, nb_mixtures)
    mu : (batch_size, seq_len, nb_mixtures, latent_dim)
    sigma : (batch_size, seq_len, nb_mixtures, latent_dim)
    target : (batch_size, seq_len, latent_dim)
    """

    normal_dist = dist.Normal(mu, sigma)

    log_probs = normal_dist.log_prob(target).sum(dim=-1)
    log_pi = torch.log(pi+eps)
    log_mix_probs = torch.logsumexp(log_pi + log_probs, dim=-1)

    loss = -torch.mean(log_mix_probs)

    return loss 