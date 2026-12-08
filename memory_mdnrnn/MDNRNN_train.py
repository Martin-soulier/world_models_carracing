import torch 
from memory_MDNRNN import Memory_MDNRNN
import torch.distributions as dist
import sys 
import os
from torch.utils.data import DataLoader
from tqdm import tqdm 

sys.path.append(os.path.abspath(os.path.join('..', 'data')))

from data_preprocessing_MDNRNN import CarRacingDatasetMDNRNN

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def mdn_loss_function(pi,mu,sigma,target, eps=1e-8):
    """
    pi : (batch_size, seq_len, nb_mixtures)
    mu : (batch_size, seq_len, nb_mixtures, latent_dim)
    sigma : (batch_size, seq_len, nb_mixtures, latent_dim)
    target : (batch_size, seq_len, latent_dim)
    """
    target_expanded = target.unsqueeze(2)

    sigma = torch.clamp(sigma, min=1e-4)
    normal_dist = dist.Normal(mu, sigma)

    log_probs = normal_dist.log_prob(target_expanded).sum(dim=-1)
    log_pi = torch.log(pi+eps)
    log_mix_probs = torch.logsumexp(log_pi + log_probs, dim=-1)

    loss = -torch.mean(log_mix_probs)

    return loss 

def train_MDNRNN(model,trainloader,nb_epoch=40, checkpoint_path="MDNRNN_eproch", device="cpu"):

    """Train the MDN-RNN model and save checkpoints after each epoch.

    Args:
        model (nn.Module): MDN-RNN model returning `(pi, mu, sigma, ...)`.
        trainloader (DataLoader): Loader yielding `(batch_x, batch_y)` sequence batches.
        nb_epoch (int, optional): Number of training epochs. Defaults to 40.
        checkpoint_path (str, optional): Base prefix used to build epoch checkpoint filenames. Defaults to `"MDNRNN_eproch"`.
    """


    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=nb_epoch, eta_min=1e-5)

    for epoch in tqdm(range(nb_epoch)):

        model.train()
        train_loss = 0

        for batch_x, batch_y in trainloader:
            
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            optimizer.zero_grad()

            pi,mu,sigma,_ = model(batch_x)
            loss = mdn_loss_function(pi,mu,sigma,batch_y) 
            loss.backward()

            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            
            optimizer.step()

            train_loss += loss.item()

        scheduler.step()
            
        checkpoint_path_epoch = f"{checkpoint_path}_{epoch+1}.pth"
        torch.save(model.state_dict(), checkpoint_path_epoch)
        print(f"Model saved : {checkpoint_path_epoch}")

        print(f"Epoch {epoch}, Average loss : {train_loss / len(trainloader)}")


