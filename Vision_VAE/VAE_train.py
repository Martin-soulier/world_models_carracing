import torch 
import torch.nn.functional as F
import sys 
import os 
from vision_model_VAE import Vision_VAE
from torch.utils.data import DataLoader

sys.path.append(os.path.abspath(os.path.join('..', 'data')))

from data_preprocessing_VAE import CarRacingDatasetVAE, preprocessing_dataset_VAE


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def loss_function(recons_x,x,mu,logvar,kl_tolerance=0.5):

    """Compute VAE reconstruction loss, KL loss with free bits, and total loss.

    Args:
        recons_x (torch.Tensor): Reconstructed batch of shape `(B, 3, 64, 64)`.
        x (torch.Tensor): Input batch of shape `(B, 3, 64, 64)`.
        mu (torch.Tensor): Latent mean tensor of shape `(B, latent_dim)`.
        logvar (torch.Tensor): Latent log-variance tensor of shape `(B, latent_dim)`.
        kl_tolerance (float, optional): Free-bits floor per latent dimension. Defaults to 0.5.

    Returns:
        tuple[torch.Tensor, torch.Tensor, torch.Tensor]: `(total_loss, recons_loss, kl_loss)`.
    """

    recons_loss = torch.sum((recons_x - x).pow(2), dim=[1, 2, 3]).mean()
    kl_div = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp(), dim=1)

    latent_dim = mu.shape[1]
    kl_loss = torch.mean(torch.clamp(kl_div, min=kl_tolerance * latent_dim))
    
    total_loss = recons_loss + kl_loss
    return total_loss, recons_loss, kl_loss


def train(model,trainloader,nb_epoch=1): 
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    print("The training start...")
    for epoch in range(nb_epoch):
        print(f"Start epoch {epoch+1}")
        model.train()
        train_loss = 0
        train_recons_loss = 0
        train_kld_div = 0
      
        for batch_idx,data in enumerate(trainloader):
            data = data.to(device, non_blocking=True)
            
            optimizer.zero_grad()

            recon_batch, mu, logvar = model(data)
            loss,err,kld = loss_function(recon_batch,data,mu,logvar)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            train_recons_loss += err.item()
            train_kld_div += kld.item()

        print(f"Epoch {epoch}, Average loss : {train_loss / len(trainloader)}")
        print(f"Epoch {epoch}, Average recons_loss : {train_recons_loss / len(trainloader)}")
        print(f"Epoch {epoch}, Average kld div: {train_kld_div / len(trainloader)}")

        model_save_path = f"carracing_vision_vae_epoch{epoch}.pth"
        torch.save(model.state_dict(), model_save_path)