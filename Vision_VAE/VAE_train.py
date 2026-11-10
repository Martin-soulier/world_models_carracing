import torch 
import torch.nn.functional as F
import sys 
import os 
from vision_model_VAE import Vision_VAE
from torch.utils.data import DataLoader

sys.path.append(os.path.abspath(os.path.join('..', 'data')))

from data_preprocessing_VAE import CarRacingDatasetVAE, preprocessing_dataset_VAE


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def loss_function(recons_x,x,mu,logvar):

    recons_loss = F.mse_loss(recons_x,x, reduction='sum')
    kl_div = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
    return recons_loss + kl_div, -recons_loss, -kl_div


def train_VAE(model,trainloader,nb_epoch=1): 
    
    optimizer = torch.optim.Adam(model.parameters(), lr=0.002)

    for epoch in range(nb_epoch):

        model.train()
        train_loss = 0
      
        for batch_idx,data in enumerate(trainloader):

            optimizer.zero_grad()

            recon_batch, mu, logvar = model(data)
            loss,err,kld = loss_function(recon_batch,data,mu,logvar)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()

        print(f"Epoch {epoch}, Average loss : {train_loss / len(trainloader.dataset)}")

data_dir = "" #add the kaggle corresponding path 
output_dir = "/kaggle/working/shard"
preprocessing_dataset_VAE(data_dir,output_dir=output_dir)

dataset = CarRacingDatasetVAE(output_dir)
trainloader = DataLoader(
    dataset, 
    batch_size=64,     
    shuffle=True,      
    num_workers=2
)

model = Vision_VAE()
model.to(device)
train_VAE(model,trainloader)
model_save_path = "carracing_vision_vae.pth"
torch.save(model.state_dict(), model_save_path)
print(f"Model successfully saved to: {model_save_path}")

