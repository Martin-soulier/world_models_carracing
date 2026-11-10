import torch 
import torch.nn.functional as F
from memory_MDNRNN import Memory_MDNRNN
import torch.distributions as dist
import sys 
import os
from torch.utils.data import DataLoader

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
    
    normal_dist = dist.Normal(mu, sigma)

    log_probs = normal_dist.log_prob(target_expanded).sum(dim=-1)
    log_pi = torch.log(pi+eps)
    log_mix_probs = torch.logsumexp(log_pi + log_probs, dim=-1)

    loss = -torch.mean(log_mix_probs)

    return loss 


def train_MDNRNN(model,trainloader,nb_epoch=20):

    optimizer = torch.optim.Adam(model.parameters(), lr=0.002)

    for epoch in range(nb_epoch):

        model.train()
        train_loss = 0

        for batch_x, batch_y in trainloader:
            
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            optimizer.zero_grad()

            pi,mu,sigma = model(batch_x)
            loss = mdn_loss_function(pi,mu,sigma,batch_y) 
            loss.backward()
            optimizer.step()

            train_loss += loss.item()

        print(f"Epoch {epoch}, Average loss : {train_loss / len(trainloader)}")


data_dir = "" #add the corresponding path
model_VAE_dir = "" #add the corresponding path 
dataset = CarRacingDatasetMDNRNN(data_dir,model_VAE_dir)

trainloader = DataLoader(
    dataset, 
    batch_size=64,     
    shuffle=True,      
    num_workers=2
)

latent_dim = dataset.get_latent_dim()
action_dim = 3
hidden_size = 256
nb_mixtures = 5 
model = Memory_MDNRNN(latent_dim,action_dim,hidden_size,nb_mixtures)
model.to(device)
train_MDNRNN(model,trainloader)

model_save_path = "carracing_memory_MDNRNN.pth"
torch.save(model.state_dict(), model_save_path)
print(f"Model successfully saved to: {model_save_path}")