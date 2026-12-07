from torch.utils.data import Dataset
import torch
    

class CarRacingDatasetMDNRNN(Dataset):

    def __init__(self,processed_pt_path,seq_len=100):

        self.dataset = []
        rollouts = torch.load(processed_pt_path)

        print("Loading preprocessed dataset from .pt file...")

        for rollout in rollouts:
            roll_mu = rollout["mu"]
            roll_logvar = rollout["logvar"]
            roll_actions = rollout["actions"]

            rollout_size = len(roll_mu)

            for i in range(rollout_size - seq_len):
                
                self.dataset.append({
                    "mu":roll_mu[i:i+seq_len],
                    "logvar":roll_logvar[i:i+seq_len],
                    "actions":roll_actions[i:i+seq_len]
                })  

        print(f"Dataset ready! Total sequences of length {seq_len}: {len(self.dataset)}")

    
    def __len__(self):
        return len(self.dataset)

    def get_latent_dim(self):
        return self.dataset[0]["mu"].shape[-1]

    def __getitem__(self,idx):

        mu = self.dataset[idx]["mu"]
        logvar = self.dataset[idx]["logvar"]
        actions = self.dataset[idx]["actions"]

        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(mu)
        z = std * eps + mu 

        z_input = z[:-1]
        z_target = z[1:]
        actions_input = actions[:-1]

        x = torch.cat((z_input,actions_input), 1)
        y = z_target 

        return x,y 
