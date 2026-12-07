from torch.utils.data import Dataset
import torch
    

class CarRacingDatasetMDNRNN(Dataset):

    """PyTorch Dataset yielding `(z_t, a_t) -> z_{t+1}` sequence windows for MDN-RNN training.

    Args:
        latent_dataset_path (str): Path to the latent dataset `.pt` file with `mu`, `logvar`, and `actions`.
        seq_len (int, optional): Window length per sampled sequence. Defaults to 100.
        stride (int, optional): Step size between consecutive sequence windows. Defaults to 15.
    """

    def __init__(self,latent_dataset_path,seq_len=100,stride=15):

        self.seq_len = seq_len
        self.nb_rollouts = 0
        self.rollouts = torch.load(latent_dataset_path)
        self.index_seq = []
        
        
        print("Loading preprocessed dataset from .pt file...")

        for roll_idx,rollout in enumerate(tqdm(self.rollouts)):
            self.nb_rollouts += 1
            rollout_size = len(rollout["mu"])
            for i in range(0,rollout_size - seq_len,stride):
                
                self.index_seq.append((roll_idx,i)) 

        print(f"Dataset with {self.nb_rollouts} rollouts ready ! Total sequences of length {seq_len}: {len(self.index_seq)}")

    
    def __len__(self):
        return len(self.index_seq)

    def get_latent_dim(self):
        return self.rollouts[0]["mu"].shape[-1]

    def __getitem__(self,idx):

        roll_idx, i = self.index_seq[idx]
        mu = self.rollouts[roll_idx]["mu"][i : i+self.seq_len]
        logvar = self.rollouts[roll_idx]["logvar"][i : i+self.seq_len]
        actions = self.rollouts[roll_idx]["actions"][i : i+self.seq_len]

        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(mu)
        z = std * eps + mu 
        
        z_input = z[:-1]
        z_target = z[1:]
        actions_input = actions[:-1]

        x = torch.cat((z_input,actions_input), 1)
        y = z_target 

        return x,y 