from data_preprocessing_VAE import preprocessing_frame
from torch.utils.data import Dataset
import numpy as np
import torch
import glob
import os 
from tqdm import tqdm
import sys 

sys.path.append(os.path.abspath(os.path.join('..', 'Vision_VAE')))

from vision_model_VAE import Vision_VAE

def frame_to_gaussian(frame,model):

    preprocessed_frame = preprocessing_frame(frame).unsqueeze(0)   
    _,mu,logvar = model(preprocessed_frame)

    return mu,logvar
    

class CarRacingDatasetMDNRNN(Dataset):

    def __init__(self, data_dir,model_VAE_dir,seq_len=100):

        self.model = Vision_VAE()
        self.model.load_state_dict(torch.load(model_VAE_dir))  
        self.model.eval()     

        files_path = glob.glob(os.path.join(data_dir,"**/*.npz"), recursive=True)

        self.dataset = []

        print("Starting reading the rollouts")
        for path in tqdm(files_path):
            with np.load(path, allow_pickle=True) as data:
                if "images" in data:
                    
                    batch_images = data["images"]
                    batch_actions = data["actions"]

                    for roll_img, roll_act in zip(batch_images,batch_actions):
                        
                        roll_mu = []
                        roll_logvar = []
                        for img in roll_img:
                            with torch.no_grad():
                                mu,logvar = frame_to_gaussian(img, self.model)
                            roll_mu.append(mu.squeeze(0))
                            roll_logvar.append(logvar.squeeze(0))

                        roll_mu = torch.stack(roll_mu)
                        roll_logvar = torch.stack(roll_logvar)
                        roll_actions = torch.tensor(roll_act, dtype=torch.float32)

                        rollout_size = len(roll_mu)

                        for i in range(rollout_size - seq_len):
                            
                            self.dataset.append({
                                "mu":roll_mu[i:i+seq_len],
                                "logvar":roll_logvar[i:i+seq_len],
                                "actions":roll_actions[i:i+seq_len]
                            })  

    
    def __len__(self):
        return len(self.dataset)

    def get_latent_dim(self):
        return self.model.get_latent_dim()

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
