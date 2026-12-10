import torch 
import numpy as np
import os 
import sys 
from tqdm import tqdm 
import glob
from data_preprocessing_VAE import preprocessing_frame

sys.path.append(os.path.abspath(os.path.join('..', 'vision_vae')))

from vision_model_VAE import Vision_VAE

def create_latent_dataset(data_dir, model_VAE_dir,output_dir, batch_size=64):

    """Encode rollout `.npz` files into latent `(mu, logvar, actions, rewards)` `.pt` chunks.

    Args:
        data_dir (str): Root directory containing `.npz` rollout files.
        model_VAE_dir (str): Path to saved `Vision_VAE` state weights.
        output_dir (str): Destination `.pt` file path for saving encoded rollouts.
        batch_size (int, optional): Frame batch size during VAE inference. Defaults to 64.
    """

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = Vision_VAE()
    model.load_state_dict(torch.load(model_VAE_dir, map_location=device)) 
    model.to(device) 
    model.eval()

    files_path = sorted(glob.glob(os.path.join(data_dir,"**/*.npz"), recursive=True))

    dataset = []
    nb_roll = 0 
    
    print("Starting creating dataset")
    for path in tqdm(files_path):
        with np.load(path, allow_pickle=True) as data:
            if "images" in data and "actions" in data:
                
                for roll_img, roll_action, roll_rewards in zip(data["images"], data["actions"], data["rewards"]):
                    nb_roll += 1
                    roll_mu = []
                    roll_logvar = []

                    preprocessed_frames = torch.stack([preprocessing_frame(img) for img in roll_img])

                    for i in range(0,len(preprocessed_frames), batch_size):
                        with torch.no_grad():
                            sub_batch = preprocessed_frames[i : i+batch_size].to(device)
                            _,mu,logvar = model(sub_batch)
                            roll_mu.append(mu.cpu())
                            roll_logvar.append(logvar.cpu())

                    dataset.append({
                            "mu": torch.cat(roll_mu, dim=0),
                            "logvar": torch.cat(roll_logvar, dim=0),
                            "actions": torch.tensor(np.array(roll_action, dtype=np.float32)),
                            "rewards": torch.tensor(np.array(roll_reward, dtype=np.float32))
                        })


    torch.save(dataset, output_dir)

    print(f"Dataset saved as {output_dir} with {nb_roll} rollouts.")



    

                    
