import numpy as np 
import os 
import sys 
import torch 
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent
sys.path.append(str(project_root / "data"))

from data_preprocessing_VAE import preprocessing_frame

def simulation_rollout(env,vae,mdnrnn,controller,seed=None, keep_frame=False, max_steps=500, patience=100):

    """Run a single rollout episode with the World Model.

    Args:
        env: Gymnasium/Gym environment with `reset` and `step` methods.
        vae: VAE model exposing `encoder` and `reparametrize` (latent dim 32).
        mdnrnn: MDN-RNN model exposing `get_hidden_size` and `forward_lstm`.
        controller: Callable mapping a `(288,)` NumPy array (`[z, h]`) to a `(3,)` action.
        seed (int, optional): Random seed for `env.reset`. Defaults to None.
        keep_frame (bool, optional): Whether to collect preprocessed `(1, 3, 64, 64)` frames. Defaults to False.
        max_steps (int, optional): Maximum steps per episode. Defaults to 500.
        patience (int, optional): Max steps without positive reward before stopping. Defaults to 100.

    Returns:
        tuple[list[torch.Tensor], float]: `(roll_images, roll_reward)` with collected frames and total episode reward.
    """

    if seed is None:
        rng = np.random.default_rng()
        seed = int(rng.integers(low=0, high=2**32-1, dtype=np.uint64))

    observation,_ = env.reset(seed=int(seed))

    roll_reward = 0
    roll_images = []
    episode_over = False 
    last_gain = 0

    hidden_state = None
    h = torch.zeros(mdnrnn.get_hidden_size()).unsqueeze(0)     #(1, 256)
    t = 0
    
    while not episode_over:
        
        frame = preprocessing_frame(observation).unsqueeze(0)  #(1,3,64,64)
        
        mu,logvar = vae.encoder(frame)                         #(1, 32)

        z = vae.reparametrize(mu,logvar) #(1,32) 

        input_c = torch.cat((z,h), dim=1).squeeze(0).numpy()  #(288,)
        action = controller(input_c)                          #(3)         
        a_t = torch.from_numpy(action).unsqueeze(0)           #(1,3)
 
        x_in = torch.cat((z, a_t), dim=1).unsqueeze(1)     #(1,1,35)
        output_lstm,hidden_state = mdnrnn.forward_lstm(x_in,hidden_state)
        h = output_lstm[:, 0, :]                              #(1, 256)
        
        observation, reward, terminated, truncated, info = env.step(action)

        roll_reward += reward
        if keep_frame:
            roll_images.append(frame)
        if reward > 0:
            last_gain = t

        episode_over = terminated or truncated or (t-last_gain > patience) or (t >= max_steps)
        t += 1

    return roll_images,roll_reward