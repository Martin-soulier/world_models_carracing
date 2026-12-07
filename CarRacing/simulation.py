import numpy as np 
import os 
import sys 
import torch 

sys.path.append(os.path.abspath(os.path.join('..', 'data')))

from data_preprocessing_VAE import preprocessing_frame


def simulation_rollout(env,vae,mdnrnn,controleur,seed=0):

    observation,_ = env.reset()

    roll_reward = 0
    roll_images = []
    episode_over = False 
    action = np.zeros(3)

    hidden_state = None

    while not episode_over:

        frame = preprocessing_frame(observation)
        
        mu,logvar = vae.encoder(frame)

        z = vae.reparametrize(mu,logvar)
        x_in = torch.cat((z, action), dim=1).unsqueeze(1)

        h,hidden_state = mdnrnn.forward_lstm(x_in,hidden_state)

        input_c = torch.cat((z,h), dim=1)
        action = controleur(input_c)

        observation, reward, terminated, truncated, info = env.step(action)

        roll_reward += reward
        roll_images.append(frame)
        episode_over = terminated or truncated 


    return roll_images,roll_reward