import numpy as np 
import gymnasium as gym 
import os 

NB_ROLLOUTS = 5 
DATA_DIR = "data"

# Ensure the output directory exists
os.makedirs(DATA_DIR, exist_ok=True)


# Initialised the environment 
# Use a continuous space as it is done in the paper 
env = gym.make("CarRacing-v3", render_mode="rgb_array", lap_complete_percent=0.95, domain_randomize=False, continuous=True)

print(f"Starting collection of {NB_ROLLOUTS} rollouts.")

for iteration in range(NB_ROLLOUTS):

    # reset the environment
    observation, _ = env.reset()

    data_images = []
    data_actions = []
    data_rewards = []

    episode_over = False 

    while not episode_over:
        
        # sample a random action
        action = env.action_space.sample()

        # step in the environment
        observation, reward, terminated, truncated, info = env.step(action)

        # store the data
        data_images.append(observation)
        data_actions.append(action)
        data_rewards.append(reward)

        # check if the episode has ended
        episode_over = terminated or truncated

    # Save the data into a .npz file 
    filepath = f"data/rollout_{iteration}.npz"

    np.savez_compressed(filepath, 
                         images=np.array(data_images, dtype=np.uint8),
                         actions=np.array(data_actions, dtype=np.uint8),
                         rewards=np.array(data_rewards, dtype=np.uint8))

    print(f"Episode {iteration} finished !")


# closing properly the environment 
env.close()
print("Data collections completed successfully !")





