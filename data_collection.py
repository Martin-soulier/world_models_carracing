import numpy as np 
import gymnasium as gym 
import os 

NB_ROLLOUTS = 5
BATCH_SIZE = 200 
DATA_DIR = "data"

# Ensure the output directory exists
os.makedirs(DATA_DIR, exist_ok=True)


# Initialised the environment 
# Use a continuous space as it is done in the paper 
env = gym.make("CarRacing-v3", render_mode="rgb_array", lap_complete_percent=0.95, domain_randomize=False, continuous=True)

print(f"Starting collection of {NB_ROLLOUTS} rollouts.")

batch_count = 0

batch_images = []
batch_actions = []
batch_rewards = []


for iteration in range(NB_ROLLOUTS):

    # reset the environment
    observation, _ = env.reset()

    ep_images = []
    ep_actions = []
    ep_rewards = []

    episode_over = False 

    while not episode_over:
        
        # sample a random action
        action = env.action_space.sample()

        # step in the environment
        observation, reward, terminated, truncated, info = env.step(action)

        # store the data
        ep_images.append(observation)
        ep_actions.append(action)
        ep_rewards.append(reward)

        # check if the episode has ended
        episode_over = terminated or truncated

    # Store the episode images/actions/rewards in the current batch
    batch_images.append(np.array(ep_images, dtype=np.uint8))
    batch_actions.append(np.array(ep_actions, dtype=np.float32))
    batch_rewards.append(np.array(ep_rewards, dtype=np.float32))

    # Save the data when the batch has the good size
    if (iteration+1) % BATCH_SIZE == 0 or (iteration+1) == NB_ROLLOUTS:

        # Save the data into a .npz file 
        filepath = os.path.join(DATA_DIR, f"rollouts_batch_{batch_count:03d}.npz")

        np.savez_compressed(filepath, 
                            images=np.array(batch_images, dtype=object),
                            actions=np.array(batch_actions, dtype=object),
                            rewards=np.array(batch_rewards, dtype=object))
        
        batch_images = []
        batch_actions = []
        batch_rewards = []

        batch_count += 1

    print(f"Episode {iteration} finished !")


# closing properly the environment 
env.close()
print("Data collections completed successfully !")





