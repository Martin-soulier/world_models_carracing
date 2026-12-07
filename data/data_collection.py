import numpy as np 
import gymnasium as gym 
import os 


class BiasedRandomPolicy():

    """Block-based biased random driving policy for rollout data collection.

    Args:
        size_block (int, optional): Frames per behavior block. Defaults to 30.
        noise_std (float, optional): Gaussian noise standard deviation. Defaults to 0.1.
    """

    def __init__(self,size_block=30, noise_std=0.1):
        self.rng = np.random.default_rng()
        self.size_block = size_block
        self.noise_std = noise_std
        self.behaviors = (
        "accel",         # Strong acceleration, nearly straight trajectory
        "forward",       # Weak acceleratioon, nearly straigt trajectory
        "brake",         # Heavy braking
        "steer_left",    # Left turn at moderate speed
        "steer_right",   # Right turn at moderate speed
        "coast",         # No throttle or brake (coasting), slight steering adjustment
        "drift_left",    # Sharp left steering + throttle/pulse to induce drifting
        "drift_right",   # Sharp right steering + throttle/pulse to induce drifting
        "wiggle_cruise", # Cruising speed with oscillating steering
        )
        self.behaviors_weights = [
            0.2,  # accel
            0.2,  # forward 
            0.08,  # brake
            0.09,  # steer_left
            0.09,  # steer_right  
            0.08,  # coast
            0.08,  # drift_left
            0.08,  # drift_right 
            0.10,  # wiggle_cruise
        ]
        self.reset() 

    def reset(self):
        self.frame_remaining = 0
        self.current_behavior = ""
        self.next_turn_dir = "left"

    def _apply_turn_alternation(self, behavior):
        # Alternate turn direction across steer_* and drift_* behaviors, starting with left
        if behavior in ("steer_left", "steer_right"):
            chosen = f"steer_{self.next_turn_dir}"
            self.next_turn_dir = "right" if self.next_turn_dir == "left" else "left"
            return chosen

        if behavior in ("drift_left", "drift_right"):
            chosen = f"drift_{self.next_turn_dir}"
            self.next_turn_dir = "right" if self.next_turn_dir == "left" else "left"
            return chosen

        return behavior

    def chose_behavior(self):
        sampled = self.rng.choice(self.behaviors,p=self.behaviors_weights)
        self.current_behavior = self._apply_turn_alternation(sampled)
        return None

    def act(self):
        if self.current_behavior == "accel":
            steer = self.rng.uniform(-0.1, 0.1)
            gas = self.rng.uniform(0.6, 1.0)
            brake = 0.0

        elif self.current_behavior == "forward":
            steer = self.rng.uniform(-0.1,0.1)
            gas = self.rng.uniform(0.2,0.6)
            brake = 0.0
        
        elif self.current_behavior == "brake":
            steer = self.rng.uniform(-0.25, 0.25)
            gas = 0.0
            brake = self.rng.uniform(0.4, 0.9)
        
        elif self.current_behavior == "steer_left":
            steer = self.rng.uniform(-0.65, -0.25)
            gas = self.rng.uniform(0.2, 0.55)
            brake = 0.0
        
        elif self.current_behavior == "steer_right":
            steer = self.rng.uniform(0.25, 0.65)
            gas = self.rng.uniform(0.2, 0.55)
            brake = 0.0
        
        elif self.current_behavior == "coast":
            steer = self.rng.uniform(-0.2, 0.2)
            gas = 0.0
            brake = 0.0
        
        elif self.current_behavior == "drift_left":
            # Hard left steering + throttle to encourage loss of traction
            steer = self.rng.uniform(-1.0, -0.7)
            if self.rng.random() < 0.75:
                gas = self.rng.uniform(0.5, 0.95)
                brake = self.rng.uniform(0.0, 0.15)
            else:
                gas = self.rng.uniform(0.0,0.15)
                brake = self.rng.uniform(0.6,0.95)
        
        elif self.current_behavior == "drift_right":
            # Hard right steering + throttle to encourage loss of traction
            steer = self.rng.uniform(0.7, 1.0)
            if self.rng.random() < 0.75:
                gas = self.rng.uniform(0.5, 0.95)
                brake = self.rng.choice([0.0, 0.15])
            else:
                gas = self.rng.uniform(0.0,0.15)
                brake = self.rng.uniform(0.6,0.95)
        
        elif self.current_behavior == "wiggle_cruise":
            steer = self.rng.uniform(-0.4, 0.4)
            gas = self.rng.uniform(0.35, 0.65)
            brake = 0.0

        return steer,gas,brake
        
    def sample(self):
              
        if self.frame_remaining == 0:
            self.chose_behavior()
            self.frame_remaining = self.size_block
        steer, gas, brake = self.act()

        # Add slight Gaussian noise to avoid exact repetitions
        steer += self.rng.normal(0.0, self.noise_std)
        if gas > 0.0:
            gas += self.rng.normal(0.0, self.noise_std * 0.5)
        if brake > 0.0:
            brake += self.rng.normal(0.0, self.noise_std * 0.5)

        self.frame_remaining -= 1

        return np.array([np.clip(steer, -1.0, 1.0),np.clip(gas,0,1),np.clip(brake,0,1)], dtype=np.float32)
        

START = 0
NB_ROLLOUTS = 2000
BATCH_SIZE = 10
DATA_DIR = "data"
TIME_EPISODE = 500


# Ensure the output directory exists
os.makedirs(DATA_DIR, exist_ok=True)


# Initialised the environment 
# Use a continuous space as it is done in the paper 
env = gym.make("CarRacing-v3", render_mode="rgb_array", lap_complete_percent=0.95, domain_randomize=False, continuous=True)

print(f"Starting collection of {NB_ROLLOUTS} rollouts.")
# closing properly the environment 
batch_count = START // BATCH_SIZE

batch_images = []
batch_actions = []
batch_rewards = []

policy = BiasedRandomPolicy()

for iteration in range(START, START+NB_ROLLOUTS):

    # reset the environment
    observation, _ = env.reset()

    ep_images = []
    ep_actions = []
    ep_rewards = []
    
    episode_over = False 
    policy.reset()
    episode_frame = 0

    while not episode_over:
        
        # sample a random action
        action = policy.sample()

        # step in the environment
        observation, reward, terminated, truncated, info = env.step(action)

        # store the data
        ep_images.append(observation)
        ep_actions.append(action)
        ep_rewards.append(reward)

        # check if the episode has ended
        episode_over = terminated or truncated or (episode_frame > TIME_EPISODE)

        episode_frame += 1
        
    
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

        print('ok, télécharger')
        
        batch_images = []
        batch_actions = []
        batch_rewards = []

        batch_count += 1

    print(f"Episode {iteration} finished !")


# closing properly the environment 
env.close()
print("Data collections completed successfully !")
