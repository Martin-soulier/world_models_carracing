import torch
import numpy as np
import cma  
import os 
import sys 
from controleur_model import Controleur

sys.path.append(os.path.abspath(os.path.join('..', 'car_racing')))

from simulation import simulation_rollout  

_env = _vae = _rnn = None

def init_worker(vae_dir, mdnrnn_dir):

    """Initialize per-worker environment, VAE, and MDN-RNN models for parallel rollouts.

    Args:
        vae_dir (str): Path to saved `Vision_VAE` state weights.
        mdnrnn_dir (str): Path to saved `Memory_MDNRNN` state weights.
    """

    global _env, _vae, _rnn
    torch.set_num_threads(1)
    torch.manual_seed(os.getpid())
    _env = gym.make("CarRacing-v3", render_mode="rgb_array",
                    lap_complete_percent=0.95, domain_randomize=False, continuous=True)
    _vae = Vision_VAE(latent_dimension=32)
    _vae.load_state_dict(torch.load(vae_dir, map_location="cpu")); _vae.eval()
    _rnn = Memory_MDNRNN(latent_dim=32, action_dim=3)
    _rnn.load_state_dict(torch.load(mdnrnn_dir, map_location="cpu")); _rnn.eval()


def eval_candidate(args):

    """Evaluate a candidate controller across seeds in a worker process.
    Args:
        args (tuple[array-like, list[int], int]): Tuple of `(weights, seeds, max_steps)`.
    Returns:
        float: Mean rollout reward across the given seeds.
    """

    w, seeds, max_steps = args
    c = Controleur(w, 288, 3)
    with torch.no_grad():
        return float(np.mean([simulation_rollout(_env, _vae, _rnn, c, int(s),
                                                 max_steps=max_steps)[1] for s in seeds]))



def controleur_train(pool, nb_gen_max=100, nb_episode=4, popsize=32, max_steps=500,
                     input_dim=288, output_dim=3, input_dir="controleur_trained",save_dir="", sigma0=0.1, ):
    
    """Train controller parameters with CMA-ES in parallel using a worker pool.

    Args:
        pool (Pool): Worker pool used to evaluate candidate rollouts in parallel.
        nb_gen_max (int, optional): Maximum CMA-ES generations. Defaults to 100.
        nb_episode (int, optional): Rollout episodes per candidate per generation. Defaults to 4.
        popsize (int, optional): Candidate population size per generation. Defaults to 32.
        max_steps (int, optional): Maximum steps per rollout episode. Defaults to 500.
        input_dim (int, optional): Controller input dimension. Defaults to 288.
        output_dim (int, optional): Controller output dimension. Defaults to 3.
        input_dir (str, optional): Directory for optional resume checkpoints. Defaults to `"controleur_trained"`.
        save_dir (str, optional): Directory for saving checkpoints and logs. Defaults to `"/kaggle/working"`.
        sigma0 (float, optional): Initial CMA-ES step size. Defaults to 0.1.

    Returns:
        tuple[cma.CMAEvolutionStrategy, list[dict]]: Trained CMA-ES instance and training history.
    """
    
    nb_param = input_dim * output_dim + output_dim
    ckpt = os.path.join(save_dir, "es.pkl")
    hist_path = os.path.join(save_dir, "history.json")

    ckpt_input = os.path.join(input_dir, "es.pkl")
    hist_path_input = os.path.join(input_dir, "history.json")

    #If we need to resume a training session
    if os.path.exists(ckpt_input):                       
        with open(ckpt_input, "rb") as f: 
            es = pickle.load(f)
        history = json.load(open(hist_path_input))
        print(f"Resume at generation {es.countiter}")
    else:
        es = cma.CMAEvolutionStrategy(np.zeros(nb_param), sigma0,
                              {'popsize': popsize, 'seed': 10, 'CMA_diagonal': True})
        history = []
        print("Start of training")

    rng = np.random.default_rng(1000 + es.countiter)
    while not es.stop() and es.countiter < nb_gen_max:
        t0 = time.time()
        seeds = rng.integers(0, 2**31 - 1, size=nb_episode).tolist() 
        solutions = es.ask()
        rewards = pool.map(eval_candidate, [(w, seeds, max_steps) for w in solutions], chunksize=1)
        es.tell(solutions, [-r for r in rewards])

        history.append({"gen": es.countiter, "best": max(rewards), "mean": float(np.mean(rewards)),
                        "episodes_cumul": es.countiter * len(solutions) * nb_episode})
        np.save(os.path.join(save_dir, "cma_mean.npy"), es.mean)       
        with open(ckpt, "wb") as f: f.write(es.pickle_dumps())
        json.dump(history, open(hist_path, "w"))
        print(f"gen {es.countiter} | best {max(rewards):.1f} | avg {np.mean(rewards):.1f} "
              f"| {time.time()-t0:.0f}s")
    return es, history




