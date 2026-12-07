import torch
import numpy as np
import cma  
import os 
import sys 
from controleur_model import Controleur

sys.path.append(os.path.abspath(os.path.join('..', 'CarRacing')))

from simulation import simulation_rollout



def evaluate(env,vae,mdnrnn,controleur,nb_episode=16,seeds=None):
    seeds = np.zeros(16) if seeds is None else seeds
    with torch.no_grad():
        return np.mean([simulation_rollout(env,vae,mdnrnn,controleur,s)[1] for s in seeds])


def controleur_train(env,vae,mdnrnn,nb_episode=16,nb_ep_max=1000, input_dim=288, output_dim=3, seeds=None,save_dir=""):

    nb_param = 288*3 + 3   # (256+32)*3 + 3
    es = cma.CMAEvolutionStrategy(np.zeros(nb_param), 0.1, {'popsize':64, 'seed':10})
    nb_ep = 0 
    best_score = -np.inf 
    best_w = None 
    save_path = os.join(save_dir, "best_controleur_w.npy")

    while not es.stop() and nb_ep < nb_ep_max:

        solutions = es.ask()
        controleurs = [Controleur(w, input_dim, output_dim) for w in solutions]
        rewards = [evaluate(env,vae,mdnrnn,controleur,nb_episode,seeds) for controleur in controleurs]

        es.tell(solutions,[-r for r in rewards])
        es.disp()

        gen_best_idx = int(np.argmax(rewards))
        gen_best_score = rewards[gen_best_idx]
        gen_best_w = solutions[gen_best_idx]

        if gen_best_score > best_score:
            best_score = gen_best_score
            best_w = np.array(gen_best_w, copy=True)
            np.save(save_path, best_w)

        nb_ep += 1
        print(f'episode : {nb_ep}, the best score = {np.max(rewards)}, the average score is {np.mean(rewards)}')

    best_controleur = Controleur(best_w, input_dim, output_dim)
    return best_controleur, best_w, best_score



