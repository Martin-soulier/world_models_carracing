import json
import os
import pickle
import time
import cma
import numpy as np
import torch


@torch.no_grad()
def dream_scores(weights, rnn, reward_model, z0_bank, n_dreams=16, steps=500, tau=1.0, device="cpu"):
    """Mean dreamed return of each candidate controller.

    weights : (P, 867) array, one controller per row
    All candidates start from the same n_dreams initial states (fair comparison).
    Returns : (P,) numpy array of scores.
    """
    w = torch.as_tensor(np.asarray(weights), dtype=torch.float32, device=device)
    P, H = w.size(0), rnn.get_hidden_size()
    W = w[:, :864].reshape(P, 3, 288)                        # (P, 3, 288)
    b = w[:, 864:].unsqueeze(1)                              # (P, 1, 3)

    start = torch.randint(len(z0_bank), (n_dreams,))
    z = z0_bank[start].to(device).unsqueeze(0).repeat(P, 1, 1)    # (P, n_dreams, 32)
    h = torch.zeros(P, n_dreams, H, device=device)
    hidden, total = None, torch.zeros(P, n_dreams, device=device)

    for _ in range(steps):
        a = torch.tanh(torch.einsum('pni,poi->pno', torch.cat((z, h), dim=2), W) + b)
        action = torch.stack([a[..., 0], (a[..., 1] + 1) / 2, a[..., 2].clamp(0, 1)], dim=-1)   # same mapping as Controleur

        z_flat, h_flat, a_flat = z.reshape(-1, 32), h.reshape(-1, H), action.reshape(-1, 3)
        total += reward_model(z_flat, h_flat, a_flat).view(P, n_dreams)

        z_flat, h_flat, hidden = rnn.dream_step(z_flat, a_flat, hidden)
        z, h = z_flat.view(P, n_dreams, 32), h_flat.view(P, n_dreams, H)

    return total.mean(dim=1).cpu().numpy()


def controleur_train_dream(rnn, reward_model, z0_bank, nb_gen_max=200, popsize=32, n_dreams=16,
                           steps=500, tau=1.0, sigma0=0.1, save_dir="/kaggle/working/dream",
                           resume_dir=None, device="cpu"):

    """Learn the linear controller with CMA-ES, evaluating every candidate inside the dream."""

    os.makedirs(save_dir, exist_ok=True)
    rnn, reward_model = rnn.to(device).eval(), reward_model.to(device).eval()

    save_ratio = 1000
    resume_dir = resume_dir or save_dir
    if os.path.exists(os.path.join(resume_dir, "es.pkl")):
        with open(os.path.join(resume_dir, "es.pkl"), "rb") as f:
            es = pickle.load(f)
        history = json.load(open(os.path.join(resume_dir, "history.json")))
        print(f"Resume at generation {es.countiter} (popsize={es.popsize})")
    else:
        es = cma.CMAEvolutionStrategy(np.zeros(867), sigma0,
                                      {'popsize': popsize, 'seed': 10, 'CMA_diagonal': True})
        history = []
        print(f"Starting dream training | popsize={es.popsize} | n_dreams={n_dreams} | steps={steps}")

    
    while not es.stop() and es.countiter < nb_gen_max:
        t0 = time.time()
        solutions = es.ask()
        scores = dream_scores(solutions, rnn, reward_model, z0_bank, n_dreams, steps, tau, device)
        es.tell(solutions, (-scores).tolist())

        history.append({"gen": es.countiter, "best": float(scores.max()), "mean": float(scores.mean())})
        np.save(os.path.join(save_dir, "cma_mean.npy"), es.mean)
        if es.countiter % save_ratio == 0:
            np.save(os.path.join(save_dir, f"cma_mean_gen{es.countiter}.npy"), es.mean)
        with open(os.path.join(save_dir, "es.pkl"), "wb") as f:
            f.write(es.pickle_dumps())
        json.dump(history, open(os.path.join(save_dir, "history.json"), "w"))
        print(f"gen {es.countiter} | dream best {scores.max():.1f} | avg {scores.mean():.1f} | {time.time()-t0:.0f}s")
    return es, history