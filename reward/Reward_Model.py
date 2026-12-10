import torch
import torch.nn as nn
import torch.nn.functional as F


@torch.no_grad()
def build_reward_data(latent_dataset, rnn, max_episodes=300):

    """Build training and validation tensors for the reward model."""

    Z, H, A, R, EP, Z0 = [], [], [], [], [], []
    for i, ep in enumerate(latent_dataset[:max_episodes]):
        mu, logvar, a, r = ep["mu"], ep["logvar"], ep["actions"], ep["rewards"]
        T = min(len(mu), len(a), len(r))
        mu, logvar, a, r = mu[:T], logvar[:T], a[:T], r[:T].float()

        z = mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)      
        out, _ = rnn.forward_lstm(torch.cat((z, a), 1).unsqueeze(0))  # (1, T, 256)
        h = torch.cat((torch.zeros(1, rnn.get_hidden_size()), out[0, :-1]), 0)   # h_t : State before (z_t, a_t)

        Z.append(z)
        H.append(h)
        A.append(a)
        R.append(r)
        EP.append(torch.full((T,), i))
        Z0.append(z[0])
    return (torch.cat(Z), torch.cat(H), torch.cat(A),
            torch.cat(R).clamp(min=-1.0),        
            torch.cat(EP), torch.stack(Z0))


class RewardModel(nn.Module):   

    """MLP predicting instantaneous reward from (z, h, a)."""
    
    def __init__(self, zd=32, hd=256, ad=3):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(zd + hd + ad, 128), nn.ReLU(), nn.Linear(128, 1))
    
    def forward(self, z, h, a):
        return self.net(torch.cat((z, h, a), 1)).squeeze(1)



def train_reward_model(rm, Z, H, A, R, EP, epochs=10, bs=512, lr=1e-3, val_frac=0.1):

    """Train the reward model with MSE loss"""

    n_ep = int(EP.max()) + 1
    val_mask = EP >= int((1 - val_frac) * n_ep)
    tr, va = (~val_mask).nonzero().squeeze(1), val_mask.nonzero().squeeze(1)
    opt = torch.optim.Adam(rm.parameters(), lr)

    for epoch in range(epochs):
        rm.train()
        for idx in tr[torch.randperm(len(tr))].split(bs):
            loss = F.mse_loss(rm(Z[idx], H[idx], A[idx]), R[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
        rm.eval()
        with torch.no_grad():
            val = F.mse_loss(rm(Z[va], H[va], A[va]), R[va]).item()
        print(f"epoch {epoch+1} | val MSE {val:.4f}")

    return rm