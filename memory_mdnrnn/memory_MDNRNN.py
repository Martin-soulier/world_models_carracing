import torch 
import torch.nn as nn
import torch.distributions as dist
import torch.nn.functional as F

class Memory_MDNRNN(nn.Module):

    def __init__(self,latent_dim=32,action_dim=3,hidden_size=256, nb_mixtures=5, temperature=1):

        super(Memory_MDNRNN,self).__init__()

        self.latent_dim = latent_dim
        self.action_dim = action_dim
        self.hidden_size = hidden_size
        self.nb_mixtures = nb_mixtures
        self.temperature = temperature

        input_size = latent_dim + action_dim

        self.lstm = nn.LSTM(input_size, hidden_size,batch_first=True)

        self.pi_network = nn.Linear(in_features=hidden_size, out_features=nb_mixtures)
        self.mu_network = nn.Linear(in_features=hidden_size, out_features=nb_mixtures*latent_dim) #the means
        self.sigma_network = nn.Linear(in_features=hidden_size, out_features=nb_mixtures*latent_dim) #the variances

    def get_hidden_size(self):
        return self.hidden_size

    def forward_lstm(self,x,hidden=None):
        """x : (batch_size, seq_len, latent_dim + action_dim)"""
        return self.lstm(x,hidden)

    def forward(self,x,hidden=None):

        """x : (batch_size, seq_len, latent_dim + action_dim)"""
        
        lstm_output, (h_n,c_n) = self.lstm(x,hidden)

        batch_size, seq_len, _ = lstm_output.shape

        pi = F.softmax(self.pi_network(lstm_output), dim=-1)
        mu = self.mu_network(lstm_output)
        mu = mu.view(batch_size, seq_len, self.nb_mixtures, self.latent_dim)

        sigma = self.sigma_network(lstm_output)
        sigma = (F.softplus(sigma) + 1e-5).view(batch_size, seq_len, self.nb_mixtures, self.latent_dim)

        return pi,mu,sigma, (h_n,c_n)

    def sample(self,x,hidden=None):

        pi,mu,sigma,_ = self.forward(x,hidden)

        pi_last = pi[:,-1,:]
        mu_last = mu[:,-1,:]
        sigma_last = sigma[:,-1,:]        

        categorical = dist.Categorical(pi_last)
        components_index = categorical.sample()

        batch_indices = torch.arange(pi_last.size(0))
        chosen_mu = mu_last[batch_indices, components_index, :]
        chosen_sigma = sigma_last[batch_indices, components_index, :]  

        scaled_sigma = chosen_sigma * (self.temperature ** 0.5)

        z = torch.randn_like(chosen_mu)
        samples = scaled_sigma * z + chosen_mu

        return samples 

    def dream_step(self, z, action, hidden=None):

        """Advance the model by one imagined step, without any real observation.
    
        Args:
            z           : (B, latent_dim)  current latent state z_t
            action      : (B, action_dim)  action a_t played from z_t
            hidden      : (h, c) LSTM state, each (1, B, hidden_size), or None at the start
    
        Returns:
            z_next : (B, latent_dim)  sampled latent state z_{t+1}
            h_next : (B, hidden_size) LSTM output, i.e. the "h_{t+1}" given to the controller
            hidden : (h, c)           LSTM state to pass to the next call
        """
        x = torch.cat((z, action), dim=1).unsqueeze(1)                 # (B, 1, latent+action)
        pi, mu, sigma, hidden = self.forward(x, hidden)
        pi, mu, sigma = pi[:, 0], mu[:, 0], sigma[:, 0]                # (B,K), (B,K,D), (B,K,D)
    
        k = torch.multinomial(pi ** (1.0 / self.temperature), 1).squeeze(1)  # (B,)
        idx = torch.arange(z.size(0), device=z.device)
    
        z_next = mu[idx, k] + sigma[idx, k] * (self.temperature ** 0.5) * torch.randn_like(z)
        h_next = hidden[0][-1]                                         # (B, hidden_size)
        return z_next, h_next, hidden
