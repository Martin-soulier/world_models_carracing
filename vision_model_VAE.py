import torch 
import torch.nn as nn 
import torch.nn.functional as F

class Vision_VAE(nn.Module):

    def __init__(self, latent_dimension=32):
        super(Vision_VAE,self).__init__()

        #Encoder
        self.enc_conv1 = nn.Conv2d(in_channels=3,out_channels=32,kernel_size=4,stride=2,padding=0)
        self.enc_conv2 = nn.Conv2d(in_channels=32,out_channels=64,kernel_size=4,stride=2,padding=0)
        self.enc_conv3 = nn.Conv2d(in_channels=64,out_channels=128,kernel_size=4,stride=2,padding=0)
        self.enc_conv4 = nn.Conv2d(in_channels=128,out_channels=256,kernel_size=4,stride=2,padding=0)

        in_features_fc_enc = 1024 #2*2*256
        self.fc_mu = nn.Linear(in_features=in_features_fc_enc,out_features=latent_dimension)
        self.fc_logvar = nn.Linear(in_features=in_features_fc_enc,out_features=latent_dimension)

        #Decoder
        out_features_fc_dec = 1024
        self.fc_dec = nn.Linear(in_features=latent_dimension,out_features=out_features_fc_dec)

        self.dec_conv1 = nn.ConvTranspose2d(in_channels=1024,out_channels=128,kernel_size=5,stride=2)
        self.dec_conv2 = nn.ConvTranspose2d(in_channels=128,out_channels=64,kernel_size=5,stride=2)
        self.dec_conv3 = nn.ConvTranspose2d(in_channels=64,out_channels=32,kernel_size=6,stride=2)
        self.dec_conv4 = nn.ConvTranspose2d(in_channels=32,out_channels=3,kernel_size=6,stride=2)

        return None

    def encoder(self,x):
        x = F.relu(self.enc_conv1(x))
        x = F.relu(self.enc_conv2(x))
        x = F.relu(self.enc_conv3(x))
        x = F.relu(self.enc_conv4(x))

        x = torch.flatten(x, start_dim=1)

        mu = self.fc_mu(x)
        logvar = self.fc_logvar(x)

        return mu,logvar

    def reparametrize(self,mu,logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        z = mu + eps*std
        return z 

    def decoder(self,z):
        z = self.fc_dec(z)
        z = z.view(-1,1024,1,1)

        z = F.relu(self.dec_conv1(z))
        z = F.relu(self.dec_conv2(z))
        z = F.relu(self.dec_conv3(z))        
        z = torch.sigmoid(self.dec_conv4(z))

        return z 

    def forward(self,x):
        mu,logvar = self.encoder(x)
        z = self.reparametrize(mu,logvar)
        recons = self.decoder(z)

        return recons,mu,logvar 

def loss_function(recons_x,x,mu,logvar):

    recons_loss = F.mse_loss(recons_x,x, reduction='sum')
    kl_div = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
    return recons_loss + kl_div


#test if it works
if __name__ == "__main__":

    im_example = torch.randn(4,3,64,64)

    vae = Vision_VAE()

    recons_ex,mu,logvar = vae.forward(im_example)

    print(f"Input : {im_example.shape}")
    print(f"Output : {recons_ex.shape}")
    print(f"Mean : {mu.shape}")
    print(f"Logvar : {logvar.shape}")

    loss = loss_function(recons_ex,im_example,mu,logvar)
    print(f"Loss : {loss.item()}")


