"""Convolutional VAE"""

import torch
import torch.nn as nn


class ConvVAE(nn.Module):
    def __init__(self, latent_dim=32, ch=32):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Conv2d(1, ch, 4, 2, 1), nn.ReLU(),          # 28 -> 14
            nn.Conv2d(ch, 2 * ch, 4, 2, 1), nn.ReLU(),     # 14 -> 7
            nn.Flatten(),
        )
        self.fc_mu = nn.Linear(2 * ch * 7 * 7, latent_dim)
        self.fc_logvar = nn.Linear(2 * ch * 7 * 7, latent_dim)
        self.fc_dec = nn.Linear(latent_dim, 2 * ch * 7 * 7)
        self.dec = nn.Sequential(
            nn.ReLU(),
            nn.Unflatten(1, (2 * ch, 7, 7)),
            nn.ConvTranspose2d(2 * ch, ch, 4, 2, 1), nn.ReLU(),   # 7 -> 14
            nn.ConvTranspose2d(ch, 1, 4, 2, 1),                   # 14 -> 28
        )

    def encode(self, x):
        h = self.enc(x)
        return self.fc_mu(h), self.fc_logvar(h)

    def reparameterize(self, mu, logvar):
        eps = torch.randn_like(mu)
        return mu + torch.exp(0.5 * logvar) * eps

    def decode(self, z):
        return self.dec(self.fc_dec(z))      # logits (Bernoulli) or mean (Gaussian)

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        return self.decode(z), mu, logvar
