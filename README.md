# World Models (Ha & Schmidhuber, 2018) — From Scratch

A from-scratch implementation of **"World Models"** (*Ha & Schmidhuber, 2018*) on `CarRacing`. The agent learns a compressed representation of the environment, predicts future states and rewards, and trains its driving policy inside its own learned dream.


| Real Environment | VAE Reconstruction |
| :---: | :---: |
| ![Real Environment](assets/gymenv_gif/simulation.gif) | ![VAE Reconstructed View](assets/gymenv_gif/simulation_with_vae.gif) |