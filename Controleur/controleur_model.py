import numpy as np 


class Controleur:

    def __init__(self,w,input_dim=288, output_dim=3):

        self.input_dim = input_dim
        self.output_dim = output_dim 
        nb_weights = input_dim*output_dim
        self.w = w[:nb_weights].reshape(output_dim, input_dim)
        self.b = w[nb_weights:]

    def __call__(self,x):

        return self.w @ x + self.b


