import numpy as np 


class Controleur:

    """Linear controller mapping concatenated state/hidden vectors to CarRacing actions.

    Args:
        w (array-like): Flattened parameter vector containing weights followed by biases.
        input_dim (int, optional): Input feature dimension. Defaults to 288.
        output_dim (int, optional): Number of control action outputs. Defaults to 3.
    """

    def __init__(self,w,input_dim=288, output_dim=3):

        self.input_dim = input_dim
        self.output_dim = output_dim 
        nb_weights = input_dim*output_dim
        self.w = np.asarray(w[:nb_weights], dtype=np.float32).reshape(output_dim, input_dim)
        self.b = np.asarray(w[nb_weights:], dtype=np.float32)

    def __call__(self,x):

        z = np.tanh(self.w @ x + self.b)
        return np.array([z[0], (1+z[1])/2 , np.clip(z[2],0,1)], dtype=np.float32)


