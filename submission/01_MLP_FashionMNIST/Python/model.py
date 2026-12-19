"""INT8 784 -> 256 -> 128 -> 10 MLP; INT32 logits, rounded dyadic ReLU."""
import numpy as np

# Calibrated constants, also set in common/HDL/include/mlp_params.svh.
QUANT = {'M0': 24639, 'S0': 25, 'M1': 26331, 'S1': 24}

def forward(x, weights, biases, quant):
    h1 = ((x @ weights[0] + biases[0]) * quant['M0'] + (1 << (quant['S0']-1))) >> quant['S0']
    h1 = np.clip(h1, 0, 127)
    h2 = np.clip(((h1 @ weights[1] + biases[1]) * quant['M1'] + (1 << (quant['S1']-1))) >> quant['S1'], 0, 127)
    return h1, h2, h2 @ weights[2] + biases[2]
