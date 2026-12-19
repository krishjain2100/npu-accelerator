"""Run integer inference from HDL weights and selected input memories.

Outputs are computed on demand; no saved golden outputs are needed.
"""
import argparse
import importlib.util
from pathlib import Path

import numpy as np
from memory import read, matrix
import lenet_model
from transformer_memory import load, embed, layers

ROOT = Path(__file__).resolve().parents[2]
FOLDERS = dict(zip(('mlp', 'lenet', 'audio', 'bert', 'gpt', 'sweep', 'unified'), (
    '01_MLP_FashionMNIST', '02_LeNet_MNIST', '03_DSCNN_SpeechCommands',
    '04_BERT_SST2', '05_GPT_TinyStories', '06_LeNet_PK_Sweep', '07_Unified_Accelerator')))
CONFIGS = ('p4_k8_8_8', 'p8_k8_8_8', 'p16_k8_8_8', 'p8_k5_8_3', 'p8_k5_8_2')


def model_module(name):
    spec = importlib.util.spec_from_file_location(name + '_reference', ROOT / FOLDERS[name] / 'Python/model.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def infer(name, case=0, input_file=None, unified=False, config='p8_k8_8_8'):
    """Return logits (one row per input), or the GPT prompt plus generated IDs."""
    folder = ROOT / FOLDERS[name]
    sub = 'p8_k5_8_3' if name == 'lenet' else 'p8' if name == 'audio' else 'p16'
    p, factors = 8, (5, 8, 3)
    if name == 'sweep':
        parts = config.split('_')
        p = int(parts[0][1:])
        factors = (int(parts[1][1:]), int(parts[2]), int(parts[3]))
        sub = config
    mem = folder / 'HDL/mem' / sub
    if unified and name in ('mlp', 'lenet', 'audio'):
        sub = {'mlp': 'mlp_p8', 'lenet': 'lenet_p8_k5', 'audio': 'audio_p8'}[name]
        mem = ROOT / FOLDERS['unified'] / 'HDL/mem' / sub
        factors = (5, 5, 5)
    if input_file:
        path = Path(input_file)
    elif unified:
        path = ROOT / 'inputs/unified' / f'{name}.hex'
    else:
        selected_case = case or 1
        filename = f'case_{selected_case}_p{p}.hex' if name == 'sweep' else f'case_{selected_case}.hex'
        path = ROOT / 'inputs' / name / filename
    if name == 'mlp':
        model = model_module(name)
        lanes = 8 if unified else 16
        weights, biases = [], []
        for i, (k, n) in enumerate(((784, 256), (256, 128), (128, 10))):
            weights.append(matrix(mem / (f'l{i}_weights.hex' if unified else f'l{i}_w_p16.hex'), k, n, lanes)[0])
            biases.append(read(mem / (f'l{i}_bias.hex' if unified else f'l{i}_b_p16.hex'), lanes, 32)[:n])
        inputs = read(path, 8 if unified else 1).reshape(-1, 784)
        return np.asarray([model.forward(x, weights, biases, model.QUANT)[-1] for x in inputs])
    if name in ('lenet', 'sweep'):
        lenet_model.ROM, lenet_model.P = mem, p
        lenet_model.FACTORS = dict(zip(('c1', 'c2', 'c3'), factors))
        inputs = read(path, p).reshape(-1, 32, 32, 1)
        return np.asarray([lenet_model.forward(x)[-1] for x in inputs])
    if name == 'audio':
        import torch
        torch.set_num_threads(1)
        model = model_module(name)
        weights = {'shifts': np.array(model.SHIFTS)}
        for i in range(9):
            shape = (64, 1, 10, 4) if i == 0 else (64, 1, 3, 3) if i % 2 else (64, 64, 1, 1)
            weights[f'w{i}'] = read(mem / f'audio_w{i}.hex').reshape(shape)
            weights[f'b{i}'] = read(mem / f'audio_b{i}.hex', bits=32)
        weights['wf'] = read(mem / 'audio_wf.hex').reshape(12, 64)
        weights['bf'] = read(mem / 'audio_bf.hex', bits=32)
        inputs = read(path, 8).reshape(-1, 496)[:, :490].reshape(-1, 49, 10)
        return np.asarray([model.integer_reference(x, weights)[-1] for x in inputs])
    model = model_module(name)
    q = load(mem, 2048 if name == 'bert' else 512)
    tokens = read(path, bits=16).tolist()
    if name == 'bert':
        cls = layers(embed(tokens, q, model), q, model, bert=True)[0]
        logits = np.asarray(cls) @ read(mem / 'w_cls.mem').reshape(2, 64).T + read(mem / 'b_cls.mem', bits=32)
        return logits.reshape(1, 2)
    tokens = tokens[:6]
    weights = matrix(mem / 'w_lm.mem', 64, 512, 16)[0]
    bias = read(mem / 'b_lm.mem', bits=32)
    while len(tokens) < 11:
        x = layers(embed(tokens + [0] * (32 - len(tokens)), q, model), q, model)
        tokens.append(int(np.argmax(np.asarray(x[len(tokens) - 1]) @ weights + bias)))
    return tokens


def main(workload):
    parser = argparse.ArgumentParser(description='Print integer-model outputs for comparison with HDL; no saved outputs required.')
    parser.add_argument('--case', type=int, choices=(0, 1, 2, 3), default=0,
                        help='0: original input; 1/2/3: bundled example (unified has only option 1 per model)')
    parser.add_argument('--input', type=Path, help='exact HDL input HEX file to run')
    if workload == 'unified':
        parser.add_argument('--model', choices=('mlp', 'lenet', 'audio', 'bert', 'gpt', 'all'), default='all')
    if workload == 'sweep':
        parser.add_argument('--config', choices=(*CONFIGS, 'all'), default='all')
    args = parser.parse_args()
    if workload == 'unified' and args.case not in (0, 1):
        parser.error('Unified has five model/input options; use --model NAME --case 1')
    if args.input and workload == 'unified' and args.model == 'all':
        parser.error('--input requires a specific --model')
    if args.input and workload == 'sweep' and args.config == 'all':
        parser.error('--input requires its matching --config')
    names = list(FOLDERS)[:5] if workload == 'unified' and args.model == 'all' else [args.model] if workload == 'unified' else [workload]
    configs = CONFIGS if workload == 'sweep' and args.config == 'all' else [args.config] if workload == 'sweep' else ['p8_k8_8_8']
    for name in names:
        for config in configs:
            result = infer(name, args.case, args.input, workload == 'unified', config)
            label = name + (':' + config if name == 'sweep' else '')
            if name == 'gpt':
                print(f'{label} tokens={result} new_tokens={result[6:]}')
            else:
                for i, logits in enumerate(result):
                    print(f'{label} image={i} logits={logits.tolist()} prediction={int(np.argmax(logits))}')
