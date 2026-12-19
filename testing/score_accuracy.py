#!/usr/bin/env python3
"""Score every released model in FP32 and INT8 on the same data.

INT8 results come from the integer reference models in submission/, which the RTL matches
bit for bit, reading the weight files in submission/. The other side of each comparison is
the FP32 checkpoint in checkpoints/ that those weight files were converted from after training:

  mlp, lenet, audio, bert
              accuracy on the full evaluation set and how many predictions changed
  gpt         perplexity on held-out TinyStories and next-token agreement.
              The hardware never outputs <pad>, <unk> or <bos> (their INT8 biases are
              -200000), so both models are scored with these three blocked, on the
              positions whose next word is in the vocabulary

Test data is downloaded on the first run. DS-CNN-S needs the 1.5 GB Speech Commands V1
archive; use --models to leave it out.
"""
import argparse
import functools
import gzip
import hashlib
import io
import json
from multiprocessing import Pool
import os
from pathlib import Path
import re
import subprocess
import sys
import urllib.request
import wave
import zipfile

import numpy as np
import torch

import batched_reference
import prepare_inputs as ref

WEIGHT_GEN = ref.REPO / 'system_verilog/python/weight_gen'
CKPT = ref.REPO / 'checkpoints'
sys.path.insert(0, str(WEIGHT_GEN))

SST2_URL = 'https://dl.fbaipublicfiles.com/glue/data/SST-2.zip'
STORIES_URL = 'https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStories-valid.txt'
STORIES_TRAINED = 1_999_438  # the first bytes of this file are GPT's training text
MODELS = ('mlp', 'lenet', 'audio', 'bert', 'gpt')
UNIFIED = ref.SOURCE / ref.FOLDERS[6] / 'HDL/mem'
MEM = {
    'mlp': ref.SOURCE / ref.FOLDERS[0] / 'HDL/mem/p16',
    'lenet': ref.SOURCE / ref.FOLDERS[1] / 'HDL/mem/p8_k5_8_3',
    'audio': ref.SOURCE / ref.FOLDERS[2] / 'HDL/mem/p8',
    'bert': ref.SOURCE / ref.FOLDERS[3] / 'HDL/mem/p16',
    'gpt': ref.SOURCE / ref.FOLDERS[4] / 'HDL/mem/p16',
}
KEYWORDS = ['yes', 'no', 'up', 'down', 'left', 'right', 'on', 'off', 'stop', 'go']


def checkpoint(model, name):
    model.load_state_dict(torch.load(CKPT / name, map_location='cpu', weights_only=True))
    return model.eval()


@torch.no_grad()
def batched_argmax(model, inputs, size=256):
    outputs = []
    for i in range(0, len(inputs), size):
        out = model(inputs[i:i + size])
        outputs.append((out[0] if isinstance(out, tuple) else out).argmax(1).numpy())
    return np.concatenate(outputs)


def parallel(function, items, workers):
    size = -(-len(items) // (workers * 4))
    chunks = [items[i:i + size] for i in range(0, len(items), size)]
    with Pool(workers) as pool:
        return np.concatenate(pool.map(function, chunks, chunksize=1))


# Datasets

def idx_test_set(folder):
    images = gzip.decompress((folder / 't10k-images-idx3-ubyte.gz').read_bytes())
    labels = gzip.decompress((folder / 't10k-labels-idx1-ubyte.gz').read_bytes())
    return (np.frombuffer(images, np.uint8, offset=16).reshape(-1, 28, 28).astype(np.int64),
            np.frombuffer(labels, np.uint8, offset=8).astype(np.int64))


def fetch(url):
    print(f'Downloading {url}', flush=True)
    with urllib.request.urlopen(url, timeout=120) as response:
        return response.read()


def sst2_dev(data):
    path = data / 'SST-2/dev.tsv'
    if not path.exists():
        archive = zipfile.ZipFile(io.BytesIO(fetch(SST2_URL)))
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(archive.read('SST-2/dev.tsv'))
    rows = [line.strip().split('\t') for line in path.read_text(encoding='utf-8').splitlines()[1:]]
    return [row[0] for row in rows], np.array([int(row[1]) for row in rows])


def speech_test_set(data):
    """Return (clip, label, sampled) rows; clip is a path or (noise path, start, gain).

    Same 12-class test split as train_audio_weights.py: every keyword test clip, plus
    "unknown" and "silence" clips at 1/8 of that number each. The unknown clips left out
    of the split are returned with sampled=False.
    """
    root = data / 'speech_commands_v0.01'
    if not (root / 'testing_list.txt').exists():
        subprocess.run([sys.executable, ref.REPO / 'system_verilog/preProcess/fetch_speech_commands.py',
                        '--archive', data / 'speech_commands_v0.01.tar.gz', '--output', root], check=True)
    names = sorted((root / 'testing_list.txt').read_text().split())
    known = [(str(root / n), KEYWORDS.index(n.split('/')[0]), True)
             for n in names if n.split('/')[0] in KEYWORDS]
    unknown = sorted((n for n in names if n.split('/')[0] not in KEYWORDS),
                     key=lambda n: hashlib.sha256(n.encode()).digest())
    count = round(len(known) / 8)
    noises = []
    for path in sorted((root / '_background_noise_').glob('*.wav')):
        with wave.open(str(path), 'rb') as f:
            if (f.getnchannels(), f.getsampwidth(), f.getframerate()) == (1, 2, 16000):
                noises.append((str(path), f.getnframes()))
    rng = np.random.default_rng(2028)
    silence = []
    for _ in range(count):
        path, frames = noises[int(rng.integers(len(noises)))]
        low, high = int((frames - 16000) * 0.9), frames - 16000
        start = int(rng.integers(max(0, low), max(1, high)))
        silence.append(((path, start, float(rng.uniform(.05, .5))), 11, True))
    return known + [(str(root / n), 10, i < count) for i, n in enumerate(unknown)] + silence


def story_windows(data, count):
    """The first COUNT non-overlapping 33-token windows after GPT's training text."""
    import train_tinystories as gpt
    path = data / 'tinystories/TinyStories-valid.txt'
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(fetch(STORIES_URL))
    raw = path.read_bytes()
    tokenizer = gpt.TinyStoriesTokenizer()
    tokenizer.build_vocab(raw[:STORIES_TRAINED].decode('utf-8'))
    held_out = raw[STORIES_TRAINED:].decode('utf-8', errors='ignore')
    held_out = held_out[held_out.index('<|endoftext|>'):]  # drop the story cut in two
    tokens = tokenizer.encode(held_out[:count * 33 * 12])
    if len(tokens) < count * 33:
        raise ValueError('not enough held-out text')
    return np.array(tokens[:count * 33]).reshape(count, 33)


# INT8 predictions

def predict_lenet(images):
    ref.lenet_model.layer = functools.lru_cache(None)(ref.lenet_model.layer)  # read each ROM once
    x = np.pad((images * 15 + 127) // 255, ((0, 0), (2, 2), (2, 2)))[..., None]
    return [int(np.argmax(ref.lenet(MEM['lenet'], image)[-1])) for image in x]


def audio_module(name):
    return ref.module(ref.SOURCE / ref.FOLDERS[2] / f'Python/{name}.py', f'audio_{name}')


def audio_features(clips):
    pre = audio_module('preprocess_audio')
    features = []
    for clip in clips:
        if isinstance(clip, str):
            features.append(pre.preprocess(clip))
        else:
            path, start, gain = clip
            with wave.open(path, 'rb') as f:
                f.setpos(start)
                noise = np.frombuffer(f.readframes(16000), '<i2').astype(np.float32) / 32768
            features.append(pre.quantize_mfcc(pre.mfcc_from_samples(noise * gain)))
    return np.array(features)


def predict_audio(features):
    torch.set_num_threads(1)
    model, mem = audio_module('model'), MEM['audio']
    weights = {'shifts': np.array(model.SHIFTS), 'wf': ref.read(mem / 'audio_wf.hex').reshape(12, 64),
               'bf': ref.read(mem / 'audio_bf.hex', bits=32)}
    for i in range(9):
        shape = (64, 1, 10, 4) if i == 0 else (64, 1, 3, 3) if i % 2 else (64, 64, 1, 1)
        weights[f'w{i}'] = ref.read(mem / f'audio_w{i}.hex').reshape(shape)
        weights[f'b{i}'] = ref.read(mem / f'audio_b{i}.hex', bits=32)
    return [int(np.argmax(model.integer_reference(x, weights)[-1])) for x in features]


def transformer(name, tokens):
    """Final hidden states from the batched integer model, checked on four inputs first."""
    folder = ref.SOURCE / ref.FOLDERS[3 if name == 'bert' else 4]
    model = ref.module(folder / 'Python/model.py', name + '_model')
    tables = ref.load(MEM[name], 2048 if name == 'bert' else 512)
    bert = name == 'bert'
    sample = batched_reference.forward(tokens[:4], tables, model, bert)
    for row, hidden in zip(tokens[:4].tolist(), sample):
        if ref.layers(ref.embed(row, tables, model), tables, model, bert=bert) != hidden.tolist():
            raise ValueError(f'{name}: batched and plain integer models disagree')
    return np.concatenate([batched_reference.forward(tokens[i:i + 256], tables, model, bert)
                           for i in range(0, len(tokens), 256)])


# One function per model

def confusion(rows, columns, classes):
    matrix = np.zeros((classes, classes), int)
    np.add.at(matrix, (rows, columns), 1)
    return matrix.tolist()


def accuracy(predictions, labels):
    correct = int((predictions == labels).sum())
    return {'correct': correct, 'accuracy': round(correct / len(labels), 4)}


def compare(dataset, labels, fp32, int8):
    classes = int(labels.max()) + 1
    result = {'dataset': dataset, 'total': len(labels), 'fp32': accuracy(fp32, labels),
              'int8': accuracy(int8, labels), 'predictions_changed': int((fp32 != int8).sum())}
    matrices = {'fp32': confusion(labels, fp32, classes), 'int8': confusion(labels, int8, classes),
                'fp32_vs_int8': confusion(fp32, int8, classes)}
    return result, matrices


def score_mlp(args):
    import export_mlp_tables as mlp
    ref.download(args.data)
    images, labels = idx_test_set(args.data / 'fashion')
    q = mlp.quantize_input(torch.from_numpy(images))
    fp32 = batched_argmax(checkpoint(mlp.MLP(), 'mlp_fp32.pt'), mlp.input_to_float(q))
    logits = ref.mlp(MEM['mlp'], q.numpy(), False)[-1]
    if not np.array_equal(logits, ref.mlp(UNIFIED / 'mlp_p8', q.numpy(), True)[-1]):
        raise ValueError('unified MLP weights differ from the standalone ones')
    return compare('FashionMNIST test', labels, fp32, logits.argmax(1))


def score_lenet(args):
    import train_lenet
    ref.download(args.data)
    images, labels = idx_test_set(args.data / 'mnist')
    u8 = torch.from_numpy(images.astype(np.uint8))
    fp32 = batched_argmax(checkpoint(train_lenet.LeNet(), 'lenet_float.pt'), u8)
    int8 = parallel(predict_lenet, images, args.workers)
    sample = np.pad((images[0] * 15 + 127) // 255, 2)[..., None]
    if not np.array_equal(ref.lenet(MEM['lenet'], sample)[-1],
                          ref.lenet(UNIFIED / 'lenet_p8_k5', sample, factors=(5, 5, 5))[-1]):
        raise ValueError('unified LeNet weights differ from the standalone ones')
    return compare('MNIST test', labels, fp32, int8)


def score_audio(args):
    import train_audio_weights
    rows = speech_test_set(args.data)
    features = parallel(audio_features, [row[0] for row in rows], args.workers)
    labels, sampled = np.array([row[1] for row in rows]), np.array([row[2] for row in rows])
    fp32 = batched_argmax(checkpoint(train_audio_weights.DSCNNS(), 'dscnn_s.pt'), torch.from_numpy(features))
    int8 = parallel(predict_audio, features, args.workers)
    result, matrices = compare('Speech Commands V1 test, 12 classes', labels[sampled], fp32[sampled],
                               int8[sampled])
    groups = [('keywords', labels < 10), ('unknown_sampled', (labels == 10) & sampled),
              ('unknown_all', labels == 10), ('silence', labels == 11)]
    result['int8_breakdown'] = {name: {'correct': int((int8 == labels)[mask].sum()), 'total': int(mask.sum())}
                                for name, mask in groups}
    return result, matrices


def score_bert(args):
    import train_bert as bert
    texts, labels = sst2_dev(args.data)
    vocab = json.loads((ref.SOURCE / ref.FOLDERS[3] / 'Miscellaneous/vocab.json').read_text())
    tokens = np.array([ref.tokenize_bert(text, vocab)[1] for text in texts])
    fp32 = batched_argmax(checkpoint(bert.HardwareAlignedTransformer(), 'bert_fp32.pt'), torch.from_numpy(tokens))
    weights = ref.read(MEM['bert'] / 'w_cls.mem').reshape(2, 64).T
    logits = transformer('bert', tokens)[:, 0] @ weights + ref.read(MEM['bert'] / 'b_cls.mem', bits=32)
    return compare('SST-2 dev', labels, fp32, (logits[:, 1] > logits[:, 0]).astype(int))


def score_gpt(args):
    import train_tinystories as gpt
    windows = story_windows(args.data, args.gpt_windows)
    tokens, targets = windows[:, :-1], torch.from_numpy(windows[:, 1:].reshape(-1))
    model = checkpoint(gpt.TinyStoriesGPT(), 'gpt_fp32.pt')
    with torch.no_grad():
        fp32 = torch.cat([model(torch.from_numpy(tokens[i:i + 256])) for i in range(0, len(tokens), 256)])
    weights = ref.matrix(MEM['gpt'] / 'w_lm.mem', 64, 512, 16)[0]
    logits = transformer('gpt', tokens) @ weights + ref.read(MEM['gpt'] / 'b_lm.mem', bits=32)
    # Integer logits are activation scale 16 times weight scale 32 larger than real ones.
    int8 = torch.from_numpy(logits) / 512.0
    blocked = [gpt.PAD_ID, gpt.UNK_ID, gpt.BOS_ID]
    scored = ~torch.isin(targets, torch.tensor(blocked))
    result = {'dataset': 'TinyStories validation text after the training subset',
              'windows': len(windows), 'positions': len(targets), 'scored_positions': int(scored.sum())}
    choices = []
    for name, values in (('fp32', fp32), ('int8', int8)):
        values = values.reshape(-1, 512).double()
        values[:, blocked] = -torch.inf
        loss = torch.nn.functional.cross_entropy(values[scored], targets[scored])
        result[name] = {'perplexity': round(float(loss.exp()), 3)}
        choices.append(values.argmax(1)[scored])
    same = int((choices[0] == choices[1]).sum())
    result['next_token_agreement'] = {'same': same, 'share': round(same / int(scored.sum()), 4)}
    return result, None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data', type=Path, default=Path('/tmp/accelerator-inputs'), help='dataset folder')
    ap.add_argument('--models', nargs='+', choices=MODELS, default=MODELS)
    ap.add_argument('--gpt-windows', type=int, default=10000)
    ap.add_argument('--workers', type=int, default=min(8, os.cpu_count() or 1))
    ap.add_argument('--json', type=Path, help='also write the results to this file; models not scored keep their entries')
    ap.add_argument('--confusion', type=Path, help='also write the confusion matrices to this file')
    args = ap.parse_args()
    results, matrices = {}, {}
    for name in MODELS:
        if name in args.models:
            results[name], matrix = globals()[f'score_{name}'](args)
            if matrix:
                matrices[name] = matrix
            print(name, json.dumps(results[name]), flush=True)
    for path, new in ((args.json, results), (args.confusion, matrices)):
        if path:
            old = json.loads(path.read_text()) if path.exists() else {}
            merged = {name: new.get(name, old.get(name)) for name in MODELS if name in new or name in old}
            text = json.dumps(merged, indent=2)
            # keep each confusion-matrix row on one line
            text = re.sub(r'\[[\d,\s]+\]', lambda row: '[' + ', '.join(re.findall(r'\d+', row[0])) + ']', text)
            path.write_text(text + '\n')


if __name__ == '__main__':
    main()
