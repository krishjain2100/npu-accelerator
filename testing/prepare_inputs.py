#!/usr/bin/env python3
"""Prepare custom inputs AND integer-reference goldens in a new submission copy."""
import argparse
import gzip
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import shutil
import struct
import sys
import urllib.request

sys.dont_write_bytecode = True
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
SOURCE = SCRIPT_DIR if (SCRIPT_DIR / 'common/Python/memory.py').is_file() else SCRIPT_DIR.parent / 'submission'
REPO = SOURCE.parent
PROTECTED_ROOT = REPO if (REPO / '.git').exists() else SOURCE
HAS_HISTORICAL_BERT = ((REPO / 'demo/rtl_before').is_dir()
                       and (REPO / 'demo/tb/tb_demo_bert_before.sv').is_file())
FOLDERS = ['01_MLP_FashionMNIST', '02_LeNet_MNIST', '03_DSCNN_SpeechCommands',
           '04_BERT_SST2', '05_GPT_TinyStories', '06_LeNet_PK_Sweep', '07_Unified_Accelerator']
MODELS = ['mlp', 'lenet', 'audio', 'bert', 'gpt', 'sweep']
sys.path.insert(0, str(SOURCE / 'common/Python'))
from memory import read, matrix
import lenet_model
from transformer_memory import load, embed, layers

DATASETS = {
    'fashion': ('https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/',
                'bef4ecab320f06d8554ea6380940ec79', 'bb300cfdad3c16e7a12a480ee83cd310'),
    'mnist': ('https://storage.googleapis.com/cvdf-datasets/mnist/',
              '9fb629c4189551a2d022fa330f9573f3', 'ec29112dd5afa0611ce80d1b7f02629c'),
}


def module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    obj = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(obj)
    return obj


def tokenize_bert(text, vocab):
    """Match the exported BERT tokenizer: lowercase, punctuation, CLS/SEP/UNK/PAD."""
    words = re.sub(r"([.,!?'-])", r" \1 ", text.lower()).split()[:30]
    tokens = ['[CLS]', *words, '[SEP]']
    ids = [101, *(int(vocab.get(word, vocab.get('[UNK]', 100))) % 2048 for word in words), 102]
    return tokens + ['[PAD]'] * (32 - len(tokens)), ids + [0] * (32 - len(ids))


def write(path, values, lanes=1, bits=8):
    """Rows are separately padded; lane zero occupies the least significant bits."""
    a = np.asarray(values, dtype=np.int64)
    rows = a.reshape(1, -1) if a.ndim < 2 else a.reshape(-1, a.shape[-1])
    mask = (1 << bits) - 1
    lines = []
    for row in rows:
        for start in range(0, len(row), lanes):
            word = sum((int(v) & mask) << (bits * j) for j, v in enumerate(row[start:start + lanes]))
            lines.append(f'{word:0{lanes * bits // 4}x}')
    path.write_text('\n'.join(lines) + '\n')


def download(dest):
    from PIL import Image
    for name, (base, image_md5, label_md5) in DATASETS.items():
        folder = dest / name
        folder.mkdir(parents=True, exist_ok=True)
        files = []
        for filename, checksum in [('t10k-images-idx3-ubyte.gz', image_md5),
                                   ('t10k-labels-idx1-ubyte.gz', label_md5)]:
            path = folder / filename
            if not path.exists():
                print(f'Downloading {base + filename}', flush=True)
                with urllib.request.urlopen(base + filename, timeout=120) as response:
                    data = response.read()
                if hashlib.md5(data).hexdigest() != checksum:
                    raise ValueError(f'Checksum mismatch: {filename}')
                path.write_bytes(data)
            if hashlib.md5(path.read_bytes()).hexdigest() != checksum:
                raise ValueError(f'Invalid cached dataset: {path}')
            files.append(gzip.decompress(path.read_bytes()))
        if struct.unpack('>IIII', files[0][:16]) != (2051, 10000, 28, 28):
            raise ValueError('Unexpected image IDX header')
        if struct.unpack('>II', files[1][:8]) != (2049, 10000):
            raise ValueError('Unexpected label IDX header')
        images = np.frombuffer(files[0], np.uint8, offset=16).reshape(10000, 28, 28)
        labels = np.frombuffer(files[1], np.uint8, offset=8)
        for i in range(3):
            path = folder / f'test_{i}_label_{labels[i]}.png'
            Image.fromarray(images[i]).save(path)
            print(path)


def image_input(args):
    from PIL import Image
    dataset = 'fashion' if args.model == 'mlp' else 'mnist'
    label = args.label
    if args.image:
        path = args.image
    else:
        paths = list((args.inputs / dataset).glob(f'test_{args.case - 1}_label_*.png'))
        if not paths:
            folder = FOLDERS[0] if args.model == 'mlp' else FOLDERS[1]
            paths = list((SOURCE / folder / 'Miscellaneous/inputs').glob(f'test_{args.case - 1}_label_*.png'))
        if len(paths) != 1:
            raise ValueError('Expected one example PNG; supply --image or use --download to obtain it')
        path = paths[0]
        label = int(path.stem.split('_')[-1])
    with Image.open(path) as im:
        pixels = np.asarray(im.convert('L').resize((28, 28), Image.Resampling.LANCZOS), dtype=np.int64)
    if args.invert:
        pixels = 255 - pixels
    print(f'Input: {path}; dataset label: {label if label is not None else "unknown"}')
    if args.model == 'mlp':
        x = ((pixels * 127 + 127) // 255).reshape(784)
    else:
        x = np.pad((pixels * 15 + 127) // 255, 2).reshape(32, 32, 1)
    return x, 255 if label is None else label


def mlp(mem, x, unified):
    model = module(SOURCE / FOLDERS[0] / 'Python/model.py', 'mlp_model')
    p = 8 if unified else 16
    dims = [(784, 256), (256, 128), (128, 10)]
    weights = [matrix(mem / (f'l{i}_weights.hex' if unified else f'l{i}_w_p16.hex'), k, n, p)[0]
               for i, (k, n) in enumerate(dims)]
    biases = [read(mem / (f'l{i}_bias.hex' if unified else f'l{i}_b_p16.hex'), p, 32)[:n]
              for i, (_, n) in enumerate(dims)]
    return model.forward(x, weights, biases, model.QUANT)


def lenet(mem, x, p=8, factors=(5, 8, 3)):
    lenet_model.ROM = mem
    lenet_model.P = p
    lenet_model.FACTORS = dict(zip(('c1', 'c2', 'c3'), factors))
    return lenet_model.forward(x)


def prepare(args, root):
    index = MODELS.index(args.model)
    folder = root / FOLDERS[index]
    unified = root / FOLDERS[6] / 'HDL/mem'
    pred = None
    if args.model in ('mlp', 'lenet'):
        x, label = image_input(args)
        if args.model == 'mlp':
            mem = unified / 'mlp_p8' if args.unified else folder / 'HDL/mem/p16'
            h1, h2, logits = mlp(mem, x, args.unified)
            pred = int(np.argmax(logits))
            if args.unified:
                write(mem / 'test_img.hex', x, 8)
                write(mem / 'expected_logits.hex', logits, bits=32)
            else:
                for name, value, bits in [('img', x, 8), ('h1', h1, 8), ('h2', h2, 8),
                                          ('logits', logits, 32), ('pred', [pred], 8), ('label', [label], 8)]:
                    write(mem / f'net_{name}.hex', np.tile(value, (4, 1)), bits=bits)
        else:
            mem = unified / 'lenet_p8_k5' if args.unified else folder / 'HDL/mem/p8_k5_8_3'
            outputs = lenet(mem, x, factors=(5, 5, 5) if args.unified else (5, 8, 3))
            logits = outputs[-1]
            pred = int(np.argmax(logits))
            if args.unified:
                write(mem / 'tb_lenet_input.hex', x.flatten(), 8)
                write(mem / 'tb_lenet_expected_logits.hex', logits, 8, 32)
            else:
                original = SOURCE / 'inputs/lenet/case_1.hex'
                original_images = read(original, 8).reshape(4, 32, 32, 1)
                original_preds = [7, 2, 1, 0]
                fixed_ids = ([(original_preds.index(pred) + offset) % 4 for offset in (1, 2, 3)]
                             if pred in original_preds else [0, 1, 2])
                fixed = original_images[fixed_ids]
                batch = [x, *fixed]
                batch_outputs = [outputs, *(lenet(mem, image) for image in fixed)]
                write(mem / 'lenet_input.hex', np.array(batch).reshape(4, -1), 8)
                for stage, (name, lanes, bits) in enumerate(zip(('pool1', 'pool2', 'c3', 'fc1', 'logits'),
                                                                (6, 8, 1, 1, 1), (8, 8, 8, 8, 32))):
                    write(mem / f'lenet_{name}.hex', np.stack([o[stage] for o in batch_outputs]), lanes, bits)
                write(mem / 'lenet_pred.hex', [np.argmax(o[-1]) for o in batch_outputs])
                write(mem / 'lenet_label.hex', [label, *(original_preds[i] for i in fixed_ids)])
                print('Batch: selected first image, followed by three different predictions')
        print('Reference logits:', logits.tolist(), 'prediction:', pred)
    elif args.model == 'audio':
        import torch
        torch.set_num_threads(1)
        model = module(folder / 'Python/model.py', 'audio_model')
        preprocess = module(folder / 'Python/preprocess_audio.py', 'audio_preprocess').preprocess
        case3_samples = [model.SAMPLES[1],
                         'Miscellaneous/clips/right/7192fddc_nohash_1.wav',
                         'Miscellaneous/clips/stop/b83c1acf_nohash_2.wav',
                         'Miscellaneous/clips/go/7192fddc_nohash_1.wav']
        wav = args.wav or SOURCE / FOLDERS[2] / (
            case3_samples[0] if args.case == 3 else model.SAMPLES[args.case - 1])
        x = preprocess(wav)
        mem = unified / 'audio_p8' if args.unified else folder / 'HDL/mem/p8'
        weights = {'shifts': np.array(model.SHIFTS)}
        for i in range(9):
            shape = (64, 1, 10, 4) if i == 0 else (64, 1, 3, 3) if i % 2 else (64, 64, 1, 1)
            weights[f'w{i}'] = read(mem / f'audio_w{i}.hex').reshape(shape)
            weights[f'b{i}'] = read(mem / f'audio_b{i}.hex', bits=32)
        weights['wf'] = read(mem / 'audio_wf.hex').reshape(12, 64)
        weights['bf'] = read(mem / 'audio_bf.hex', bits=32)
        if args.unified:
            batch = [x]
            sample_paths = None
        elif args.wav:
            original = SOURCE / 'inputs/audio/case_1.hex'
            clips = read(original, 8).reshape(4, 496)[:, :490].reshape(4, 49, 10)
            first_output = model.integer_reference(x, weights)
            original_preds = [0, 1, 6, 7]
            fixed_ids = [i for i, value in enumerate(original_preds)
                         if value != int(np.argmax(first_output[-1]))][:3]
            batch = [x, *(clips[i] for i in fixed_ids)]
            sample_paths = ['Miscellaneous/custom.wav', *(model.SAMPLES[i] for i in fixed_ids)]
            shutil.copyfile(wav, folder / 'Miscellaneous/custom.wav')
        elif args.case == 3:
            original = SOURCE / 'inputs/audio/case_3.hex'
            batch = list(read(original, 8).reshape(4, 496)[:, :490].reshape(4, 49, 10))
            sample_paths = case3_samples
        else:
            original = SOURCE / 'inputs/audio/case_1.hex'
            clips = read(original, 8).reshape(4, 496)[:, :490].reshape(4, 49, 10)
            order = ([3, 2, 1, 0] if args.case == 2 else
                     [(args.case - 1 + offset) % 4 for offset in range(4)])
            batch = [clips[i] for i in order]
            sample_paths = [model.SAMPLES[i] for i in order]
        outputs = ([first_output, *(model.integer_reference(sample, weights) for sample in batch[1:])]
                   if args.wav and not args.unified else
                   [model.integer_reference(sample, weights) for sample in batch])
        write(mem / 'audio_input.hex', np.stack(batch).reshape(len(batch), -1), 8)
        write(mem / 'audio_expected.hex', np.stack([o[-1] for o in outputs]), 8, 32)
        if not args.unified:
            write(mem / 'audio_final_feature.hex', np.stack([o[0][-1] for o in outputs]), 8)
            write(mem / 'audio_gap.hex', np.stack([o[1] for o in outputs]), 8)
            path = folder / 'Python/model.py'
            path.write_text(re.sub(r'^SAMPLES = .*$', f'SAMPLES = {sample_paths!r}',
                                   path.read_text(), flags=re.M))
        logits = outputs[0][-1]
        print('Audio batch:', sample_paths or [str(wav)],
              'predictions:', [int(np.argmax(o[-1])) for o in outputs])
    elif args.model in ('bert', 'gpt'):
        mem = folder / 'HDL/mem/p16'
        model = module(folder / 'Python/model.py', args.model + '_model')
        q = load(mem, 2048 if args.model == 'bert' else 512)
        if args.model == 'bert':
            text_file = args.text_file or folder / f'Miscellaneous/inputs/case_{args.case}.txt'
            text = args.text if args.text is not None else text_file.read_text(encoding='utf-8').strip()
            if not text.strip():
                raise ValueError('BERT input text must not be empty')
            vocab = json.loads((SOURCE / FOLDERS[3] / 'Miscellaneous/vocab.json').read_text())
            words, tokens = tokenize_bert(text, vocab)
            print('Text:', text, 'unknown tokens:', [w for w, t in zip(words, tokens) if t == 100])
            cls = layers(embed(tokens, q, model), q, model, bert=True)[0]
            logits = np.asarray(cls) @ read(mem / 'w_cls.mem').reshape(2, 64).T + read(mem / 'b_cls.mem', bits=32)
            # BERT's standalone port is 11 bits: three hex digits avoid Icarus
            # excess-width warnings; the unified 16-bit loader accepts these too.
            write(mem / 'input_tokens.mem', tokens, bits=12)
            write(mem / 'expected_cls_vec.mem', cls)
            write(mem / 'expected_logits.mem', logits, bits=32)
            print('Reference logits:', logits.tolist(), 'class:', int(np.argmax(logits)))
        else:
            token_file = args.tokens_file or folder / f'Miscellaneous/inputs/case_{args.case}_tokens.txt'
            token_text = args.tokens if args.tokens is not None else token_file.read_text(encoding='utf-8')
            tokens = [int(t) for t in re.split(r'[,\s]+', token_text.strip()) if t]
            if len(tokens) != 6 or not all(0 <= t < 512 for t in tokens):
                raise ValueError('GPT needs exactly six token IDs in [0,511]')
            write(mem / 'prompt_tokens.mem', tokens + [0] * 26, bits=16)
            w = matrix(mem / 'w_lm.mem', 64, 512, 16)[0]
            b = read(mem / 'b_lm.mem', bits=32)
            logits = []
            while len(tokens) < 11:
                x = layers(embed(tokens + [0] * (32 - len(tokens)), q, model), q, model)
                logits.append(np.asarray(x[len(tokens) - 1]) @ w + b)
                tokens.append(int(np.argmax(logits[-1])))
            write(mem / 'expected_tokens.mem', tokens + [0] * 21, bits=16)
            write(mem / 'expected_logits.mem', np.stack(logits), bits=32)
            print('Reference prompt + five new tokens:', tokens)
    else:
        for p, a, b, c in [(4, 8, 8, 8), (8, 8, 8, 8), (16, 8, 8, 8), (8, 5, 8, 3), (8, 5, 8, 2)]:
            mem = folder / f'HDL/mem/p{p}_k{a}_{b}_{c}'
            source = SOURCE / f'inputs/sweep/case_{args.case}_p{p}.hex'
            batch = read(source, p).reshape(4, 32, 32, 1)
            outputs = [lenet(mem, x, p, (a, b, c)) for x in batch]
            write(mem / 'tb_stream_input.hex', batch.reshape(4, -1), p)
            for stage, name, channels in [(0, 'pool1', 6), (1, 'pool2', 16)]:
                groups = (channels + p - 1) // p
                lanes = (channels + groups - 1) // groups
                write(mem / f'tb_stream_{name}.hex', np.stack([o[stage] for o in outputs]), lanes)
            write(mem / 'tb_stream_logits.hex', np.stack([o[-1] for o in outputs]), p, 32)
            print(mem.name, 'predictions:', [int(np.argmax(o[-1])) for o in outputs])

    if args.unified:
        # Keep all-logit/all-token assertions; replace old input-specific spot checks.
        for path in (root / FOLDERS[6] / 'HDL/tb').glob('*/*.sv'):
            s = path.read_text()
            if args.model == 'mlp':
                s = s.replace('pred_class !== 9', f'pred_class !== {pred}').replace('Expected class 9,', f'Expected class {pred},')
            s = s.replace(' || gen_token_ids[6] !== 9 || gen_token_ids[7] !== 40 || gen_token_ids[8] !== 53', '')
            path.write_text(s)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--download', action='store_true', help='download test IDX files and save three PNGs per dataset')
    ap.add_argument('--inputs', type=Path, default=Path('/tmp/accelerator-inputs'))
    ap.add_argument('--model', choices=MODELS)
    ap.add_argument('--case', type=int, choices=(1, 2, 3), default=1)
    ap.add_argument('--output', type=Path, help='new directory outside the source package/repository')
    ap.add_argument('--unified', action='store_true')
    ap.add_argument('--image', type=Path)
    ap.add_argument('--label', type=int, choices=range(10))
    ap.add_argument('--invert', action='store_true')
    ap.add_argument('--wav', type=Path)
    bert_input = ap.add_mutually_exclusive_group()
    bert_input.add_argument('--text')
    bert_input.add_argument('--text-file', type=Path, help='UTF-8 BERT sentence file')
    gpt_input = ap.add_mutually_exclusive_group()
    gpt_input.add_argument('--tokens', help='six comma-separated decimal GPT token IDs')
    gpt_input.add_argument('--tokens-file', type=Path, help='six decimal GPT IDs separated by commas or whitespace')
    variants = ['default', 'bert-no-cls', 'gpt-no-kv']
    if HAS_HISTORICAL_BERT:
        variants.append('bert-before')
    ap.add_argument('--variant', choices=variants, default='default')
    args = ap.parse_args()
    if args.download:
        download(args.inputs)
        return
    if not args.model or not args.output:
        ap.error('--model and --output are required unless --download is used')
    if args.unified and (args.model == 'sweep' or args.variant != 'default'):
        ap.error('--unified supports mlp/lenet/audio/bert/gpt with the default variant')
    if args.variant != 'default' and not args.variant.startswith(args.model + '-'):
        ap.error('--variant must match --model')
    for option, supported in [('image', ('mlp', 'lenet')), ('wav', ('audio',)),
                              ('text', ('bert',)), ('text_file', ('bert',)),
                              ('tokens', ('gpt',)), ('tokens_file', ('gpt',))]:
        if getattr(args, option) and args.model not in supported:
            ap.error(f'--{option.replace("_", "-")} is not used by {args.model}')
    root = args.output.resolve()
    if root == PROTECTED_ROOT or PROTECTED_ROOT in root.parents or root.exists():
        ap.error(f'--output must be a NEW directory outside {PROTECTED_ROOT}; existing data is never overwritten')
    shutil.copytree(SOURCE, root, ignore=shutil.ignore_patterns('results', '__pycache__', '*.pyc', '*.fst', '*.vcd'))
    prepare(args, root)
    # The submitted GUI benches expose only the three (or five unified) choices.
    # A temporary validation copy instead reads the generated input in HDL/mem.
    generated_input = {
        'mlp': '{INPUT_DIR, "/net_img.hex"}',
        'lenet': '{ROM, "/lenet_input.hex"}',
        'audio': '{ROM_DIR, "/audio_input.hex"}',
        'bert': '{MEM_DIR, "/input_tokens.mem"}',
        'gpt': '{MEM_DIR, "/prompt_tokens.mem"}',
        'sweep': '{ROM_DIR, "/tb_stream_input.hex"}',
    }
    bench_folder = root / FOLDERS[6 if args.unified else MODELS.index(args.model)] / 'HDL/tb'
    for path in bench_folder.glob('*/*.sv'):
        s = path.read_text()
        lines = s.splitlines(keepends=True)
        active = [i for i, line in enumerate(lines)
                  if re.match(r'^\s*parameter INPUT_FILE\s*=', line)]
        if len(active) != 1:
            raise ValueError(f'Expected one active INPUT_FILE in {path}')
        i = active[0]
        terminator = ',' if lines[i].rstrip().endswith(',') else ';'
        value = '""' if args.unified else generated_input[args.model]
        lines[i] = f'    parameter INPUT_FILE = {value}{terminator}\n'
        path.write_text(''.join(lines))
    if args.variant == 'bert-no-cls':
        path = root / FOLDERS[3] / 'HDL/rtl/bert_encoder_top.sv'
        s = path.read_text()
        if s.count("enc_is_last_layer <= 1'b1;") != 1:
            raise ValueError('Cannot identify BERT CLS optimisation assignment')
        path.write_text(s.replace("enc_is_last_layer <= 1'b1;", "enc_is_last_layer <= 1'b0;"))
    extra = (f'+MODEL={args.model}' if args.unified else '+kv=0' if args.variant == 'gpt-no-kv'
             else '+cls_off' if args.variant == 'bert-no-cls' else '')
    runner = root / 'run.sh'
    # CLI runners stay in testing/, not in the GUI submission. A generated
    # temporary test copy gets its own runner for optional local validation.
    s = (REPO / 'testing/scripts/run.sh').read_text()
    s = s.replace('cd "${SUBMISSION_ROOT:-$(dirname "$0")/../../submission}"',
                  'cd "$(dirname "$0")"')
    marker = '"${wave[@]}" >'
    if s.count(marker) != 1:
        raise ValueError('Cannot identify simulation invocation')
    s = s.replace(marker, f'"${{wave[@]}}" {extra} >')
    if args.variant == 'bert-before':
        # The historical top has different hierarchy/state codes: use its own bench,
        # adding the same independent CLS/logit assertions as the current bench.
        shutil.copytree(REPO / 'demo/rtl_before', root / 'historical_bert')
        tb = (REPO / 'demo/tb/tb_demo_bert_before.sv').read_text()
        tb = tb.replace('module tb_demo_bert_before #(\n',
                        'module tb_demo_bert_before #(\n    parameter ROOT = ".",\n    parameter REFERENCE_ROOT = "",\n')
        tb = tb.replace('= `BERT_MEM_DIR', '= "04_BERT_SST2/HDL/mem/p16"')
        checks = '''begin
            logic signed [7:0] golden_cls [0:D_MODEL-1];
            logic signed [31:0] golden_logits [0:1];
            $readmemh({MEM_DIR,"/expected_cls_vec.mem"}, golden_cls);
            $readmemh({MEM_DIR,"/expected_logits.mem"}, golden_logits);
            for (int i=0;i<D_MODEL;i++)
                if ($signed(dut.cls_vec[i]) !== golden_cls[i]) $fatal(1,"CLS mismatch at %0d",i);
            if (logit_neg !== golden_logits[0] || logit_pos !== golden_logits[1]
                || prediction !== (golden_logits[1] > golden_logits[0])) $fatal(1,"BERT output mismatch");
            $display("PASS: FULL BERT historical RTL matches Python");
        end
        $display("HDL_OUTPUT_READY: external references checked");
        $finish;'''
        tb = tb.replace('$finish;', checks)
        for mode, top in [('correctness', 'tb_correctness_4'), ('demo', 'tb_bert_encoder_top')]:
            (root / FOLDERS[3] / f'HDL/tb/{mode}/{top}.sv').write_text(tb.replace('tb_demo_bert_before', top))
        s = s.replace('sources=(common/HDL/rtl/*.sv [0-9][0-9]_*/HDL/rtl/*.sv)',
                      'sources=(historical_bert/rtl/*.sv)')
        s = s.replace('-I common/HDL/include', '-I historical_bert/include')
    runner.write_text(s)
    number = 7 if args.unified else MODELS.index(args.model) + 1
    (root / 'run_custom.sh').write_text('#!/usr/bin/env bash\nset -euo pipefail\ncd "$(dirname "$0")"\n'
                                      f'{f"MODEL={args.model} " if args.unified else ""}REFERENCES="$PWD" bash run.sh "${{1:-correctness}}" {number}\n')
    print(f'Prepared {root}\nRun: bash {root}/run_custom.sh')


if __name__ == '__main__':
    main()
