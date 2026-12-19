# NPU: one INT8 FPGA accelerator for five neural networks

A SystemVerilog accelerator that runs an MLP, two CNNs, a BERT encoder and a GPT decoder behind one interface, `unified_accelerator_top`. There is no HLS. Every engine is checked against an integer Python model of the same network.

**[Report (PDF)](report/report.pdf)** · **[Slides (PDF)](presentation/slides.pdf)** · **[RTL](system_verilog/rtl)**

## Results

| Model | Task | INT8 result | Cycles | Latency at 100 MHz | Streaming |
|---|---|---:|---:|---:|---|
| MLP | FashionMNIST | 89.75% | 29,481 | 0.29 ms | – |
| LeNet-5 | MNIST | 98.79% | 9,148 | 0.09 ms | a result every 4,176 cycles |
| DS-CNN-S | Speech Commands V1 | 91.09% | 50,161 | 0.50 ms* | a result every 22,161 cycles |
| BERT, 2 layers | SST-2 | 76.95% | 58,149 | 0.58 ms | – |
| GPT, 2 layers | TinyStories | perplexity 15.28 | 44,887 for 5 tokens | 0.45 ms | 5,519 cycles per token |

Cycle counts come from RTL simulation, not a physical board. The synthesis target is the Alveo U250 (`xcu250-figd2104-2L-e`) in Vivado 2022.1 with a 10 ns clock.

### What INT8 costs

Each model was trained once in FP32, with one fixed seed, and converted to INT8 afterwards. Both versions are scored on the same data:

| Model | FP32 | INT8 | Predictions changed |
|---|---:|---:|---:|
| MLP | 89.69% | 89.75% | 44 of 10,000 |
| LeNet-5 | 98.77% | 98.79% | 4 of 10,000 |
| DS-CNN-S | 91.34% | 91.09% | 62 of 3,209 |
| BERT | 76.03% | 76.95% | 20 of 872 |
| GPT | perplexity 14.71 | perplexity 15.28 | same next word at 87.2% of positions |

Accuracy uses the full test sets (the 872-sentence dev set for SST-2). GPT perplexity uses held-out TinyStories text. [`testing/score_accuracy.py`](testing/score_accuracy.py) reproduces every number here, and [`testing/accuracy.json`](testing/accuracy.json) holds the results. The trained checkpoints, seeds and settings are in [`checkpoints/`](checkpoints).

LeNet-5 and DS-CNN-S are measured standalone with three input slots. Inside the unified wrapper, LeNet-5 currently uses two slots and `K_PAR=5`, giving 10,324 cycles and a result every 6,112.

\* DS-CNN-S does not yet meet 100 MHz. Its estimated maximum is 84 MHz after synthesis, which gives about 0.60 ms.

What optimization changed, compared with our first working versions:

| | First version | Final | Change |
|---|---:|---:|---:|
| LeNet-5, cycles between results | 59,510 | 4,176 | 14.3× fewer |
| BERT, cycles | 97,622 | 58,149 | 1.7× fewer |
| BERT, maximum clock | 28.9 MHz | 133.6 MHz | 4.6× higher |
| **BERT, latency at that clock** | **3.38 ms** | **0.435 ms** | **7.8× lower** |
| BERT, LUTs | 187,618 | 73,334 | 61% fewer |
| GPT, cycles | 72,390 | 44,887 | 1.6× fewer |
| GPT, maximum clock | 29.3 MHz | 133.4 MHz | 4.6× higher |
| **GPT, latency at that clock** | **2.47 ms** | **0.336 ms** | **7.3× lower** |
| GPT, LUTs | 284,092 | 70,126 | 75% fewer |

Most of the latency gain comes from the faster clock. Latency here is cycles divided by each version's own maximum clock, so the final figures are lower than the 100 MHz ones in the first table. The final clocks are Vivado timing results after place and route. The first versions were never routed, so theirs are post-synthesis estimates. LUT counts are post-synthesis for both. [Full timing results](docs/benchmarks/transformers.md#current-design-t13t20).

BERT and GPT both meet 100 MHz after place and route. The full unified design has been estimated from per-module synthesis (about 563k LUTs, 33% of the U250), not placed and routed as a whole.

## Architecture

```mermaid
flowchart LR
    host["Host<br/>model_sel, 64-bit bus"] --> ctl["Demux and control"]
    ctl --> mlp["MLP<br/>3 chained layers, P=8"]
    ctl --> lenet["LeNet-5<br/>3-stage pipeline, P=8"]
    ctl --> audio["DS-CNN-S<br/>3 engines, P=8"]
    ctl --> bert["BERT<br/>1 folded encoder block, P=16"]
    ctl --> gpt["GPT<br/>1 folded decoder block, KV cache, P=16"]
    mlp & lenet & audio & bert & gpt --> out["Output mux, argmax,<br/>cycle counter, result IDs"]
```

`P` is the number of parallel output lanes. One model runs at a time, and the engines share the same building blocks for matrix multiplication, requantization, LayerNorm and softmax.

- **Arithmetic:** INT8 storage, INT32 accumulation and integer-only requantization.
- **CNNs:** line buffers, fused pooling, and pipelining across layers and images.
- **Transformers:** a hardware KV cache for GPT, a shortcut that computes only the `[CLS]` row in BERT's last layer, and an iterative softmax divider.

The [report](report/report.pdf) explains each decision and its measured effect.

## Quick start

You need [Icarus Verilog](https://steveicarus.github.io/iverilog/) 12 or newer and Python 3. Trained weights and sample inputs for all five models are in the repository, so there is nothing to train or download.

```sh
git clone https://github.com/krishjain2100/npu-accelerator.git
cd npu-accelerator

python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Simulate one workload and print its outputs (1 to 7, or all)
bash testing/scripts/run.sh correctness 2

# Print the Python reference outputs for the same inputs
bash testing/scripts/run_python.sh 2
```

| # | Workload | # | Workload |
|---|---|---|---|
| 1 | MLP | 5 | GPT |
| 2 | LeNet-5 | 6 | LeNet parallelism sweep |
| 3 | DS-CNN-S | 7 | Unified accelerator, all five models |
| 4 | BERT | | |

To have the testbench check the hardware against the Python reference bit for bit, generate the reference first. `--model` takes `mlp`, `lenet`, `audio`, `bert`, `gpt` or `sweep`, and `--output` must be a new folder outside the repository:

```sh
python3 testing/prepare_inputs.py --model lenet --output /tmp/check-lenet
bash /tmp/check-lenet/run_custom.sh
```

[testing/README.md](testing/README.md) covers Vivado setup, other inputs and using your own images, audio or text.

## Repository layout

| Path | Contents |
|---|---|
| [`submission/`](submission) | Self-contained package with RTL, weights, inputs and Python reference for each workload. Start here to run something. |
| [`system_verilog/`](system_verilog) | Development tree: RTL, unit testbenches, training and weight export, run scripts (`scripts/`) and Vivado scripts |
| [`demo/`](demo) | Waveform demos: testbenches with their run script, GTKWave layouts, explained screenshots, and the earlier BERT RTL used for the before/after comparison |
| [`checkpoints/`](checkpoints) | Trained PyTorch checkpoints the INT8 weights are exported from, with seeds, settings and file hashes |
| [`testing/`](testing) | Simulation runners, the reference generator for `submission/` and accuracy scoring |
| [`docs/`](docs) | Model guides, optimization logs and benchmarks |
| [`report/`](report), [`presentation/`](presentation) | Final report and slides with their sources |

Most `system_verilog/` flows need weight tables that are not committed. [`install_weights.py`](system_verilog/python/weight_gen/install_weights.py) exports them from `checkpoints/`, or retrain with the scripts in `system_verilog/`. Some documents there also cite raw Vivado reports under `benchmark_results/`, which are not in the repository.

## Further reading

- **Per model:** [LeNet-5](docs/models/lenet.md), [DS-CNN-S](docs/models/audio.md), [BERT](docs/models/bert.md), [GPT](docs/models/gpt.md), [unified wrapper](docs/models/unified_top.md)
- **Optimization logs:** [LeNet](docs/optimizations/lenet.md), [transformers](docs/optimizations/transformers.md), [ideas and their sources](docs/optimizations/ideas.md)
- **Baseline:** [first-version benchmarks](docs/benchmarks/baseline.md)

## Team

Built for COL861 (Hardware for AI) at IIT Delhi.

- **Arjav Jain:** MLP, matmul engine, INT8 datapath and `post_proc`, LayerNorm/softmax research and optimisations, unified top
- **Harit Mangal:** LeNet-5 and DS-CNN-S: complete RTL, architectural and performance optimisations, verification and benchmarking
- **Krish Jain:** BERT and GPT: RTL (including LayerNorm and softmax implementation), optimisations, verification and benchmarking
