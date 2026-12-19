# Documentation

Start with the [report](../report/report.pdf) for the full picture. These files hold the details.

| Folder | File | Contents |
|---|---|---|
| `models/` | [lenet.md](models/lenet.md) | LeNet-5 streaming pipeline |
| | [audio.md](models/audio.md) | DS-CNN-S keyword spotting |
| | [bert.md](models/bert.md) | BERT encoder |
| | [gpt.md](models/gpt.md) | GPT decoder and KV cache |
| | [unified_top.md](models/unified_top.md) | Wrapper that runs all five models |
| `optimizations/` | [lenet.md](optimizations/lenet.md) | LeNet optimization plan and results |
| | [transformers.md](optimizations/transformers.md) | BERT and GPT optimization log |
| | [ideas.md](optimizations/ideas.md) | Ideas kept, deferred and rejected, with sources |
| | [systolic_experiment.md](optimizations/systolic_experiment.md) | Rejected systolic-array experiment |
| `benchmarks/` | [baseline.md](benchmarks/baseline.md) | First working version |
| | [lenet.md](benchmarks/lenet.md), [transformers.md](benchmarks/transformers.md) | Measurements for each optimization step |
| | [audio_synthesis.md](benchmarks/audio_synthesis.md), [audio_dscnn_results.json](benchmarks/audio_dscnn_results.json) | DS-CNN-S synthesis findings and raw results |
| | [gpt_place_and_route.md](benchmarks/gpt_place_and_route.md) | Routed GPT results |
| | [synthesis_estimation.md](benchmarks/synthesis_estimation.md) | How to estimate the full design from its modules |
