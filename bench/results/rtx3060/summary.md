| | rtx3060 |
|---|---|
| machine | NVIDIA GeForce RTX 3060 |
| CPU / RAM | Intel(R) Core(TM) i5-10400F CPU @ 2.90GHz, 12 threads, 31 GB |
| torch / accelerator | 2.14.0+cu130 / cuda |
| sim: town generation (s) | 0.13 |
| sim: textures+meshes (s) | 0.68 |
| sim: no rendering (x real time) | 27.9 |
| sim: RGB camera (x real time) | 12.5 |
| sim: RGB + labels (steps/s) | 114 |
| infer cpu: agent.plan bs1 (ms, fp32) | 25.9 |
| infer cpu: forward bs1 fp32 (frames/s) | 33 |
| infer cpu: forward bs8 fp32 (frames/s) | 48 |
| infer cpu: forward bs32 fp32 (frames/s) | 46 |
| infer cuda: agent.plan bs1 (ms, bf16) | 7.1 |
| infer cuda: forward bs1 fp32 (frames/s) | 201 |
| infer cuda: forward bs1 bf16 (frames/s) | 147 |
| infer cuda: forward bs8 fp32 (frames/s) | 616 |
| infer cuda: forward bs8 bf16 (frames/s) | 989 |
| infer cuda: forward bs32 fp32 (frames/s) | 721 |
| infer cuda: forward bs32 bf16 (frames/s) | 1290 |
| train step cuda fp32, bs32 (ms) | 171 |
| train step cuda bf16, bs32 (ms) | 89 |
| train step cuda fp16, bs32 (ms) | 83 |
| collect 4000 frames (s, median of 3) | 43.1 (93 frames/s) |
| train.py cuda: s/iter (bs32, median) | 0.095 (336.9 samples/s) |
| train.py cuda: val loss | 0.469 |
| train.py cpu: s/iter (bs32, median) | 2.729 (11.7 samples/s) |
| train.py cpu: val loss | 0.465 |
| eval cuda: wall (s) | 357 (10.3x simulated time) |
| eval cuda: success / DS | 20/20 / 1.000 |
| eval cpu: wall (s) | 1125 (3.3x simulated time) |
| eval cpu: success / DS | 20/20 / 1.000 |
| memory eval_cpu (GB sys / anon, GPU) | 6.2 / 6.1, GPU 0.0 |
| memory collect (GB sys / anon, GPU) | 1.8 / 1.9, GPU 0.0 |
| memory eval_cuda (GB sys / anon, GPU) | 11.8 / 12.0, GPU 2.5 |
| memory infer (GB sys / anon, GPU) | 1.4 / 1.3, GPU 0.8 |
| memory scale_collect_40k (GB sys / anon, GPU) | 5.1 / 5.0, GPU 4.5 |
| memory scale_collect_40k_mmap (GB sys / anon, GPU) | 3.9 / 3.9, GPU 4.5 |
| memory scale_collect_r1 (GB sys / anon, GPU) | 4.0 / 3.6, GPU 4.5 |
| memory scale_collect_r1_mmap (GB sys / anon, GPU) | 3.2 / 3.3, GPU 4.5 |
| memory sim (GB sys / anon, GPU) | 0.4 / 0.4, GPU 0.0 |
| memory train_cpu (GB sys / anon, GPU) | 6.3 / 6.4, GPU 0.1 |
| memory train_cuda (GB sys / anon, GPU) | 3.2 / 2.8, GPU 4.2 |
| dataset bytes per frame in memory / per worker (KB) | 23.5 / 23.5 |
| dataset bytes per frame, --mmap (KB) | 0.20 / 0.21 |
