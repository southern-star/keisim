| | macmini-m6 |
|---|---|
| machine | Apple M6 |
| CPU / RAM | Apple M6, 12 threads, 32 GB |
| torch / accelerator | 2.14.0 / mps |
| sim: town generation (s) | 0.04 |
| sim: textures+meshes (s) | 0.39 |
| sim: no rendering (x real time) | 92.1 |
| sim: RGB camera (x real time) | 34.9 |
| sim: RGB + labels (steps/s) | 328 |
| infer cpu: agent.plan bs1 (ms, fp32) | 11.9 |
| infer cpu: forward bs1 fp32 (frames/s) | 79 |
| infer cpu: forward bs8 fp32 (frames/s) | 26 |
| infer cpu: forward bs32 fp32 (frames/s) | 28 |
| infer mps: agent.plan bs1 (ms, fp32) | 8.2 |
| infer mps: forward bs1 fp32 (frames/s) | 180 |
| infer mps: forward bs1 bf16 (frames/s) | 169 |
| infer mps: forward bs8 fp32 (frames/s) | 359 |
| infer mps: forward bs8 bf16 (frames/s) | 412 |
| infer mps: forward bs32 fp32 (frames/s) | 397 |
| infer mps: forward bs32 bf16 (frames/s) | 479 |
| train step mps fp32, bs32 (ms) | 880 |
| train step mps bf16, bs32 (ms) | 829 |
| train step mps fp16, bs32 (ms) | 902 |
| collect 4000 frames (s, median of 3) | 13.7 (293 frames/s) |
| train.py mps: s/iter (bs32, median) | 0.926 (34.6 samples/s) |
| train.py mps: val loss | 0.454 |
| train.py mps_bf16: s/iter (bs32, median) | 0.868 (36.9 samples/s) |
| train.py mps_bf16: val loss | 0.458 |
| train.py cpu: s/iter (bs32, median) | 2.866 (11.2 samples/s) |
| train.py cpu: val loss | 0.468 |
| eval mps: wall (s) | 185 (19.9x simulated time) |
| eval mps: success / DS | 20/20 / 1.000 |
| eval cpu: wall (s) | 327 (11.2x simulated time) |
| eval cpu: success / DS | 20/20 / 1.000 |
| memory eval_cpu (GB sys / anon) | 3.7 / 5.5 |
| memory collect (GB sys / anon) | 2.2 / 2.9 |
| memory eval_mps (GB sys / anon) | 6.4 / 8.3 |
| memory infer (GB sys / anon) | 3.3 / 3.2 |
| memory scale_collect_40k (GB sys / anon) | 18.2 / 19.1 |
| memory scale_collect_40k_mmap (GB sys / anon) | 12.5 / 14.7 |
| memory scale_collect_r1 (GB sys / anon) | 12.5 / 16.5 |
| memory scale_collect_r1_mmap (GB sys / anon) | 11.1 / 13.3 |
| memory sim (GB sys / anon) | 0.4 / 0.4 |
| memory train_cpu (GB sys / anon) | 5.9 / 9.6 |
| memory train_mps (GB sys / anon) | 12.4 / 15.0 |
| memory train_mps_bf16 (GB sys / anon) | 11.6 / 14.6 |
| dataset bytes per frame in memory / per worker (KB) | 23.5 / 23.5 |
| dataset bytes per frame, --mmap (KB) | 0.20 / 0.21 |
