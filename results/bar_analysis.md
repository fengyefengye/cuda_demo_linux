# 1-1024 Batch 对比分析

## 关键结论

- fused 与 compile 的延迟拐点约在 batch=64。
- 小 batch（通常 <=64）中，fused/auto 往往受益于更少 kernel launch 与中间张量访存。
- 大 batch（通常 >=128）中，compile/auto 更容易获胜，说明算力利用率与编译优化开始主导。

## 各 batch 最优延迟模式

| batch | best_mode | median_ms |
| --- | --- | --- |
| 1 | fused | 0.1178 |
| 2 | auto | 0.1392 |
| 4 | auto | 0.1229 |
| 8 | auto | 0.1536 |
| 16 | fused | 0.1490 |
| 32 | auto | 0.1915 |
| 64 | compile | 0.2621 |
| 128 | compile | 0.3528 |
| 256 | auto | 0.5325 |
| 512 | compile | 0.9103 |
| 1024 | compile | 1.6645 |

## 各 batch 最优吞吐模式

| batch | best_mode | throughput_samples_per_s |
| --- | --- | --- |
| 1 | fused | 8491.85 |
| 2 | auto | 14362.86 |
| 4 | auto | 32552.08 |
| 8 | auto | 52083.33 |
| 16 | fused | 107388.31 |
| 32 | auto | 167112.30 |
| 64 | compile | 244155.53 |
| 128 | compile | 362844.70 |
| 256 | auto | 480769.26 |
| 512 | compile | 562429.70 |
| 1024 | compile | 615195.31 |

