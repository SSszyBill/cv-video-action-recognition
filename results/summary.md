| 骨干 | 方法 | 采样 | 帧数 | top-1 (%) | 种子数 |
|---|---|---|---|---|---|
| clip-vit-b16 | mean | dense | 1 | 63.22 ± 0.14 | 3 |
| clip-vit-b16 | mean | dense | 2 | 63.53 ± 0.18 | 3 |
| clip-vit-b16 | mean | dense | 4 | 64.31 ± 0.14 | 3 |
| clip-vit-b16 | mean | dense | 8 | 65.82 ± 0.19 | 3 |
| clip-vit-b16 | mean | dense | 16 | 67.01 ± 0.11 | 3 |
| clip-vit-b16 | mean | motion | 1 | 63.60 ± 0.29 | 3 |
| clip-vit-b16 | mean | motion | 2 | 65.21 ± 0.22 | 3 |
| clip-vit-b16 | mean | motion | 4 | 67.08 ± 0.23 | 3 |
| clip-vit-b16 | mean | motion | 8 | 66.27 ± 0.16 | 3 |
| clip-vit-b16 | mean | motion | 16 | 66.71 ± 0.03 | 3 |
| clip-vit-b16 | mean | tsn | 1 | 63.03 ± 0.36 | 3 |
| clip-vit-b16 | mean | tsn | 2 | 65.42 ± 0.27 | 3 |
| clip-vit-b16 | mean | tsn | 4 | 66.34 ± 0.09 | 3 |
| clip-vit-b16 | mean | tsn | 8 | 66.25 ± 0.11 | 3 |
| clip-vit-b16 | mean | tsn | 16 | 65.99 ± 0.06 | 3 |
| clip-vit-b16 | mean | uniform | 1 | 62.40 ± 0.03 | 3 |
| clip-vit-b16 | mean | uniform | 2 | 65.25 ± 0.03 | 3 |
| clip-vit-b16 | mean | uniform | 4 | 66.43 ± 0.08 | 3 |
| clip-vit-b16 | mean | uniform | 8 | 66.62 ± 0.08 | 3 |
| clip-vit-b16 | mean | uniform | 16 | 66.25 ± 0.11 | 3 |
| clip-vit-b16 | zero-shot | uniform | 8 | 46.86 | 1 |

**采样消融**（clip-vit-b16, mean）

| 采样 \ 帧数 | 1 | 2 | 4 | 8 | 16 |
|---|---|---|---|---|---|
| dense | 63.22 ± 0.14 | 63.53 ± 0.18 | 64.31 ± 0.14 | 65.82 ± 0.19 | **67.01 ± 0.11** |
| motion | **63.60 ± 0.29** | 65.21 ± 0.22 | **67.08 ± 0.23** | 66.27 ± 0.16 | 66.71 ± 0.03 |
| tsn | 63.03 ± 0.36 | **65.42 ± 0.27** | 66.34 ± 0.09 | 66.25 ± 0.11 | 65.99 ± 0.06 |
| uniform | 62.40 ± 0.03 | 65.25 ± 0.03 | 66.43 ± 0.08 | **66.62 ± 0.08** | 66.25 ± 0.11 |
