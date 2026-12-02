| model                          |       size |     params | backend    | ngl |  fa |            test |                  t/s |
| ------------------------------ | ---------: | ---------: | ---------- | --: | --: | --------------: | -------------------: |
| qwen4exp A3B IQ3_XXS - 3.0625 bpw |  70.74 GiB |   176.94 B | CUDA       | 999 |   1 |          pp4096 |       1135.10 ± 1.06 |
| qwen4exp A3B IQ3_XXS - 3.0625 bpw |  70.74 GiB |   176.94 B | CUDA       | 999 |   1 |         pp16384 |       1081.15 ± 2.37 |
| qwen4exp A3B IQ3_XXS - 3.0625 bpw |  70.74 GiB |   176.94 B | CUDA       | 999 |   1 |           tg128 |         36.04 ± 0.22 |

build: 15fcfc73 (1104)
