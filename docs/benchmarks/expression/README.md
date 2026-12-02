# Faiss-SegFANN 搜索复测

加载六个数据集上次选定的 Faiss-SegFANN 索引，完成 240 个新测量点。对照曲线使用上次 NaviX 的 282 个测量点。索引进入内存后开始计时。沿用上次的全量查询、Recall@10、efSearch 网格和 Faiss-SegFANN 候选队列配置。本次每组使用 16 个 OpenMP 线程，CPU 和内存绑定到同一 NUMA 节点。 [上次实验报告](../README.md)

Faiss-SegFANN 的 OR 和 AND 通过 `filter_expression` 传入由数据集标签构成的表达式，QPS 包含复制表达式参数、表达式解析与搜索。EQUAL 使用 `HNSWSegmentFilterMode::Equal` 判断标签集合相等。复测使用数据集提供的三种 ground truth，并在计时外核对返回 ID 是否符合过滤条件。NaviX 的历史 QPS 包含每次查询的位图合并、展开与搜索，其重复 ID 在 Recall@10 中只计算一次，重复次数见 CSV。

[六数据集全曲线](all_datasets.png) · [PDF](all_datasets.pdf) · [五数据集高召回图](faiss_segfann_vs_navix.png) · [PDF](faiss_segfann_vs_navix.pdf) · [全部测量点与历史对照](curve_points.csv)

## 搜索结果

表中最高召回为各自最高实测 Recall@10。最右六列为同召回下 Faiss-SegFANN QPS 除以 NaviX QPS。QPS 在非支配实测点之间按对数插值。两条曲线均覆盖对应召回档时才给出比值。

| 数据集 | 过滤 | 查询数 | 最高召回 Faiss-SegFANN / NaviX | R=.80 | R=.85 | R=.90 | R=.95 | R=.98 | R=.99 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| YFCC | OR | 1000 | 98.16% / 99.86% | — | — | 0.68× | 0.30× | 0.08× | — |
| YFCC | AND | 1000 | 96.29% / 86.33% | 4.67× | 9.00× | — | — | — | — |
| YFCC | EQUAL | 1000 | 91.51% / 67.73% | — | — | — | — | — | — |
| LAION1M | OR | 1000 | 99.72% / 98.01% | — | — | — | 2.96× | 24.39× | — |
| LAION1M | AND | 1000 | 99.55% / 94.64% | — | 4.50× | 4.74× | — | — | — |
| LAION1M | EQUAL | 1000 | 99.55% / 94.56% | 4.95× | 4.47× | 4.28× | — | — | — |
| arXiv | OR | 132687 | 99.72% / 99.99% | — | — | — | 0.58× | 0.49× | 0.44× |
| arXiv | AND | 69282 | 99.72% / 94.01% | 0.82× | 0.82× | 0.86× | — | — | — |
| arXiv | EQUAL | 56380 | 99.57% / 94.35% | 1.02× | 1.02× | 1.17× | — | — | — |
| TripClick | OR | 1000 | 99.98% / 98.46% | — | — | 10.14× | 17.07× | 30.88× | — |
| TripClick | AND | 1000 | 99.83% / 91.51% | — | 12.78× | 29.05× | — | — | — |
| TripClick | EQUAL | 1000 | 99.66% / 90.79% | — | 15.97× | 44.15× | — | — | — |
| YT-Audio | OR | 1000 | 96.26% / 82.99% | 103.96× | — | — | — | — | — |
| YT-Audio | AND | 1000 | 96.34% / 42.56% | — | — | — | — | — | — |
| YT-Audio | EQUAL | 1000 | 93.57% / 33.29% | — | — | — | — | — | — |
| YT-Video | OR | 200 | 82.70% / 44.00% | — | — | — | — | — | — |
| YT-Video | AND | 200 | 80.80% / 13.90% | — | — | — | — | — | — |
| YT-Video | EQUAL | 200 | 81.25% / 30.25% | — | — | — | — | — | — |

## 与上次的逐点对照

QPS 比值为相同 efSearch 下本次 QPS 除以上次 QPS，再对该组的各 efSearch 取中位数。单次测量的历史 QPS 比值包含机器负载等波动。最大召回差以百分点表示。

| 数据集 | 过滤 | Faiss-SegFANN 本次 / 上次 QPS | Faiss-SegFANN 最大召回差 |
| --- | --- | ---: | ---: |
| YFCC | OR | 0.73× | 0.0000 pp |
| YFCC | AND | 1.20× | 0.0000 pp |
| YFCC | EQUAL | 1.29× | 0.0000 pp |
| LAION1M | OR | 0.72× | 0.0000 pp |
| LAION1M | AND | 0.91× | 0.0000 pp |
| LAION1M | EQUAL | 0.92× | 0.0000 pp |
| arXiv | OR | 0.80× | 0.0000 pp |
| arXiv | AND | 1.00× | 0.0000 pp |
| arXiv | EQUAL | 0.93× | 0.0000 pp |
| TripClick | OR | 0.81× | 0.0000 pp |
| TripClick | AND | 1.01× | 0.0000 pp |
| TripClick | EQUAL | 1.01× | 0.0000 pp |
| YT-Audio | OR | 0.69× | 0.0000 pp |
| YT-Audio | AND | 1.01× | 0.0000 pp |
| YT-Audio | EQUAL | 1.04× | 0.0000 pp |
| YT-Video | OR | 1.96× | 0.0000 pp |
| YT-Video | AND | 2.18× | 0.0000 pp |
| YT-Video | EQUAL | 2.55× | 0.0000 pp |

## 复用的文件

| 数据集 | Faiss-SegFANN | NaviX | 磁盘索引大小 GiB Faiss-SegFANN / NaviX |
| --- | --- | --- | ---: |
| YFCC | `seg_M4_C80.index` | `navix_M28_C375_D55.index` | 1.23 / 0.94 |
| LAION1M | `seg_M18_C100.index` | `navix_M13_C100_D26.index` | 2.16 / 2.02 |
| arXiv | `seg_M10_C160.index` | `navix_M20_C530_D39.index` | 0.43 / 0.40 |
| TripClick | `seg_M18_C120.index` | `navix_M10_C65_D20.index` | 3.21 / 3.12 |
| YT-Audio | `seg_M10_C80.index` | `navix_M13_C172_D25.index` | 3.87 / 2.93 |
| YT-Video | `seg_M10_C100.index` | `navix_M5_C1632_D9.index` | 4.11 / 3.86 |
