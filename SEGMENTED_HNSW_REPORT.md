# Faiss 分段 HNSW 实现汇报

本实现以 Faiss 官方仓库提交 `ee640ee` 为基线，把 SegFANN 的按标签建边扩展到 HNSW 的所有层。在 `IndexHNSWSegmentedFlat` 中，一个点只有一份向量和一个层高。同一个点在同一层可以有多份标签邻接，每份邻接独立选边和剪枝。

## SegFANN 的分段思路

SegFANN 给每个点保存排序后的标签集合，并为每个标签分配一段邻接。插入点时，以该标签的入口点为起点，只沿该标签的段搜索建边候选，然后在这段内做 Vamana robust prune。反向边也写回对应标签的段。每个标签维护一个靠近该标签数据质心的入口点。多标签查询从相关入口出发，展开一个点时只读取命中查询标签的邻居段，再用完整过滤条件决定哪些点能进入结果。

分段的收益来自改变图结构。候选跨过一条边之后仍处在该属性的子图内，搜索可以把距离计算用在更可能满足过滤条件的区域。代价是带多个标签的点要维护多套边。

## Faiss 的存储与建图

- **各层都分段。** 先为每个点随机采样一次最大层。对含标签 `A`、`B` 且最高层为 2 的点，层 0、1、2 都有 `A` 和 `B` 两份邻接槽。某一段的实际边数受同标签、同层点的数量限制。布局按标签组织，标签内采用 Faiss 原生 HNSW 的紧凑局部 ID，再映射回全局 ID。
- **复用 HNSW 的建边规则。** 每个标签段有独立的最高层入口。只有在该层存在且带同一标签的点参与候选发现、连边和反向边剪枝。每个标签段沿用 Faiss 的默认预算，底层最多 `2M` 条出边，上层每层最多 `M` 条。Vamana 的质心入口换成了标签段内的 HNSW 最高层入口。
- **向量共用，图边分开。** 所有标签共用一个 `IndexFlat`。段内距离计算通过局部到全局的映射读取原向量，保留 Faiss 的四向量批量距离接口。追加一批数据时会暂存受影响的图，建图成功后统一替换，避免追加失败时破坏旧的反向边。这会增加频繁小批量追加的开销。 [索引和建图代码](faiss/IndexHNSWSegmented.cpp)

## 查询语义

| 过滤模式 | 图导航 | 返回条件 |
| --- | --- | --- |
| `Any`（OR） | 各命中标签从各自最高层入口走到第 0 层，然后合并各段的 top‑K | 至少含一个查询标签，全局 ID 去重 |
| `All`（AND） | 走查询标签中点数最少的段 | 包含全部查询标签 |
| `Equal`（标签集合相等） | 走查询标签中点数最少的段 | 标签集合与查询集合完全相同 |
| `filter_expression` | 递归选择覆盖所有匹配点的标签段 | 满足完整布尔表达式，全局 ID 去重 |

SegFANN 的 OR 搜索可以在一次遍历中随扩展点切换标签段。本实现独立搜索选中的各个标签段，`efSearch` 按段生效。这样可直接复用 Faiss 的上层贪心导航和底层搜索。在高覆盖、多标签查询中，同一个点可能在不同段里被重复计算距离。普通 `IDSelector` 可叠加使用，接收全局 ID。

每批查询解析一次表达式，叶子是十进制 `uint32_t` 标签 ID。`&` 优先于 `|` 和 `,`，括号可调整优先级。对 OR，合并各可满足分支的标签段。对 AND，选一个能覆盖该分支全部匹配点的子表达式，优先选择所需标签段总点数最少的子表达式。例如 `(7 | 21) & 12` 可以走第 12 段，也可以走第 7、21 段，具体取决于段的大小和存在情况。完整表达式在候选进入结果时检查，图导航可以经过不满足条件的点。 [查询代码](faiss/IndexHNSWSegmented.cpp)

## C++ 用法与验证

```cpp
#include <faiss/IndexHNSWSegmented.h>
#include <faiss/index_io.h>

faiss::IndexHNSWSegmentedFlat index(2, 16);
index.efConstruction = 80;
const float base[] = {0, 0, 1, 0, 3, 1};
index.add_with_labels(3, base, {{7}, {7, 12}, {12}});

faiss::SearchParametersHNSWSegmented params;
params.filter_expression = "(7 | 21) & 12";
params.efSearch = 32;

const float query[] = {1, 0};
float distances[2];
faiss::idx_t ids[2];
index.search(1, query, 2, distances, ids, &params);
// ids == {1, -1}
faiss::write_index(&index, "example.index");
```

C++ CPU 接口支持 float32、L2 和内积。普通 `search()` 会在共享向量库上做精确搜索。过滤搜索同一批使用一套标签条件，传入 `filter_expression` 时应将 `labels` 留空。新类型支持 `write_index`、`read_index_up`、`clone_index` 和载入后追加。文件包含扩展类型 `IHsF`，读取端需要包含这次实现。

测试检查跨层边的标签和层高约束，确认同一个多标签点在上层有不同邻接段，并测试 L2、内积、OR、AND、Equal、嵌套表达式及其优先级、外部选择器、结果填尾以及序列化和追加。 [测试代码](tests/test_hnsw_segmented.cpp)

```bash
cmake -S . -B build \
  -DFAISS_ENABLE_GPU=OFF -DFAISS_ENABLE_PYTHON=OFF \
  -DFAISS_ENABLE_MKL=OFF -DFAISS_ENABLE_EXTRAS=OFF \
  -DBUILD_TESTING=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build --target faiss_test -j 8
OMP_NUM_THREADS=4 MKL_NUM_THREADS=1 build/tests/faiss_test --gtest_filter='*HNSW*'
```

## 基准结果

六个数据集的匹配预算对照、原始测量点和五个数据集的曲线见[基准报告](docs/benchmarks/README.md)。
