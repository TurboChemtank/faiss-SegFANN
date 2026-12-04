# Faiss-SegFANN

Faiss-SegFANN adds label-segmented HNSW to the Faiss C++ CPU library. It targets filtered approximate nearest-neighbor search over float32 vectors with squared L2 or inner-product scoring. The starting point is [Faiss upstream commit `ee640ee`](https://github.com/facebookresearch/faiss/commit/ee640eefc8a46e241d0d374c23ff5e4d90ce6ce7).

`IndexHNSWSegmentedFlat` stores vectors once in a shared flat store. Each label has its own HNSW graph with dense local IDs mapped to global vector IDs. A point shares its sampled level across all its labels, and adjacency is segmented at every level. The default per-label outgoing capacity is `2M` at level 0 and `M` at upper levels.

| Filter mode | Graph search | Result eligibility |
| --- | --- | --- |
| `Any` (OR) | Seed one traversal from the requested label entries and expand all matching adjacency segments | Contains at least one requested label, with global IDs deduplicated |
| `All` (AND) | Search the smallest requested label graph | Contains every requested label |
| `Equal` | Score small equality groups directly and use a single graph traversal for larger groups | Has exactly the requested label set |

`efSearch` is shared across selected labels. The frontier and visited marks use global IDs. Only matching candidates enter the frontier. Restrictive filters can inspect a limited number of rejected vertices as bridges without scoring or queuing them. Filtered queries can also use a Faiss `IDSelector` over global IDs. A call without segmented search parameters uses exact flat search. The segmented index is available through the C++ CPU API.

## Build

Use a C++20 compiler, CMake 3.24 or newer, OpenMP, and BLAS and LAPACK libraries. See the [upstream installation guide](INSTALL.md) for platform-specific dependencies.

```sh
cmake -S . -B build \
  -DCMAKE_BUILD_TYPE=Release \
  -DFAISS_ENABLE_GPU=OFF -DFAISS_ENABLE_PYTHON=OFF \
  -DFAISS_ENABLE_MKL=OFF -DFAISS_ENABLE_EXTRAS=OFF \
  -DBUILD_TESTING=OFF
cmake --build build --target faiss -j 8
```

## C++ usage

```cpp
#include <faiss/IndexHNSWSegmented.h>
#include <faiss/index_io.h>

int main() {
    faiss::IndexHNSWSegmentedFlat index(2, 16);
    index.efConstruction = 80;

    const float vectors[] = {0, 0, 1, 0, 3, 1};
    index.add_with_labels(3, vectors, {{7}, {7, 12}, {12}});

    faiss::SearchParametersHNSWSegmented filter;
    filter.filter_expression = "(7 | 21) & 12";
    filter.efSearch = 32;

    const float query[] = {1, 0};
    float distances[2];
    faiss::idx_t ids[2];
    index.search(1, query, 2, distances, ids, &filter);
    // ids[0] == 1 and ids[1] == -1.

    faiss::write_index(&index, "example.index");
}
```

Use decimal `uint32_t` label IDs, `&` for AND, and `|` or `,` for OR. AND binds more tightly than OR, and parentheses can group subexpressions. Leave `filter.labels` empty when setting `filter_expression`. One expression applies to the whole `search()` batch, and every returned ID must satisfy it.

On Linux with GCC and a static build, save the example as `example.cpp` and link it with the local library.

```sh
c++ -std=c++20 -fopenmp -I . example.cpp build/faiss/libfaiss.a \
  -llapack -lblas -o example
./example
```

The index supports incremental additions, `clone_index`, and persistence through `write_index` and `read_index_up`. Label indexes use the `IHsF` format. Range-enabled indexes use `IHsR`. See the [implementation report](SEGMENTED_HNSW_REPORT.md) for the label graph and search layout.

### Numeric ranges

Configure cut points on an empty index and pass one finite value per vector. Each point joins a numeric bucket and may also have business labels.

```cpp
faiss::IndexHNSWSegmentedFlat index(2, 16);
const double cuts[] = {10.0, 20.0, 30.0};
index.configure_range(cuts, /*cross_degree=*/2);
const float vectors[] = {0, 0, 1, 0, 3, 1};
const double values[] = {9.5, 12.0, 20.0};
index.add_with_range(3, vectors, values, {{7}, {7, 12}, {12}});

faiss::SearchParametersHNSWSegmented filter;
filter.filter_expression = "[10,20]";
// For mixed filtering, use "(7 | 21) & [10,20]".
const float query[] = {1, 0};
float distances[2];
faiss::idx_t ids[2];
index.search(1, query, 2, distances, ids, &filter);
```

Cut points define half-open buckets. A value exactly at a cut belongs to the bucket on its right. Query bounds are inclusive and checked against the original numeric value. Range buckets use the regular HNSW layout, with up to `cross_degree` additional outgoing neighbors per adjacent bucket and per layer. Setting it to zero keeps only within-bucket links.

Range and label clauses share the segmented search queue, global-ID deduplication, and limited base-layer bridges. A small candidate cover takes the exact scoring path. The cutoff is `max(k, clamp(4 * efSearch, 128, 2048))`. Points added through `add()` or `add_with_labels()` can match label clauses and have no numeric value. Business-label equality considers only labels.

Appending numeric values reuses the configured cuts and updates cross links in affected buckets and directions. Loading an `IHsR` index restores the cuts, original values, bucket graphs and cross links. `reset()` clears the points and keeps the configuration.

## Benchmarks

The [implementation report](SEGMENTED_HNSW_REPORT.md#9-六数据集基准及结果) compares unified and per-label search on six shared indexes. See the [six-dataset plot](docs/benchmarks/unified/all_datasets.png) and [raw measurements](benchmark-results/). The [matched-budget report](docs/benchmarks/README.md) records the historical NaviX comparison.

## License

This repository builds on [Faiss](https://github.com/facebookresearch/faiss) from Meta Platforms, Inc. The source is distributed under the [MIT license](LICENSE). The upstream [changelog](CHANGELOG.md) and [documentation](https://github.com/facebookresearch/faiss/wiki) cover the rest of the Faiss library.
