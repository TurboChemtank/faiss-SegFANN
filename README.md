# Faiss-SegFANN

Faiss-SegFANN adds label-segmented HNSW to the Faiss C++ CPU library. It targets filtered approximate nearest-neighbor search over float32 vectors with squared L2 or inner-product scoring. The starting point is [Faiss upstream commit `ee640ee`](https://github.com/facebookresearch/faiss/commit/ee640eefc8a46e241d0d374c23ff5e4d90ce6ce7).

`IndexHNSWSegmentedFlat` stores vectors once in a shared flat store. Each label has its own HNSW graph with dense local IDs mapped to global vector IDs. A point shares its sampled level across all its labels, and adjacency is segmented at every level. The default per-label outgoing capacity is `2M` at level 0 and `M` at upper levels.

| Filter mode | Graph search | Result eligibility |
| --- | --- | --- |
| `Any` (OR) | Search each requested label graph and merge their results | Contains at least one requested label, with global IDs deduplicated |
| `All` (AND) | Search the smallest requested label graph | Contains every requested label |
| `Equal` | Search the smallest requested label graph | Has exactly the requested label set |

`efSearch` applies to each searched label graph. Filtered queries can also use a Faiss `IDSelector` over global IDs. A call without segmented search parameters uses exact flat search. The segmented index is available through the C++ CPU API.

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

The index supports incremental labeled additions, `clone_index`, and persistence through `write_index` and `read_index_up`. Serialized segmented indexes use the `IHsF` format and require a build that supports this format. The [implementation report](SEGMENTED_HNSW_REPORT.md) covers layout, construction, and search in more detail.

## Benchmarks

The search rerun covers YFCC, LAION1M, arXiv, TripClick, YouTube Audio, and YouTube Video. Faiss-SegFANN reused its existing indexes and ran with 16 threads. OR and AND use `filter_expression`, and EQUAL checks exact label-set equality. The comparison uses the previously measured NaviX curves, including per-query bitmap composition and expansion. The [rerun report](docs/benchmarks/expression/README.md) includes 240 new search measurements and 282 NaviX baseline points. The [original matched-budget report](docs/benchmarks/README.md) records construction time and graph degree.

![Recall versus throughput for the Faiss-SegFANN rerun and NaviX baseline across five datasets](docs/benchmarks/expression/faiss_segfann_vs_navix.png)

## License

This repository builds on [Faiss](https://github.com/facebookresearch/faiss) from Meta Platforms, Inc. The source is distributed under the [MIT license](LICENSE). The upstream [changelog](CHANGELOG.md) and [documentation](https://github.com/facebookresearch/faiss/wiki) cover the rest of the Faiss library.
