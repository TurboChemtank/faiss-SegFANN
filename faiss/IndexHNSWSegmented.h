/*
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include <faiss/IndexFlat.h>
#include <faiss/impl/HNSW.h>

namespace faiss {

struct IOReader;
struct IOWriter;

using HNSWSegmentLabel = uint32_t;

enum class HNSWSegmentFilterMode { Any, All, Equal };

struct SearchParametersHNSWSegmented : SearchParametersHNSW {
    std::vector<HNSWSegmentLabel> labels;
    HNSWSegmentFilterMode mode = HNSWSegmentFilterMode::Any;

    /// Optional expression over decimal label IDs, using &, |, commas (OR),
    /// and parentheses. & binds tighter than OR. Leave labels empty to use it.
    std::string filter_expression;
};

/** HNSW with a neighbor segment for every (point, level, label).
 *
 * Segments are stored label-first so each label can use the native HNSW
 * layout, with dense segment-local IDs. All labels share one flat vector
 * store, and a point has the same sampled level in each of its segments.
 */
struct IndexHNSWSegmentedFlat : Index {
    explicit IndexHNSWSegmentedFlat(
            idx_t d,
            int M = 32,
            MetricType metric = METRIC_L2);

    int efConstruction = 40;

    /// Add unlabelled vectors. They are searchable without a label filter.
    void add(idx_t n, const float* x) override;

    /// The i-th label set belongs to x[i]. IDs are assigned sequentially.
    void add_with_labels(
            idx_t n,
            const float* x,
            const std::vector<std::vector<HNSWSegmentLabel>>& labels);

    /// Without a segment filter, search the shared flat store exactly.
    /// With a filter, efSearch applies to each selected segment.
    void search(
            idx_t n,
            const float* x,
            idx_t k,
            float* distances,
            idx_t* labels,
            const SearchParameters* params = nullptr) const override;

    void reconstruct(idx_t key, float* recons) const override;
    void reset() override;

    /// The maximum (0-based) layer of a global ID.
    int point_level(idx_t id) const;

    /// Outgoing neighbors of a global ID in one label segment and layer.
    std::vector<idx_t> neighbors(idx_t id, int level, HNSWSegmentLabel label)
            const;

   private:
    struct FilterExpression;
    struct SegmentSelector;

    struct Segment {
        explicit Segment(int M) : graph(M) {}
        HNSW graph;
        std::vector<idx_t> ids;
    };

    int M_;
    IndexFlat storage_;
    HNSW level_sampler_;
    std::vector<int> levels_;
    std::vector<std::vector<HNSWSegmentLabel>> point_labels_;
    std::map<HNSWSegmentLabel, Segment> segments_;

    template <class C>
    void search_segments(
            const std::vector<const Segment*>& segments,
            const std::vector<HNSWSegmentLabel>& query_labels,
            const FilterExpression* expression,
            const SearchParametersHNSWSegmented& params,
            idx_t n,
            const float* x,
            idx_t k,
            float* distances,
            idx_t* labels) const;

    friend void write_index(const Index*, IOWriter*, int);
    friend std::unique_ptr<Index> read_index_up(IOReader*, int);
};

} // namespace faiss
