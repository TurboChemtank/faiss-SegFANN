/*
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <array>
#include <cstdint>
#include <memory>
#include <span>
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

    /// Optional expression over decimal label IDs and closed numeric intervals
    /// [lo,hi], using &, |, commas (OR), and parentheses. & binds tighter
    /// than OR. Leave labels empty to use it.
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

    /// Enable a single numeric attribute on an empty index. Sorted, distinct
    /// cut points define half-open buckets with unbounded outer endpoints.
    /// The cross degree is per adjacent bucket and per graph layer.
    void configure_range(
            std::span<const double> cut_points,
            int cross_degree = 2);

    /// Add one finite numeric value per vector, with optional business labels.
    void add_with_range(
            idx_t n,
            const float* x,
            std::span<const double> values,
            const std::vector<std::vector<HNSWSegmentLabel>>& labels = {});

    /// Without a segment filter, search the shared flat store exactly.
    /// With a filter, efSearch is shared by all selected segments.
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

    /// Outgoing numeric neighbors in one target bucket, using global IDs.
    std::vector<idx_t> range_neighbors(idx_t id, int level, size_t bucket)
            const;

   private:
    struct FilterExpression;
    struct Segment {
        Segment(HNSWSegmentLabel label, int M) : label(label), graph(M) {}
        HNSWSegmentLabel label;
        HNSW graph;
        std::vector<idx_t> ids;
    };

    // Index common compact label IDs directly, with a sorted vector for
    // sparse or very large IDs accepted by the existing API.
    static constexpr size_t dense_label_limit_ = 1 << 16;
    using Segments = std::vector<std::shared_ptr<const Segment>>;
    using Vertex = HNSW::storage_idx_t;
    struct RangeBucket {
        std::shared_ptr<const Segment> segment;
        std::shared_ptr<const std::vector<size_t>> cross_offsets;
        std::array<std::shared_ptr<const std::vector<Vertex>>, 2> cross_edges;
    };
    struct RangeData {
        std::vector<double> cuts;
        int cross_degree = 0;
        std::vector<RangeBucket> buckets;
        std::vector<double> values;
        std::vector<Vertex> bucket_by_id;
        std::vector<Vertex> local_by_id;
        std::vector<Vertex> order;

        size_t bucket_of(double value) const;
        std::span<const Vertex> matching_ids(double lower, double upper) const;
    };
    struct SearchPlan;

    static std::shared_ptr<RangeData> make_range_data(
            std::span<const double> cut_points,
            int cross_degree);
    static void set_cross_offsets(RangeBucket& bucket, int cross_degree);
    void rebuild_range_metadata(RangeData& range) const;
    void build_cross_edges(
            RangeData& range,
            const std::vector<uint8_t>& touched) const;
    void add_points(
            idx_t n,
            const float* x,
            const std::vector<std::vector<HNSWSegmentLabel>>& labels,
            std::span<const double> values);
    std::span<const Vertex> cross_neighbors(
            const RangeBucket& bucket,
            Vertex local,
            int level,
            size_t side) const;

    static std::vector<const Segment*> make_label_table(
            const Segments& segments);
    const Segment* find_segment(HNSWSegmentLabel label) const;
    std::span<const HNSWSegmentLabel> labels_at(idx_t id) const;
    void rebuild_memberships();

    int M_;
    IndexFlat storage_;
    HNSW level_sampler_;
    std::vector<int> levels_;
    std::vector<size_t> point_offsets_{0};
    std::vector<HNSWSegmentLabel> point_labels_;
    std::vector<HNSW::storage_idx_t> point_local_ids_;
    // Nonempty label sets in lexicographic order, used for exact-equality
    // candidate lookup. Derived from the existing on-disk segments.
    std::vector<HNSW::storage_idx_t> label_set_order_;
    Segments segments_;
    std::vector<const Segment*> segments_by_label_;
    std::shared_ptr<const RangeData> range_;

    template <class C>
    void search_segments(
            const SearchPlan& plan,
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
