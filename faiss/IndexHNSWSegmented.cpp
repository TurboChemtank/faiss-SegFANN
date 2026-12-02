/*
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <faiss/IndexHNSWSegmented.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <charconv>
#include <limits>
#include <optional>
#include <string_view>
#include <unordered_set>

#include <faiss/impl/DistanceComputer.h>
#include <faiss/impl/FaissException.h>
#include <faiss/impl/IDSelector.h>
#include <faiss/impl/ResultHandler.h>
#include <faiss/impl/VisitedTable.h>

namespace faiss {
namespace {

using Label = HNSWSegmentLabel;
using LabelSet = std::vector<Label>;

void normalize(LabelSet& labels) {
    std::sort(labels.begin(), labels.end());
    labels.erase(std::unique(labels.begin(), labels.end()), labels.end());
}

int check_M(int M) {
    FAISS_THROW_IF_NOT_MSG(M >= 2 && M <= 1024, "M must be in [2, 1024]");
    return M;
}

/// Translate segment-local graph IDs to the shared vector store.
struct SegmentDistanceComputer : DistanceComputer {
    DistanceComputer& base;
    const std::vector<idx_t>& ids;

    SegmentDistanceComputer(
            DistanceComputer& base,
            const std::vector<idx_t>& ids)
            : base(base), ids(ids) {}

    void set_query(const float* x) override {
        base.set_query(x);
    }

    float operator()(idx_t i) override {
        return base(ids[i]);
    }

    float symmetric_dis(idx_t i, idx_t j) override {
        return base.symmetric_dis(ids[i], ids[j]);
    }

    void distances_batch_4(
            idx_t i,
            idx_t j,
            idx_t k,
            idx_t l,
            float& di,
            float& dj,
            float& dk,
            float& dl) override {
        base.distances_batch_4(ids[i], ids[j], ids[k], ids[l], di, dj, dk, dl);
    }
};

struct OwnedSegmentDistanceComputer : SegmentDistanceComputer {
    std::unique_ptr<DistanceComputer> storage_distance;

    OwnedSegmentDistanceComputer(
            std::unique_ptr<DistanceComputer> distance,
            const std::vector<idx_t>& ids)
            : SegmentDistanceComputer(*distance, ids),
              storage_distance(std::move(distance)) {}
};

} // namespace

struct IndexHNSWSegmentedFlat::FilterExpression {
    enum class Op { Label, And, Or };

    Op op;
    Label label = 0;
    std::vector<FilterExpression> children;

    bool matches(const LabelSet& labels) const {
        if (op == Op::Label) {
            return std::binary_search(labels.begin(), labels.end(), label);
        }
        const auto matches_child = [&](const FilterExpression& child) {
            return child.matches(labels);
        };
        return op == Op::And
                ? std::all_of(children.begin(), children.end(), matches_child)
                : std::any_of(children.begin(), children.end(), matches_child);
    }

    // Every matching point has at least one of these labels. Missing segments
    // make a leaf impossible. AND needs one child cover, while OR needs all
    // viable child covers.
    template <class SegmentSize>
    LabelSet navigation_labels(const SegmentSize& size_of) const {
        if (op == Op::Label) {
            return size_of(label) > 0 ? LabelSet{label} : LabelSet{};
        }
        LabelSet labels;
        size_t best_cost = std::numeric_limits<size_t>::max();
        for (const auto& child : children) {
            auto route = child.navigation_labels(size_of);
            if (op == Op::Or) {
                labels.insert(labels.end(), route.begin(), route.end());
                continue;
            }
            if (route.empty()) {
                return {};
            }
            size_t cost = 0;
            for (Label candidate : route) {
                cost += size_of(candidate);
            }
            if (cost < best_cost) {
                best_cost = cost;
                labels = std::move(route);
            }
        }
        normalize(labels);
        return labels;
    }

    struct Parser;
};

struct IndexHNSWSegmentedFlat::FilterExpression::Parser {
    std::string_view text;
    size_t pos = 0;

    FilterExpression parse() {
        auto result = parse_or(0);
        skip_space();
        FAISS_THROW_IF_NOT_FMT(
                pos == text.size(), "Unexpected filter token at byte %zu", pos);
        return result;
    }

    void skip_space() {
        while (pos < text.size() &&
               std::isspace(static_cast<unsigned char>(text[pos]))) {
            ++pos;
        }
    }

    bool take(char token) {
        skip_space();
        if (pos == text.size() || text[pos] != token) {
            return false;
        }
        ++pos;
        return true;
    }

    FilterExpression parse_or(size_t depth) {
        auto first = parse_and(depth);
        if (!take('|') && !take(',')) {
            return first;
        }
        FilterExpression result{Op::Or, 0, {}};
        result.children.push_back(std::move(first));
        do {
            result.children.push_back(parse_and(depth));
        } while (take('|') || take(','));
        return result;
    }

    FilterExpression parse_and(size_t depth) {
        auto first = parse_primary(depth);
        if (!take('&')) {
            return first;
        }
        FilterExpression result{Op::And, 0, {}};
        result.children.push_back(std::move(first));
        do {
            result.children.push_back(parse_primary(depth));
        } while (take('&'));
        return result;
    }

    FilterExpression parse_primary(size_t depth) {
        if (take('(')) {
            FAISS_THROW_IF_NOT_MSG(depth < 128, "Filter nesting exceeds 128");
            auto result = parse_or(depth + 1);
            FAISS_THROW_IF_NOT_FMT(take(')'), "Expected ')' at byte %zu", pos);
            return result;
        }
        Label label = 0;
        const char* end = text.data() + text.size();
        auto [after, error] = std::from_chars(text.data() + pos, end, label);
        FAISS_THROW_IF_NOT_FMT(
                error == std::errc(),
                "Expected a uint32 label at byte %zu",
                pos);
        pos = static_cast<size_t>(after - text.data());
        return {Op::Label, label, {}};
    }
};

/// Result eligibility is checked independently of graph traversal.
struct IndexHNSWSegmentedFlat::SegmentSelector : IDSelector {
    const std::vector<idx_t>& ids;
    const std::vector<LabelSet>& point_labels;
    const LabelSet& query;
    const FilterExpression* expression;
    const SearchParametersHNSWSegmented& params;

    SegmentSelector(
            const std::vector<idx_t>& ids,
            const std::vector<LabelSet>& point_labels,
            const LabelSet& query,
            const FilterExpression* expression,
            const SearchParametersHNSWSegmented& params)
            : ids(ids),
              point_labels(point_labels),
              query(query),
              expression(expression),
              params(params) {}

    bool is_member(idx_t local_id) const override {
        const idx_t id = ids[local_id];
        if (params.sel && !params.sel->is_member(id)) {
            return false;
        }
        const auto& labels = point_labels[id];
        if (expression) {
            return expression->matches(labels);
        }
        switch (params.mode) {
            case HNSWSegmentFilterMode::Any:
                return true;
            case HNSWSegmentFilterMode::All:
                return std::includes(
                        labels.begin(),
                        labels.end(),
                        query.begin(),
                        query.end());
            case HNSWSegmentFilterMode::Equal:
                return labels == query;
        }
        return false;
    }
};

IndexHNSWSegmentedFlat::IndexHNSWSegmentedFlat(
        idx_t d,
        int M,
        MetricType metric)
        : Index(d, metric),
          M_(check_M(M)),
          storage_(d, metric),
          level_sampler_(M_) {
    FAISS_THROW_IF_NOT(d > 0 && d <= std::numeric_limits<int>::max());
    FAISS_THROW_IF_NOT_MSG(
            metric == METRIC_L2 || metric == METRIC_INNER_PRODUCT,
            "Segmented HNSW supports L2 and inner product");
}

void IndexHNSWSegmentedFlat::add(idx_t n, const float* x) {
    FAISS_THROW_IF_NOT(
            n >= 0 &&
            n <= std::numeric_limits<HNSW::storage_idx_t>::max() - ntotal);
    add_with_labels(n, x, std::vector<LabelSet>(n));
}

void IndexHNSWSegmentedFlat::add_with_labels(
        idx_t n,
        const float* x,
        const std::vector<LabelSet>& labels) {
    FAISS_THROW_IF_NOT(
            n >= 0 &&
            n <= std::numeric_limits<HNSW::storage_idx_t>::max() - ntotal);
    FAISS_THROW_IF_NOT(static_cast<size_t>(n) == labels.size());
    if (n == 0) {
        return;
    }
    FAISS_THROW_IF_NOT(x && efConstruction > 0);

    const idx_t old_size = ntotal;
    const idx_t new_size = old_size + n;
    FAISS_THROW_IF_NOT(
            static_cast<size_t>(new_size) <=
            std::numeric_limits<size_t>::max() / storage_.code_size);
    auto normalized = labels;
    std::map<Label, std::vector<idx_t>> additions;
    for (idx_t i = 0; i < n; ++i) {
        normalize(normalized[i]);
        for (Label label : normalized[i]) {
            additions[label].push_back(old_size + i);
        }
    }
    levels_.reserve(new_size);
    point_labels_.reserve(new_size);

    // Stage the modified graphs. Reverse-edge pruning may modify previously
    // inserted points, so truncating adjacency alone cannot roll back a build.
    const auto previous_rng = level_sampler_.rng;
    std::map<Label, Segment> staged;
    std::vector<int> new_levels;
    new_levels.reserve(n);
    try {
        for (idx_t i = 0; i < n; ++i) {
            new_levels.push_back(level_sampler_.random_level());
        }
        storage_.add(n, x);
        for (const auto& [label, ids] : additions) {
            auto existing = segments_.find(label);
            Segment& segment = existing == segments_.end()
                    ? staged.try_emplace(label, M_).first->second
                    : staged.try_emplace(label, existing->second).first->second;
            const size_t n0 = segment.ids.size();
            segment.ids.insert(segment.ids.end(), ids.begin(), ids.end());
            auto& graph = segment.graph;
            graph.is_similarity = is_similarity_metric(metric_type);
            graph.efConstruction = efConstruction;
            for (idx_t id : ids) {
                // Faiss stores one plus the maximum 0-based layer.
                graph.levels.push_back(new_levels[id - old_size] + 1);
            }
            hnsw_add_vertices_deterministic(
                    graph,
                    n0,
                    ids.size(),
                    d,
                    /*init_level0=*/true,
                    /*keep_max_size_level0=*/false,
                    /*preset_levels=*/true,
                    verbose,
                    [&] {
                        return new OwnedSegmentDistanceComputer(
                                std::unique_ptr<DistanceComputer>(
                                        storage_.get_distance_computer()),
                                segment.ids);
                    },
                    [&](DistanceComputer& distance, HNSW::storage_idx_t id) {
                        distance.set_query(
                                storage_.get_xb() + segment.ids[id] * d);
                    });
        }
    } catch (...) {
        storage_.codes.resize(old_size * storage_.code_size);
        storage_.ntotal = old_size;
        level_sampler_.rng = previous_rng;
        throw;
    }

    for (const auto& [label, segment] : staged) {
        segments_.erase(label);
    }
    segments_.merge(staged);
    levels_.insert(levels_.end(), new_levels.begin(), new_levels.end());
    for (auto& labels_for_point : normalized) {
        point_labels_.push_back(std::move(labels_for_point));
    }
    ntotal = new_size;
}

template <class C>
void IndexHNSWSegmentedFlat::search_segments(
        const std::vector<const Segment*>& segments,
        const std::vector<Label>& query_labels,
        const FilterExpression* expression,
        const SearchParametersHNSWSegmented& params,
        idx_t n,
        const float* x,
        idx_t k,
        float* distances,
        idx_t* labels) const {
    using RH = HeapBlockResultHandler<C>;
    size_t max_segment_size = 0;
    for (const auto* segment : segments) {
        max_segment_size = std::max(max_segment_size, segment->ids.size());
    }

    std::exception_ptr error;
    std::atomic<bool> failed{false};
#pragma omp parallel if (n > 1)
    {
        std::unique_ptr<DistanceComputer> base;
        std::vector<float> segment_distances;
        std::vector<idx_t> segment_labels;
        std::unordered_set<idx_t> seen;
        HNSWStats stats;
        try {
            base.reset(storage_.get_distance_computer());
            const size_t size = std::min<size_t>(k, max_segment_size);
            segment_distances.resize(size);
            segment_labels.resize(size);
        } catch (...) {
            omp_capture_exception(error, [&] { failed = true; });
        }

#pragma omp for schedule(guided)
        for (idx_t i = 0; i < n; ++i) {
            if (failed.load(std::memory_order_relaxed)) {
                continue;
            }
            try {
                float* out_distances = distances + i * k;
                idx_t* out_labels = labels + i * k;
                heap_heapify<C>(k, out_distances, out_labels);
                HeapResultHandler<C> merged(k, out_distances, out_labels);
                seen.clear();
                base->set_query(x + i * d);
                for (const Segment* segment : segments) {
                    const size_t size = segment->ids.size();
                    const size_t segment_k = std::min<size_t>(k, size);
                    RH local_heap(
                            1,
                            segment_distances.data(),
                            segment_labels.data(),
                            segment_k);
                    typename RH::SingleResultHandler local(local_heap);
                    local.begin(0);
                    auto& visited = VisitedTable::get_reusable(
                            size, segment->graph.use_visited_hashset);
                    SegmentDistanceComputer distance(*base, segment->ids);
                    SegmentSelector selector(
                            segment->ids,
                            point_labels_,
                            query_labels,
                            expression,
                            params);
                    SearchParametersHNSW graph_params = params;
                    graph_params.efSearch =
                            std::min<size_t>(params.efSearch, size);
                    if (expression ||
                        params.mode != HNSWSegmentFilterMode::Any ||
                        params.sel) {
                        graph_params.sel = &selector;
                    }
                    // Default HNSW traversal uses only the graph and the
                    // distance computer. The IndexHNSW* is for specialized
                    // graphs.
                    stats.combine(segment->graph.search(
                            distance, nullptr, local, visited, &graph_params));

                    for (size_t j = 0; j < segment_k; ++j) {
                        if (segment_labels[j] < 0) {
                            continue;
                        }
                        const idx_t id = segment->ids[segment_labels[j]];
                        if (segments.size() == 1 || seen.insert(id).second) {
                            merged.add_result(segment_distances[j], id);
                        }
                    }
                }
                heap_reorder<C>(k, out_distances, out_labels);
            } catch (...) {
                omp_capture_exception(error, [&] { failed = true; });
            }
        }
        hnsw_stats.combine_atomic(stats);
    }
    if (error) {
        std::rethrow_exception(error);
    }
}

void IndexHNSWSegmentedFlat::search(
        idx_t n,
        const float* x,
        idx_t k,
        float* distances,
        idx_t* labels,
        const SearchParameters* params) const {
    FAISS_THROW_IF_NOT(n >= 0 && k > 0 && k <= std::numeric_limits<int>::max());
    if (n == 0) {
        return;
    }
    FAISS_THROW_IF_NOT(x && distances && labels);
    FAISS_THROW_IF_NOT(
            n <= std::numeric_limits<idx_t>::max() / std::max<idx_t>(d, k));
    const auto* filter =
            dynamic_cast<const SearchParametersHNSWSegmented*>(params);
    if (!filter) {
        storage_.search(n, x, k, distances, labels, params);
        return;
    }
    FAISS_THROW_IF_NOT(filter->efSearch > 0);
    LabelSet query_labels;
    std::optional<FilterExpression> expression;
    std::vector<const Segment*> selected;
    if (!filter->filter_expression.empty()) {
        FAISS_THROW_IF_NOT_MSG(
                filter->labels.empty(),
                "Specify either labels or a filter expression");
        expression.emplace(
                FilterExpression::Parser{filter->filter_expression}.parse());
        const auto size_of = [&](Label label) -> size_t {
            auto it = segments_.find(label);
            return it == segments_.end() ? 0 : it->second.ids.size();
        };
        for (Label label : expression->navigation_labels(size_of)) {
            selected.push_back(&segments_.at(label));
        }
    } else {
        FAISS_THROW_IF_NOT(
                filter->mode == HNSWSegmentFilterMode::Any ||
                filter->mode == HNSWSegmentFilterMode::All ||
                filter->mode == HNSWSegmentFilterMode::Equal);
        query_labels = filter->labels;
        normalize(query_labels);
        FAISS_THROW_IF_NOT_MSG(
                !query_labels.empty(), "The segment filter is empty");

        const bool require_all = filter->mode != HNSWSegmentFilterMode::Any;
        for (Label label : query_labels) {
            auto it = segments_.find(label);
            if (it == segments_.end()) {
                if (require_all) {
                    selected.clear();
                    break;
                }
                continue;
            }
            const Segment* segment = &it->second;
            if (!require_all || selected.empty()) {
                selected.push_back(segment);
            } else if (segment->ids.size() < selected.front()->ids.size()) {
                selected.front() = segment;
            }
        }
    }
    const FilterExpression* parsed_expression =
            expression ? &*expression : nullptr;
    if (metric_type == METRIC_INNER_PRODUCT) {
        search_segments<HNSW::C_similarity>(
                selected,
                query_labels,
                parsed_expression,
                *filter,
                n,
                x,
                k,
                distances,
                labels);
    } else {
        search_segments<HNSW::C_distance>(
                selected,
                query_labels,
                parsed_expression,
                *filter,
                n,
                x,
                k,
                distances,
                labels);
    }
}

void IndexHNSWSegmentedFlat::reconstruct(idx_t key, float* recons) const {
    storage_.reconstruct(key, recons);
}

int IndexHNSWSegmentedFlat::point_level(idx_t id) const {
    FAISS_THROW_IF_NOT(id >= 0 && id < ntotal);
    return levels_[id];
}

std::vector<idx_t> IndexHNSWSegmentedFlat::neighbors(
        idx_t id,
        int level,
        HNSWSegmentLabel label) const {
    if (level < 0 || level > point_level(id)) {
        return {};
    }
    auto it = segments_.find(label);
    if (it == segments_.end()) {
        return {};
    }
    const Segment& segment = it->second;
    auto local = std::lower_bound(segment.ids.begin(), segment.ids.end(), id);
    if (local == segment.ids.end() || *local != id) {
        return {};
    }

    size_t begin, end;
    segment.graph.neighbor_range(
            local - segment.ids.begin(), level, &begin, &end);
    std::vector<idx_t> result;
    for (size_t i = begin; i < end && segment.graph.neighbors[i] >= 0; ++i) {
        result.push_back(segment.ids[segment.graph.neighbors[i]]);
    }
    return result;
}

void IndexHNSWSegmentedFlat::reset() {
    storage_.reset();
    level_sampler_.rng = RandomGenerator(12345);
    levels_.clear();
    point_labels_.clear();
    segments_.clear();
    ntotal = 0;
}

} // namespace faiss
