/*
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <faiss/IndexHNSWSegmented.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <charconv>
#include <cmath>
#include <limits>
#include <numeric>
#include <optional>
#include <string_view>

#include <faiss/impl/AuxIndexStructures.h>
#include <faiss/impl/DistanceComputer.h>
#include <faiss/impl/FaissException.h>
#include <faiss/impl/IDSelector.h>
#include <faiss/impl/VisitedTable.h>

namespace faiss {
namespace {

using Label = HNSWSegmentLabel;
using LabelSet = std::vector<Label>;

bool labels_less(std::span<const Label> a, std::span<const Label> b) {
    return std::ranges::lexicographical_compare(a, b);
}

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
    enum class Op { Label, Range, And, Or };

    Op op;
    Label label = 0;
    std::vector<FilterExpression> children;
    std::array<double, 2> bounds{};

    // A necessary cover of a subtree. Range postings are the exact scalar
    // interval, sorted by value, even if its boundary buckets are much larger.
    struct Source {
        const Segment* label_segment = nullptr;
        std::span<const Vertex> range_ids;

        size_t size() const {
            return label_segment ? label_segment->ids.size() : range_ids.size();
        }
    };
    using Sources = std::vector<Source>;

    bool has_range() const {
        return op == Op::Range ||
                std::ranges::any_of(children, &FilterExpression::has_range);
    }

    bool is_disjunction() const {
        return op == Op::Label ||
                (op == Op::Or &&
                 std::all_of(
                         children.begin(),
                         children.end(),
                         [](const auto& child) {
                             return child.is_disjunction();
                         }));
    }

    bool matches(std::span<const Label> labels, double value) const {
        if (op == Op::Label) {
            return std::binary_search(labels.begin(), labels.end(), label);
        }
        if (op == Op::Range) {
            return bounds[0] <= value && value <= bounds[1];
        }
        const auto matches_child = [&](const FilterExpression& child) {
            return child.matches(labels, value);
        };
        return op == Op::And
                ? std::all_of(children.begin(), children.end(), matches_child)
                : std::any_of(children.begin(), children.end(), matches_child);
    }

    // AND needs one child cover, while OR needs all viable child covers.
    template <class Resolve>
    Sources navigation_sources(const Resolve& resolve) const {
        if (op == Op::Label || op == Op::Range) {
            const auto source = resolve(*this);
            return source.size() > 0 ? Sources{source} : Sources{};
        }
        Sources sources;
        size_t best_cost = std::numeric_limits<size_t>::max();
        for (const auto& child : children) {
            auto route = child.navigation_sources(resolve);
            if (op == Op::Or) {
                sources.insert(sources.end(), route.begin(), route.end());
                continue;
            }
            if (route.empty()) {
                return {};
            }
            size_t cost = 0;
            for (const auto& candidate : route) {
                cost += candidate.size();
            }
            if (cost < best_cost) {
                best_cost = cost;
                sources = std::move(route);
            }
        }
        if (op == Op::Or) {
            // All nonempty numeric spans refer to the same backing array.
            std::ranges::sort(sources, [](const Source& a, const Source& b) {
                if (a.label_segment && b.label_segment) {
                    return a.label_segment->label < b.label_segment->label;
                }
                if (a.label_segment || b.label_segment) {
                    return a.label_segment != nullptr;
                }
                if (a.range_ids.data() != b.range_ids.data()) {
                    return a.range_ids.data() < b.range_ids.data();
                }
                return a.range_ids.size() < b.range_ids.size();
            });
            auto duplicates = std::ranges::unique(
                    sources, [](const Source& a, const Source& b) {
                        return a.label_segment == b.label_segment &&
                                a.range_ids.data() == b.range_ids.data() &&
                                a.range_ids.size() == b.range_ids.size();
                    });
            sources.erase(duplicates.begin(), duplicates.end());
        }
        return sources;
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

    double parse_bound() {
        skip_space();
        double value = 0;
        const auto [after, error] = std::from_chars(
                text.data() + pos, text.data() + text.size(), value);
        FAISS_THROW_IF_NOT_FMT(
                error == std::errc() && std::isfinite(value),
                "Expected a finite range bound at byte %zu",
                pos);
        pos = static_cast<size_t>(after - text.data());
        return value;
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
        if (take('[')) {
            const double lower = parse_bound();
            FAISS_THROW_IF_NOT_FMT(take(','), "Expected ',' at byte %zu", pos);
            const double upper = parse_bound();
            FAISS_THROW_IF_NOT_FMT(take(']'), "Expected ']' at byte %zu", pos);
            FAISS_THROW_IF_NOT_MSG(lower <= upper, "Invalid range bounds");
            return {Op::Range, 0, {}, {lower, upper}};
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

struct IndexHNSWSegmentedFlat::SearchPlan {
    std::vector<const Segment*> labels;
    std::vector<uint8_t> active_buckets;
    std::vector<std::span<const Vertex>> range_postings;
    bool check_range = false;
};

/// Result eligibility is checked independently of graph traversal.
std::vector<const IndexHNSWSegmentedFlat::Segment*> IndexHNSWSegmentedFlat::
        make_label_table(const Segments& segments) {
    std::vector<const Segment*> table;
    for (const auto& segment : segments) {
        if (segment->label >= dense_label_limit_) {
            break;
        }
        table.resize(static_cast<size_t>(segment->label) + 1, nullptr);
        table[segment->label] = segment.get();
    }
    return table;
}

const IndexHNSWSegmentedFlat::Segment* IndexHNSWSegmentedFlat::find_segment(
        Label label) const {
    if (label < segments_by_label_.size()) {
        return segments_by_label_[label];
    }
    if (label < dense_label_limit_) {
        return nullptr;
    }
    const auto it = std::lower_bound(
            segments_.begin(),
            segments_.end(),
            label,
            [](const auto& segment, Label value) {
                return segment->label < value;
            });
    return it != segments_.end() && (*it)->label == label ? it->get() : nullptr;
}

std::span<const Label> IndexHNSWSegmentedFlat::labels_at(idx_t id) const {
    return std::span(point_labels_)
            .subspan(
                    point_offsets_[id],
                    point_offsets_[id + 1] - point_offsets_[id]);
}

void IndexHNSWSegmentedFlat::rebuild_memberships() {
    segments_by_label_ = make_label_table(segments_);
    point_offsets_.assign(static_cast<size_t>(ntotal) + 1, 0);
    for (const auto& segment : segments_) {
        for (idx_t id : segment->ids) {
            ++point_offsets_[id + 1];
        }
    }
    std::partial_sum(
            point_offsets_.begin(),
            point_offsets_.end(),
            point_offsets_.begin());
    point_labels_.resize(point_offsets_.back());
    point_local_ids_.resize(point_offsets_.back());
    auto cursor = point_offsets_;
    for (const auto& segment : segments_) {
        for (size_t local = 0; local < segment->ids.size(); ++local) {
            const size_t slot = cursor[segment->ids[local]]++;
            point_labels_[slot] = segment->label;
            point_local_ids_[slot] = local;
        }
    }
    label_set_order_.clear();
    for (idx_t id = 0; id < ntotal; ++id) {
        if (point_offsets_[id] != point_offsets_[id + 1]) {
            label_set_order_.push_back(id);
        }
    }
    std::ranges::sort(label_set_order_, labels_less, [&](idx_t id) {
        return labels_at(id);
    });
}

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

size_t IndexHNSWSegmentedFlat::RangeData::bucket_of(double value) const {
    return std::upper_bound(cuts.begin(), cuts.end(), value) - cuts.begin();
}

std::span<const IndexHNSWSegmentedFlat::Vertex> IndexHNSWSegmentedFlat::
        RangeData::matching_ids(double lower, double upper) const {
    const auto value_of = [&](Vertex id) { return values[id]; };
    const auto first = std::ranges::lower_bound(order, lower, {}, value_of);
    const auto last =
            std::ranges::upper_bound(first, order.end(), upper, {}, value_of);
    return std::span(first, last);
}

std::shared_ptr<IndexHNSWSegmentedFlat::RangeData> IndexHNSWSegmentedFlat::
        make_range_data(std::span<const double> cut_points, int cross_degree) {
    FAISS_THROW_IF_NOT_MSG(
            cross_degree >= 0 && cross_degree <= 1024,
            "Range cross degree must be in [0, 1024]");
    FAISS_THROW_IF_NOT(
            cut_points.size() <
            static_cast<size_t>(std::numeric_limits<Vertex>::max()));
    for (size_t i = 0; i < cut_points.size(); ++i) {
        FAISS_THROW_IF_NOT_MSG(
                std::isfinite(cut_points[i]) &&
                        (i == 0 || cut_points[i - 1] < cut_points[i]),
                "Range cut points must be finite and strictly increasing");
    }
    auto range = std::make_shared<RangeData>();
    range->cuts.assign(cut_points.begin(), cut_points.end());
    range->cross_degree = cross_degree;
    range->buckets.resize(cut_points.size() + 1);
    return range;
}

void IndexHNSWSegmentedFlat::configure_range(
        std::span<const double> cut_points,
        int cross_degree) {
    FAISS_THROW_IF_NOT_MSG(ntotal == 0, "Configure range before adding points");
    range_ = make_range_data(cut_points, cross_degree);
}

void IndexHNSWSegmentedFlat::set_cross_offsets(
        RangeBucket& bucket,
        int cross_degree) {
    auto offsets = std::make_shared<std::vector<size_t>>();
    const auto& levels = bucket.segment->graph.levels;
    offsets->reserve(levels.size() + 1);
    offsets->push_back(0);
    for (int level_count : levels) {
        const size_t slots = static_cast<size_t>(level_count) * cross_degree;
        FAISS_THROW_IF_NOT(
                slots <= std::numeric_limits<size_t>::max() - offsets->back());
        offsets->push_back(offsets->back() + slots);
    }
    bucket.cross_offsets = std::move(offsets);
}

void IndexHNSWSegmentedFlat::rebuild_range_metadata(RangeData& range) const {
    FAISS_THROW_IF_NOT(range.values.size() == static_cast<size_t>(ntotal));
    range.bucket_by_id.assign(ntotal, -1);
    range.local_by_id.assign(ntotal, -1);
    range.order.clear();
    for (size_t b = 0; b < range.buckets.size(); ++b) {
        const auto& bucket = range.buckets[b];
        if (!bucket.segment) {
            continue;
        }
        for (size_t local = 0; local < bucket.segment->ids.size(); ++local) {
            const idx_t id = bucket.segment->ids[local];
            FAISS_THROW_IF_NOT(
                    range.bucket_by_id[id] == -1 &&
                    std::isfinite(range.values[id]) &&
                    range.bucket_of(range.values[id]) == b);
            range.bucket_by_id[id] = b;
            range.local_by_id[id] = local;
            range.order.push_back(id);
        }
    }
    for (idx_t id = 0; id < ntotal; ++id) {
        FAISS_THROW_IF_NOT(
                (range.bucket_by_id[id] >= 0) || std::isnan(range.values[id]));
    }
    std::ranges::stable_sort(
            range.order, {}, [&](Vertex id) { return range.values[id]; });
}

void IndexHNSWSegmentedFlat::build_cross_edges(
        RangeData& range,
        const std::vector<uint8_t>& touched) const {
    const int degree = range.cross_degree;
    if (degree == 0) {
        return;
    }
    for (size_t b = 0; b < range.buckets.size(); ++b) {
        auto& source = range.buckets[b];
        if (!source.segment) {
            continue;
        }
        for (size_t side = 0; side < 2; ++side) {
            const size_t target_bucket = side == 0 ? b - 1 : b + 1;
            if (target_bucket >= range.buckets.size() ||
                (!touched[b] && !touched[target_bucket])) {
                continue;
            }
            const auto& target = range.buckets[target_bucket].segment;
            if (!target) {
                continue;
            }
            auto edges = std::make_shared<std::vector<Vertex>>(
                    source.cross_offsets->back());
            std::exception_ptr error;
            std::atomic<bool> failed{false};
            const auto& ids = source.segment->ids;
            const auto& offsets = *source.cross_offsets;
#pragma omp parallel if (ids.size() > 100)
            {
                std::unique_ptr<DistanceComputer> distance;
                VisitedTable* visited = nullptr;
                try {
                    distance.reset(storage_.get_distance_computer());
                    visited = &VisitedTable::get_reusable(
                            target->ids.size(),
                            target->graph.use_visited_hashset);
                } catch (...) {
                    omp_capture_exception(error, [&] { failed = true; });
                }
#pragma omp for schedule(static)
                for (size_t local = 0; local < ids.size(); ++local) {
                    if (failed.load(std::memory_order_relaxed)) {
                        continue;
                    }
                    try {
                        SegmentDistanceComputer qdis(*distance, target->ids);
                        qdis.set_query(storage_.get_xb() + ids[local] * d);
                        auto links = std::span(*edges).subspan(
                                offsets[local],
                                offsets[local + 1] - offsets[local]);
                        target->graph.find_external_neighbors(
                                qdis,
                                source.segment->graph.levels[local] - 1,
                                degree,
                                *visited,
                                links);
                        for (auto& neighbor : links) {
                            if (neighbor >= 0) {
                                neighbor = target->ids[neighbor];
                            }
                        }
                    } catch (...) {
                        omp_capture_exception(error, [&] { failed = true; });
                    }
                }
            }
            if (error) {
                std::rethrow_exception(error);
            }
            source.cross_edges[side] = std::move(edges);
        }
    }
}

void IndexHNSWSegmentedFlat::add(idx_t n, const float* x) {
    add_points(n, x, {}, {});
}

void IndexHNSWSegmentedFlat::add_with_labels(
        idx_t n,
        const float* x,
        const std::vector<LabelSet>& labels) {
    FAISS_THROW_IF_NOT(n >= 0 && static_cast<size_t>(n) == labels.size());
    add_points(n, x, labels, {});
}

void IndexHNSWSegmentedFlat::add_with_range(
        idx_t n,
        const float* x,
        std::span<const double> values,
        const std::vector<LabelSet>& labels) {
    FAISS_THROW_IF_NOT_MSG(
            range_, "Configure range before adding numeric values");
    FAISS_THROW_IF_NOT(n >= 0 && static_cast<size_t>(n) == values.size());
    FAISS_THROW_IF_NOT(labels.empty() || labels.size() == values.size());
    add_points(n, x, labels, values);
}

void IndexHNSWSegmentedFlat::add_points(
        idx_t n,
        const float* x,
        const std::vector<LabelSet>& labels,
        std::span<const double> values) {
    FAISS_THROW_IF_NOT(
            n >= 0 &&
            n <= std::numeric_limits<HNSW::storage_idx_t>::max() - ntotal);
    if (n == 0) {
        return;
    }
    FAISS_THROW_IF_NOT(x && efConstruction > 0);

    const idx_t old_size = ntotal;
    const idx_t new_size = old_size + n;
    FAISS_THROW_IF_NOT(
            static_cast<size_t>(new_size) <=
            std::numeric_limits<size_t>::max() / storage_.code_size);
    struct Addition {
        idx_t id;
        size_t membership;
    };
    std::vector<std::vector<Addition>> dense_additions;
    std::vector<std::pair<Label, Addition>> sparse_additions;
    std::vector<Label> new_labels;
    std::vector<size_t> new_offsets;
    new_offsets.reserve(n);
    LabelSet normalized;
    for (idx_t i = 0; i < n; ++i) {
        if (!labels.empty()) {
            normalized = labels[i];
        }
        normalize(normalized);
        for (Label label : normalized) {
            const Addition addition{old_size + i, new_labels.size()};
            if (label < dense_label_limit_) {
                if (label >= dense_additions.size()) {
                    dense_additions.resize(static_cast<size_t>(label) + 1);
                }
                dense_additions[label].push_back(addition);
            } else {
                sparse_additions.emplace_back(label, addition);
            }
            new_labels.push_back(label);
        }
        new_offsets.push_back(point_labels_.size() + new_labels.size());
    }
    std::stable_sort(
            sparse_additions.begin(),
            sparse_additions.end(),
            [](const auto& a, const auto& b) { return a.first < b.first; });

    std::vector<HNSW::storage_idx_t> merged_order;
    if (!new_labels.empty()) {
        const auto new_labels_at = [&](idx_t id) -> std::span<const Label> {
            if (id < old_size) {
                return labels_at(id);
            }
            const size_t i = id - old_size;
            const size_t lo =
                    i == 0 ? point_labels_.size() : new_offsets[i - 1];
            return std::span(new_labels)
                    .subspan(lo - point_labels_.size(), new_offsets[i] - lo);
        };
        std::vector<HNSW::storage_idx_t> new_order;
        for (idx_t id = old_size; id < new_size; ++id) {
            if (!new_labels_at(id).empty()) {
                new_order.push_back(id);
            }
        }
        std::ranges::sort(new_order, labels_less, new_labels_at);
        merged_order.reserve(label_set_order_.size() + new_order.size());
        std::ranges::merge(
                label_set_order_,
                new_order,
                std::back_inserter(merged_order),
                labels_less,
                new_labels_at,
                new_labels_at);
    }

    levels_.reserve(new_size);
    point_offsets_.reserve(static_cast<size_t>(new_size) + 1);
    point_labels_.reserve(point_labels_.size() + new_labels.size());
    point_local_ids_.reserve(point_labels_.size() + new_labels.size());

    // Stage touched graphs because adding a vertex may rewrite earlier edges.
    // Segment payloads are immutable after publication, so clones and
    // untouched labels can share them without copying adjacency lists.
    const auto previous_rng = level_sampler_.rng;
    Segments staged;
    Segments merged;
    std::vector<const Segment*> label_table;
    std::vector<int> new_levels;
    std::vector<HNSW::storage_idx_t> new_local_ids(new_labels.size());
    new_levels.reserve(n);
    auto new_range = range_ ? std::make_shared<RangeData>(*range_) : nullptr;
    std::vector<std::vector<Addition>> range_additions;
    if (new_range) {
        new_range->values.resize(
                new_size, std::numeric_limits<double>::quiet_NaN());
        new_range->bucket_by_id.resize(new_size, -1);
        new_range->local_by_id.resize(new_size, -1);
    }
    if (!values.empty()) {
        range_additions.resize(new_range->buckets.size());
        const auto old_order_size = new_range->order.size();
        for (idx_t i = 0; i < n; ++i) {
            FAISS_THROW_IF_NOT_MSG(
                    std::isfinite(values[i]), "Numeric values must be finite");
            const idx_t id = old_size + i;
            const size_t bucket = new_range->bucket_of(values[i]);
            new_range->values[id] = values[i];
            new_range->bucket_by_id[id] = bucket;
            new_range->order.push_back(id);
            range_additions[bucket].push_back({id, static_cast<size_t>(id)});
        }
        const auto value_of = [&](Vertex id) { return new_range->values[id]; };
        const auto added = new_range->order.begin() + old_order_size;
        std::ranges::stable_sort(added, new_range->order.end(), {}, value_of);
        std::ranges::inplace_merge(new_range->order, added, {}, value_of);
    }
    try {
        for (idx_t i = 0; i < n; ++i) {
            new_levels.push_back(level_sampler_.random_level());
        }
        storage_.add(n, x);

        const auto build_segment = [&](Label label,
                                       const Segment* existing,
                                       const auto& additions,
                                       const auto& get_addition,
                                       auto& local_ids) {
            auto segment = existing ? std::make_shared<Segment>(*existing)
                                    : std::make_shared<Segment>(label, M_);
            const size_t n0 = segment->ids.size();
            auto& graph = segment->graph;
            graph.is_similarity = is_similarity_metric(metric_type);
            graph.efConstruction = efConstruction;
            segment->ids.reserve(n0 + additions.size());
            graph.levels.reserve(n0 + additions.size());
            for (const auto& element : additions) {
                const auto& [id, membership] = get_addition(element);
                local_ids[membership] = segment->ids.size();
                segment->ids.push_back(id);
                // Reuse the same height in every label graph for this point.
                graph.levels.push_back(new_levels[id - old_size] + 1);
            }
            hnsw_add_vertices_deterministic(
                    graph,
                    n0,
                    additions.size(),
                    d,
                    /*init_level0=*/true,
                    /*keep_max_size_level0=*/false,
                    /*preset_levels=*/true,
                    verbose,
                    [&] {
                        return new OwnedSegmentDistanceComputer(
                                std::unique_ptr<DistanceComputer>(
                                        storage_.get_distance_computer()),
                                segment->ids);
                    },
                    [&](DistanceComputer& distance, HNSW::storage_idx_t id) {
                        distance.set_query(
                                storage_.get_xb() + segment->ids[id] * d);
                    });
            return segment;
        };

        const auto unchanged = [](const Addition& addition) -> const Addition& {
            return addition;
        };
        for (size_t label = 0; label < dense_additions.size(); ++label) {
            if (!dense_additions[label].empty()) {
                staged.push_back(build_segment(
                        label,
                        find_segment(label),
                        dense_additions[label],
                        unchanged,
                        new_local_ids));
            }
        }
        const auto sparse = std::span(sparse_additions);
        for (size_t lo = 0; lo < sparse.size();) {
            size_t hi = lo + 1;
            while (hi < sparse.size() && sparse[hi].first == sparse[lo].first) {
                ++hi;
            }
            staged.push_back(build_segment(
                    sparse[lo].first,
                    find_segment(sparse[lo].first),
                    sparse.subspan(lo, hi - lo),
                    [](const auto& item) -> const Addition& {
                        return item.second;
                    },
                    new_local_ids));
            lo = hi;
        }

        merged.reserve(segments_.size() + staged.size());
        auto old = segments_.begin();
        for (auto& updated : staged) {
            while (old != segments_.end() && (*old)->label < updated->label) {
                merged.push_back(*old++);
            }
            if (old != segments_.end() && (*old)->label == updated->label) {
                ++old;
            }
            merged.push_back(std::move(updated));
        }
        merged.insert(merged.end(), old, segments_.end());
        label_table = make_label_table(merged);
        if (!range_additions.empty()) {
            std::vector<uint8_t> touched(range_additions.size());
            for (size_t b = 0; b < range_additions.size(); ++b) {
                if (range_additions[b].empty()) {
                    continue;
                }
                auto& bucket = new_range->buckets[b];
                bucket.segment = build_segment(
                        b,
                        bucket.segment.get(),
                        range_additions[b],
                        unchanged,
                        new_range->local_by_id);
                if (new_range->cross_degree > 0) {
                    set_cross_offsets(bucket, new_range->cross_degree);
                }
                touched[b] = 1;
            }
            build_cross_edges(*new_range, touched);
        }
    } catch (...) {
        storage_.codes.resize(old_size * storage_.code_size);
        storage_.ntotal = old_size;
        level_sampler_.rng = previous_rng;
        throw;
    }

    segments_.swap(merged);
    segments_by_label_.swap(label_table);
    levels_.insert(levels_.end(), new_levels.begin(), new_levels.end());
    point_offsets_.insert(
            point_offsets_.end(), new_offsets.begin(), new_offsets.end());
    point_labels_.insert(
            point_labels_.end(), new_labels.begin(), new_labels.end());
    point_local_ids_.insert(
            point_local_ids_.end(), new_local_ids.begin(), new_local_ids.end());
    if (!new_labels.empty()) {
        label_set_order_.swap(merged_order);
    }
    range_ = std::move(new_range);
    ntotal = new_size;
}

namespace {

using Vertex = HNSW::storage_idx_t;

struct SearchNode {
    Vertex id;
    float distance;
};

struct SearchScratch {
    std::vector<uint16_t> marks;
    uint16_t generation = 0;
    std::vector<SearchNode> frontier;
    std::vector<SearchNode> best;
    std::vector<SearchNode> carried;
    std::vector<SearchNode> seeds;

    void next_layer() {
        // Reserve two more marks per layer for rejected and bridged IDs.
        if (generation > std::numeric_limits<uint16_t>::max() - 5) {
            std::fill(marks.begin(), marks.end(), 0);
            generation = 1;
        } else {
            generation += 3;
        }
        frontier.clear();
        best.clear();
    }
};

template <class Better>
void replace_worst(
        std::vector<SearchNode>& heap,
        SearchNode node,
        Better better) {
    size_t p = 0;
    size_t child = 1;
    while (child < heap.size()) {
        if (child + 1 < heap.size() && better(heap[child], heap[child + 1])) {
            ++child;
        }
        if (!better(node, heap[child])) {
            break;
        }
        heap[p] = heap[child];
        p = child;
        child = 2 * p + 1;
    }
    heap[p] = node;
}

} // namespace

template <class C>
void IndexHNSWSegmentedFlat::search_segments(
        const SearchPlan& plan,
        const std::vector<Label>& query_labels,
        const FilterExpression* expression,
        const SearchParametersHNSWSegmented& params,
        idx_t n,
        const float* x,
        idx_t k,
        float* distances,
        idx_t* labels) const {
    const auto& segments = plan.labels;
    const bool accept_all = !params.sel &&
            (expression ? expression->is_disjunction()
                        : params.mode == HNSWSegmentFilterMode::Any);
    const auto accepts = [&](Vertex id) {
        if (params.sel && !params.sel->is_member(id)) {
            return false;
        }
        if (expression) {
            const double value = plan.check_range
                    ? range_->values[id]
                    : std::numeric_limits<double>::quiet_NaN();
            if (expression->op == FilterExpression::Op::Range) {
                return expression->matches({}, value);
            }
            return expression->matches(labels_at(id), value);
        }
        if (params.mode == HNSWSegmentFilterMode::Any) {
            return true;
        }
        const auto labels = labels_at(id);
        return params.mode == HNSWSegmentFilterMode::Equal
                ? std::ranges::equal(labels, query_labels)
                : std::ranges::includes(labels, query_labels);
    };

    std::vector<Vertex> seed_ids;
    bool exhaustive = false;
    const size_t cutoff = std::max<size_t>(
            k,
            std::clamp<size_t>(
                    4 * static_cast<size_t>(params.efSearch), 128, 2048));
    if (plan.check_range) {
        size_t cover_size = 0;
        for (const auto* segment : segments) {
            cover_size += segment->ids.size();
        }
        for (auto ids : plan.range_postings) {
            cover_size += ids.size();
        }
        exhaustive = cover_size <= cutoff;
        if (exhaustive) {
            const auto collect = [&](const auto& ids) {
                for (Vertex id : ids) {
                    if (accepts(id)) {
                        seed_ids.push_back(id);
                    }
                }
            };
            for (const auto* segment : segments) {
                collect(segment->ids);
            }
            for (auto ids : plan.range_postings) {
                collect(ids);
            }
        }
    }
    if (!expression && params.mode == HNSWSegmentFilterMode::Equal &&
        !segments.empty()) {
        const auto group = std::ranges::equal_range(
                label_set_order_,
                std::span<const Label>(query_labels),
                labels_less,
                [&](Vertex id) { return labels_at(id); });
        // A small equality group is cheaper to score directly. Larger
        // groups provide uniformly spaced, already-matching graph starts.
        exhaustive = group.size() <= cutoff;
        if (exhaustive) {
            for (Vertex id : group) {
                if (!params.sel || params.sel->is_member(id)) {
                    seed_ids.push_back(id);
                }
            }
        } else {
            const size_t count = std::min<size_t>(group.size(), 16);
            for (size_t i = 0; i < count; ++i) {
                const Vertex id = group.begin()[i * group.size() / count];
                if (!params.sel || params.sel->is_member(id)) {
                    seed_ids.push_back(id);
                }
            }
        }
    }
    if (!exhaustive) {
        const auto collect_starts = [&](const Segment& segment,
                                        const auto& postings,
                                        bool value_ordered) {
            const Vertex id = segment.ids[segment.graph.entry_point];
            if (accept_all || accepts(id)) {
                seed_ids.push_back(id);
            }
            if (!accept_all &&
                !(!expression && params.mode == HNSWSegmentFilterMode::Equal &&
                  !seed_ids.empty())) {
                // A strict filter can reject the graph entry or split the
                // graph. Take a few matching starts from the postings.
                const size_t count = std::max<idx_t>(k, 8);
                if (value_ordered) {
                    const size_t initial = seed_ids.size();
                    const size_t samples = std::min(count, postings.size());
                    for (size_t i = 0; i < samples; ++i) {
                        const size_t pos = samples == 1
                                ? 0
                                : i * (postings.size() - 1) / (samples - 1);
                        const Vertex point = postings[pos];
                        if (point != id && accepts(point)) {
                            seed_ids.push_back(point);
                        }
                    }
                    if (seed_ids.size() != initial) {
                        return;
                    }
                }
                size_t found = 0;
                for (idx_t point : postings) {
                    if (point != id && accepts(point)) {
                        seed_ids.push_back(point);
                        if (++found == count) {
                            break;
                        }
                    }
                }
            }
        };
        for (const Segment* segment : segments) {
            collect_starts(*segment, segment->ids, false);
        }
        for (auto ids : plan.range_postings) {
            const auto bucket = range_->bucket_by_id[ids.front()];
            collect_starts(*range_->buckets[bucket].segment, ids, true);
        }
    }
    if (!exhaustive || plan.check_range) {
        std::sort(seed_ids.begin(), seed_ids.end());
        seed_ids.erase(
                std::unique(seed_ids.begin(), seed_ids.end()), seed_ids.end());
    }
    if (seed_ids.empty()) {
        std::fill_n(distances, n * k, C::neutral());
        std::fill_n(labels, n * k, -1);
        return;
    }
    if (!exhaustive) {
        std::sort(seed_ids.begin(), seed_ids.end(), [&](Vertex a, Vertex b) {
            return levels_[a] != levels_[b] ? levels_[a] > levels_[b] : a < b;
        });
    }
    const int max_level = exhaustive ? 0 : levels_[seed_ids.front()];
    const size_t beam = std::min<size_t>(
            segments.size() +
                    std::ranges::count(plan.active_buckets, uint8_t{1}),
            8);
    const size_t ef = std::min<idx_t>(
            ntotal, exhaustive ? k : std::max<idx_t>(params.efSearch, k));
    const int* const neighbor_counts =
            level_sampler_.cum_nneighbor_per_level.data();

    // Small OR expressions avoid allocating a table. Large expressions use a
    // direct lookup for their dense labels and sorted lookup for sparse labels.
    std::vector<const Segment*> active;
    auto sparse_begin = segments.end();
    if (segments.size() > 2) {
        sparse_begin = std::lower_bound(
                segments.begin(),
                segments.end(),
                dense_label_limit_,
                [](const Segment* segment, size_t limit) {
                    return segment->label < limit;
                });
        if (sparse_begin != segments.begin()) {
            active.resize(
                    static_cast<size_t>((*std::prev(sparse_begin))->label) + 1);
            for (auto it = segments.begin(); it != sparse_begin; ++it) {
                active[(*it)->label] = *it;
            }
        }
    }
    const auto active_segment = [&](Label label) -> const Segment* {
        if (label < active.size()) {
            return active[label];
        }
        if (label < dense_label_limit_) {
            return nullptr;
        }
        const auto it = std::lower_bound(
                sparse_begin,
                segments.end(),
                label,
                [](const Segment* segment, Label value) {
                    return segment->label < value;
                });
        return it != segments.end() && (*it)->label == label ? *it : nullptr;
    };

    // C compares worst first (larger distance or smaller similarity).
    const auto better = [](const SearchNode& a, const SearchNode& b) {
        return C::cmp2(b.distance, a.distance, b.id, a.id);
    };
    const auto worse = [&](const SearchNode& a, const SearchNode& b) {
        return better(b, a);
    };

    std::exception_ptr error;
    std::atomic<bool> failed{false};
    const auto run_worker = [&](bool parallel) {
        thread_local SearchScratch scratch;
        std::unique_ptr<DistanceComputer> distance;
        HNSWStats stats;
        try {
            distance.reset(storage_.get_distance_computer());
            if (!exhaustive &&
                scratch.marks.size() < static_cast<size_t>(ntotal)) {
                scratch.marks.resize(ntotal, 0);
            }
            scratch.frontier.reserve(ef);
            scratch.best.reserve(ef);
            scratch.carried.reserve(beam);
            scratch.seeds.resize(seed_ids.size());
        } catch (...) {
            omp_capture_exception(error, [&] { failed = true; });
        }

        const auto search_one = [&]<bool Strict, size_t FewSegments>(
                                        idx_t query) {
            distance->set_query(x + query * d);
            size_t s = 0;
            if (exhaustive) {
                for (; s + 4 <= seed_ids.size(); s += 4) {
                    const Vertex a = seed_ids[s], b = seed_ids[s + 1];
                    const Vertex c = seed_ids[s + 2], d = seed_ids[s + 3];
                    float d0, d1, d2, d3;
                    distance->distances_batch_4(a, b, c, d, d0, d1, d2, d3);
                    scratch.seeds[s] = {a, d0};
                    scratch.seeds[s + 1] = {b, d1};
                    scratch.seeds[s + 2] = {c, d2};
                    scratch.seeds[s + 3] = {d, d3};
                }
            }
            for (; s < seed_ids.size(); ++s) {
                const Vertex id = seed_ids[s];
                scratch.seeds[s] = {id, (*distance)(id)};
            }
            stats.ndis += seed_ids.size();
            scratch.carried.clear();
            size_t next_seed = 0;
            auto& frontier = scratch.frontier;
            auto& best = scratch.best;
            for (int level = max_level; level >= 0; --level) {
                scratch.next_layer();
                const size_t width = level == 0 ? ef : std::min(ef, beam);
                const auto add = [&](SearchNode node, bool seed) {
                    const bool competitive =
                            best.size() < width || better(node, best.front());
                    if (competitive) {
                        if (best.size() < width) {
                            best.push_back(node);
                            std::push_heap(best.begin(), best.end(), better);
                        } else {
                            replace_worst(best, node, better);
                        }
                    }
                    // Put every eligible entry into the shared frontier.
                    if (!exhaustive && (seed || competitive)) {
                        frontier.push_back(node);
                        std::push_heap(frontier.begin(), frontier.end(), worse);
                    }
                };
                const auto add_seed = [&](SearchNode node) {
                    if (exhaustive) {
                        add(node, false);
                    } else if (scratch.marks[node.id] != scratch.generation) {
                        scratch.marks[node.id] = scratch.generation;
                        add(node, true);
                    }
                };
                for (const auto node : scratch.carried) {
                    add_seed(node);
                }
                if (level == 0) {
                    // Preserve access to components from every label, even if
                    // their entry was not among the best upper-layer routes.
                    for (const auto node : scratch.seeds) {
                        add_seed(node);
                    }
                } else {
                    while (next_seed < scratch.seeds.size() &&
                           levels_[scratch.seeds[next_seed].id] >= level) {
                        add_seed(scratch.seeds[next_seed++]);
                    }
                }

                constexpr size_t two_hop_limit = 16;
                constexpr size_t three_hop_limit = 32;
                const uint16_t visited = scratch.generation;
                const uint16_t rejected = visited + 1;
                const uint16_t bridged = visited + 2;
                size_t steps = 0;
                const size_t step_limit = std::max(width, frontier.size());
                while (!frontier.empty()) {
                    const auto current = frontier.front();
                    if (params.check_relative_distance
                                ? (best.size() == width &&
                                   better(best.front(), current))
                                : steps == step_limit) {
                        break;
                    }
                    std::pop_heap(frontier.begin(), frontier.end(), worse);
                    frontier.pop_back();
                    ++steps;
                    Vertex pending[4];
                    int count = 0;
                    size_t admitted = 0;
                    Vertex bridges[three_hop_limit];
                    size_t bridge_count = 0;
                    const auto visit = [&](Vertex id, size_t bridge_limit) {
                        auto& mark = scratch.marks[id];
                        if constexpr (Strict) {
                            if (mark < visited) {
                                mark = accepts(id) ? visited : rejected;
                                if (mark != visited) {
                                    if (bridge_count < bridge_limit) {
                                        bridges[bridge_count++] = id;
                                        mark = bridged;
                                    }
                                    return;
                                }
                            } else {
                                if (mark == rejected &&
                                    bridge_count < bridge_limit) {
                                    bridges[bridge_count++] = id;
                                    mark = bridged;
                                }
                                return;
                            }
                        } else {
                            if (mark == visited) {
                                return;
                            }
                            mark = visited;
                        }

                        ++admitted;
                        pending[count++] = id;
                        if (count == 4) {
                            float d0, d1, d2, d3;
                            distance->distances_batch_4(
                                    pending[0],
                                    pending[1],
                                    pending[2],
                                    pending[3],
                                    d0,
                                    d1,
                                    d2,
                                    d3);
                            add({pending[0], d0}, false);
                            add({pending[1], d1}, false);
                            add({pending[2], d2}, false);
                            add({pending[3], d3}, false);
                            stats.ndis += 4;
                            count = 0;
                        }
                    };
                    const auto expand_labels = [&](Vertex point,
                                                   size_t bridge_limit) {
                        const size_t begin = point_offsets_[point];
                        const size_t end = point_offsets_[point + 1];
                        for (size_t slot = begin; slot < end; ++slot) {
                            const Label label = point_labels_[slot];
                            const Segment* segment;
                            if constexpr (FewSegments == 1) {
                                segment = label == segments[0]->label
                                        ? segments[0]
                                        : nullptr;
                            } else if constexpr (FewSegments == 2) {
                                segment = label == segments[0]->label
                                        ? segments[0]
                                        : label == segments[1]->label
                                        ? segments[1]
                                        : nullptr;
                            } else {
                                segment = active_segment(label);
                            }
                            if (!segment) {
                                continue;
                            }
                            const auto& graph = segment->graph;
                            const size_t offset =
                                    graph.offsets[point_local_ids_[slot]];
                            const auto* edges = graph.neighbors.data() + offset;
                            const auto* ids = segment->ids.data();
                            for (int e = neighbor_counts[level];
                                 e < neighbor_counts[level + 1];
                                 ++e) {
                                const Vertex local = edges[e];
                                if (local < 0) {
                                    break;
                                }
                                visit(ids[local], bridge_limit);
                            }
                            if constexpr (FewSegments == 1) {
                                break;
                            }
                        }
                    };
                    const auto expand = [&](Vertex point, size_t bridge_limit) {
                        if (!segments.empty()) {
                            expand_labels(point, bridge_limit);
                        }
                        if (plan.active_buckets.empty() ||
                            range_->bucket_by_id[point] < 0) {
                            return;
                        }
                        const size_t own = range_->bucket_by_id[point];
                        const Vertex local = range_->local_by_id[point];
                        const auto& bucket = range_->buckets[own];
                        if (plan.active_buckets[own]) {
                            const auto& segment = *bucket.segment;
                            size_t first, last;
                            segment.graph.neighbor_range(
                                    local, level, &first, &last);
                            for (size_t i = first; i < last; ++i) {
                                const Vertex neighbor =
                                        segment.graph.neighbors[i];
                                if (neighbor < 0) {
                                    break;
                                }
                                visit(segment.ids[neighbor], bridge_limit);
                            }
                        }
                        for (size_t side = 0; side < 2; ++side) {
                            const size_t target = side == 0 ? own - 1 : own + 1;
                            if (target >= plan.active_buckets.size() ||
                                !plan.active_buckets[target]) {
                                continue;
                            }
                            for (Vertex neighbor :
                                 cross_neighbors(bucket, local, level, side)) {
                                if (neighbor < 0) {
                                    break;
                                }
                                visit(neighbor, bridge_limit);
                            }
                        }
                    };
                    expand(current.id,
                           Strict && level == 0 ? two_hop_limit : 0);
                    if constexpr (Strict) {
                        // In a sparse induced graph, inspect rejected
                        // neighbors as bridges without scoring or queuing
                        // them. Each rejected node is expanded at most once.
                        size_t used = 0;
                        if (admitted < 4) {
                            const size_t direct_count = bridge_count;
                            for (; used < direct_count; ++used) {
                                expand(bridges[used],
                                       admitted < 4 ? three_hop_limit : 0);
                            }
                            if (admitted < 4) {
                                for (; used < bridge_count; ++used) {
                                    expand(bridges[used], 0);
                                }
                            }
                            stats.nhops += used;
                        }
                        for (; used < bridge_count; ++used) {
                            scratch.marks[bridges[used]] = rejected;
                        }
                    }
                    for (int i = 0; i < count; ++i) {
                        add({pending[i], (*distance)(pending[i])}, false);
                    }
                    stats.ndis += count;

                    // The current worst retained distance only improves. Lazy
                    // eviction keeps the fast binary heap bounded without an
                    // indexed queue or a linear minimum scan on each pop.
                    if (params.bounded_queue &&
                        frontier.size() > 2 * width + seed_ids.size()) {
                        std::erase_if(frontier, [&](const SearchNode& node) {
                            return better(best.front(), node);
                        });
                        std::make_heap(frontier.begin(), frontier.end(), worse);
                    }
                }
                stats.nhops += steps;
                if (level > 0) {
                    scratch.carried.assign(best.begin(), best.end());
                }
            }
            ++stats.n1;
            stats.n2 += frontier.empty();

            const size_t size = std::min<size_t>(k, best.size());
            std::partial_sort(
                    best.begin(), best.begin() + size, best.end(), better);
            float* out_distances = distances + query * k;
            idx_t* out_labels = labels + query * k;
            for (size_t i = 0; i < size; ++i) {
                out_distances[i] = best[i].distance;
                out_labels[i] = best[i].id;
            }
            std::fill(out_distances + size, out_distances + k, C::neutral());
            std::fill(out_labels + size, out_labels + k, -1);
        };

        const auto run = [&](idx_t i) {
            if (failed.load(std::memory_order_relaxed)) {
                return;
            }
            try {
                const auto run = [&]<bool Strict>() {
                    if (segments.size() == 1) {
                        search_one.template operator()<Strict, 1>(i);
                    } else if (segments.size() == 2) {
                        search_one.template operator()<Strict, 2>(i);
                    } else {
                        search_one.template operator()<Strict, 0>(i);
                    }
                };
                if (accept_all) {
                    run.template operator()<false>();
                } else {
                    run.template operator()<true>();
                }
            } catch (...) {
                omp_capture_exception(error, [&] { failed = true; });
            }
        };
        if (parallel) {
#pragma omp for schedule(guided)
            for (idx_t i = 0; i < n; ++i) {
                run(i);
            }
        } else {
            run(0);
        }
        hnsw_stats.combine_atomic(stats);
    };
    if (n == 1) {
        run_worker(false);
    } else {
#pragma omp parallel
        run_worker(true);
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
    SearchPlan plan;
    auto& selected = plan.labels;
    if (!filter->filter_expression.empty()) {
        FAISS_THROW_IF_NOT_MSG(
                filter->labels.empty(),
                "Specify either labels or a filter expression");
        expression.emplace(
                FilterExpression::Parser{filter->filter_expression}.parse());
        plan.check_range = expression->has_range();
        FAISS_THROW_IF_NOT_MSG(
                !plan.check_range || range_,
                "Configure range before searching numeric intervals");
        const auto sources = expression->navigation_sources(
                [&](const FilterExpression& leaf) -> FilterExpression::Source {
                    if (leaf.op == FilterExpression::Op::Label) {
                        return {find_segment(leaf.label), {}};
                    }
                    return {nullptr,
                            range_->matching_ids(
                                    leaf.bounds[0], leaf.bounds[1])};
                });
        for (const auto& source : sources) {
            if (source.label_segment) {
                selected.push_back(source.label_segment);
                continue;
            }
            if (plan.active_buckets.empty()) {
                plan.active_buckets.resize(range_->buckets.size());
            }
            // Values sorted in scalar order are also in bucket order. Slice
            // out each actual nonempty intersection for seeding and scans.
            auto ids = source.range_ids;
            while (!ids.empty()) {
                const auto bucket = range_->bucket_by_id[ids.front()];
                const auto end =
                        std::ranges::partition_point(ids, [&](Vertex id) {
                            return range_->bucket_by_id[id] == bucket;
                        });
                const size_t count = end - ids.begin();
                plan.active_buckets[bucket] = 1;
                plan.range_postings.push_back(ids.first(count));
                ids = ids.subspan(count);
            }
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
            const auto* segment = find_segment(label);
            if (!segment) {
                if (require_all) {
                    selected.clear();
                    break;
                }
                continue;
            }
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
                plan,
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
                plan,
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
    const auto* segment = find_segment(label);
    const auto labels = labels_at(id);
    const auto slot = std::lower_bound(labels.begin(), labels.end(), label);
    if (!segment || slot == labels.end() || *slot != label) {
        return {};
    }

    size_t begin, end;
    segment->graph.neighbor_range(
            point_local_ids_[point_offsets_[id] + (slot - labels.begin())],
            level,
            &begin,
            &end);
    std::vector<idx_t> result;
    for (size_t i = begin; i < end && segment->graph.neighbors[i] >= 0; ++i) {
        result.push_back(segment->ids[segment->graph.neighbors[i]]);
    }
    return result;
}

std::span<const IndexHNSWSegmentedFlat::Vertex> IndexHNSWSegmentedFlat::
        cross_neighbors(
                const RangeBucket& bucket,
                Vertex local,
                int level,
                size_t side) const {
    if (!bucket.cross_edges[side]) {
        return {};
    }
    const size_t degree = range_->cross_degree;
    const size_t offset = (*bucket.cross_offsets)[local] + level * degree;
    return std::span(*bucket.cross_edges[side]).subspan(offset, degree);
}

std::vector<idx_t> IndexHNSWSegmentedFlat::range_neighbors(
        idx_t id,
        int level,
        size_t target) const {
    if (level < 0 || level > point_level(id) || !range_ ||
        range_->bucket_by_id[id] < 0 || target >= range_->buckets.size()) {
        return {};
    }
    const size_t own = range_->bucket_by_id[id];
    const Vertex local = range_->local_by_id[id];
    const auto& bucket = range_->buckets[own];
    std::vector<idx_t> result;
    if (target == own) {
        const auto& segment = *bucket.segment;
        size_t first, last;
        segment.graph.neighbor_range(local, level, &first, &last);
        for (size_t i = first; i < last && segment.graph.neighbors[i] >= 0;
             ++i) {
            result.push_back(segment.ids[segment.graph.neighbors[i]]);
        }
    } else if (target + 1 == own || target == own + 1) {
        for (Vertex neighbor :
             cross_neighbors(bucket, local, level, target > own)) {
            if (neighbor < 0) {
                break;
            }
            result.push_back(neighbor);
        }
    }
    return result;
}

void IndexHNSWSegmentedFlat::reset() {
    auto empty_range = range_
            ? make_range_data(range_->cuts, range_->cross_degree)
            : nullptr;
    storage_.reset();
    level_sampler_.rng = RandomGenerator(12345);
    levels_.clear();
    point_offsets_.resize(1);
    point_labels_.clear();
    point_local_ids_.clear();
    label_set_order_.clear();
    segments_by_label_.clear();
    segments_.clear();
    range_ = std::move(empty_range);
    ntotal = 0;
}

} // namespace faiss
