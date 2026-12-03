/*
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <initializer_list>
#include <limits>
#include <random>
#include <string>

#include <faiss/IndexHNSWSegmented.h>
#include <faiss/clone_index.h>
#include <faiss/impl/FaissException.h>
#include <faiss/impl/IDSelector.h>
#include <faiss/impl/io.h>
#include <faiss/impl/zerocopy_io.h>
#include <faiss/index_io.h>

namespace {

using namespace faiss;
using Mode = HNSWSegmentFilterMode;
using LabelSet = std::vector<HNSWSegmentLabel>;

TEST(HNSWSegmented, SearchesDisjointAndOverlappingSegmentsTogether) {
    constexpr auto sparse = std::numeric_limits<HNSWSegmentLabel>::max();
    const std::array vectors{0.f, 2.f, 5.f, 9.f, 11.f};
    IndexHNSWSegmentedFlat index(1, 4);
    index.add_with_labels(3, vectors.data(), {{0}, {1}, {0, 1}});
    index.add_with_labels(2, vectors.data() + 3, {{sparse}, {63}});

    SearchParametersHNSWSegmented params;
    params.filter_expression = "0 | 1 | 63 | 4294967295";
    params.efSearch = 8;
    constexpr float query = 0.f;
    std::array<float, 5> distances;
    std::array<idx_t, 5> ids;
    hnsw_stats.reset();
    index.search(1, &query, ids.size(), distances.data(), ids.data(), &params);
    EXPECT_EQ(ids, (std::array<idx_t, 5>{0, 1, 2, 3, 4}));
    EXPECT_EQ(hnsw_stats.n1, 1);

    auto copy = std::unique_ptr<Index>(clone_index(&index));
    index.reset();
    copy->search(1, &query, ids.size(), distances.data(), ids.data(), &params);
    EXPECT_EQ(ids, (std::array<idx_t, 5>{0, 1, 2, 3, 4}));
}

TEST(HNSWSegmented, EdgesRespectLabelsAtEveryLevel) {
    constexpr int count = 512;
    std::vector<float> vectors(count);
    std::vector<LabelSet> point_labels(count, {100});
    for (idx_t id = 0; id < count; ++id) {
        vectors[id] = static_cast<float>(id);
        if (id % 2 == 0) {
            point_labels[id].push_back(200);
        }
    }
    IndexHNSWSegmentedFlat index(1, 4);
    index.add_with_labels(count, vectors.data(), point_labels);

    int shared_upper_segments = 0;
    for (idx_t id = 0; id < count; ++id) {
        for (int layer = 0; layer <= index.point_level(id); ++layer) {
            const auto common = index.neighbors(id, layer, 100);
            const auto even = index.neighbors(id, layer, 200);
            EXPECT_LE(common.size(), layer == 0 ? 8 : 4);
            EXPECT_LE(even.size(), layer == 0 ? 8 : 4);
            for (idx_t neighbor : common) {
                EXPECT_GE(index.point_level(neighbor), layer);
            }
            for (idx_t neighbor : even) {
                EXPECT_EQ(neighbor % 2, 0);
                EXPECT_GE(index.point_level(neighbor), layer);
            }
            if (id % 2 != 0) {
                EXPECT_TRUE(even.empty());
            } else if (
                    layer > 0 && !common.empty() && !even.empty() &&
                    common != even) {
                ++shared_upper_segments;
            }
        }
    }
    EXPECT_GT(shared_upper_segments, 0);
    EXPECT_TRUE(index.neighbors(0, index.point_level(0) + 1, 200).empty());

    IndexHNSWSegmentedFlat single_label(1, 4);
    single_label.add_with_labels(
            count, vectors.data(), std::vector<LabelSet>(count, {100}));
    for (idx_t id = 0; id < count; ++id) {
        EXPECT_EQ(index.point_level(id), single_label.point_level(id));
    }
}

TEST(HNSWSegmented, NestedFilterExpressions) {
    constexpr auto max_label = std::numeric_limits<HNSWSegmentLabel>::max();
    constexpr std::array vectors{0.f, 1.f, 2.f, 3.f, 4.f, 5.f, 6.f};
    IndexHNSWSegmentedFlat index(1, 4);
    index.add_with_labels(
            vectors.size(),
            vectors.data(),
            {{3}, {1, 3}, {2, 3}, {1, 2, 3}, {1, 2}, {max_label}, {}});

    SearchParametersHNSWSegmented params;
    std::array<float, vectors.size()> distances{};
    std::array<idx_t, vectors.size()> ids{};
    const auto search = [&] {
        index.search(
                1,
                vectors.data(),
                ids.size(),
                distances.data(),
                ids.data(),
                &params);
    };
    const auto check = [&](const std::string& expression,
                           std::initializer_list<idx_t> expected) {
        params.filter_expression = expression;
        search();
        std::vector<idx_t> padded(expected);
        padded.resize(ids.size(), -1);
        EXPECT_EQ(std::vector<idx_t>(ids.begin(), ids.end()), padded)
                << expression;
    };

    for (bool bounded : {true, false}) {
        params.bounded_queue = bounded;
        check("(1 | 2) & 3", {1, 2, 3});
        check("1 | 2 & 3", {1, 2, 3, 4});
        check(" (1 & 2) | (2 & 3) ", {2, 3, 4});
        check("(1, 999) & 3", {1, 3});
        check("(1 & 999) | 4294967295", {5});
        check("3 & (998 | 999)", {});
        IDSelectorRange selector(2, 5);
        params.sel = &selector;
        check("(1 | 2) & 3", {2, 3});
        params.sel = nullptr;
    }

    for (const char* invalid :
         {" ", "1 &", "(1 | 2", "1 2", "1 || 2", "4294967296"}) {
        params.filter_expression = invalid;
        EXPECT_THROW(search(), FaissException) << invalid;
    }
    params.filter_expression = "(1 | 2) & 3";
    params.labels = {1};
    EXPECT_THROW(search(), FaissException);
}

TEST(HNSWSegmented, SearchAndRoundTrip) {
    // z-query distances have distinct order for both L2 and inner product.
    const std::array vectors{0.f, 1.f, 3.f, 6.f, 9.f, 15.f, 20.f};
    const std::vector<LabelSet> labels{
            {1}, {1, 2, 1}, {2}, {3, 2, 1}, {3}, {2, 1}, {}};
    constexpr size_t k = 8;
    for (auto metric : {METRIC_L2, METRIC_INNER_PRODUCT}) {
        IndexHNSWSegmentedFlat index(1, 4, metric);
        index.add_with_labels(
                3,
                vectors.data(),
                std::vector<LabelSet>(labels.begin(), labels.begin() + 3));
        index.add_with_labels(
                3,
                vectors.data() + 3,
                std::vector<LabelSet>(labels.begin() + 3, labels.end() - 1));
        index.add(1, vectors.data() + 6);

        const std::array queries{2.25f, 4.25f};
        const auto check = [&](const Index& candidate,
                               SearchParametersHNSWSegmented* params,
                               std::vector<idx_t> expected_ids) {
            std::array<float, k * 2> distances;
            std::array<idx_t, k * 2> ids;
            candidate.search(
                    queries.size(),
                    queries.data(),
                    k,
                    distances.data(),
                    ids.data(),
                    params);
            for (size_t i = 0; i < queries.size(); ++i) {
                const auto distance = [&](idx_t id) {
                    const float diff = queries[i] - vectors[id];
                    return metric == METRIC_L2 ? diff * diff
                                               : queries[i] * vectors[id];
                };
                std::sort(
                        expected_ids.begin(),
                        expected_ids.end(),
                        [&](idx_t a, idx_t b) {
                            return metric == METRIC_L2
                                    ? distance(a) < distance(b)
                                    : distance(a) > distance(b);
                        });
                for (size_t j = 0; j < expected_ids.size(); ++j) {
                    EXPECT_EQ(ids[i * k + j], expected_ids[j]);
                    EXPECT_FLOAT_EQ(
                            distances[i * k + j], distance(expected_ids[j]));
                }
                for (size_t j = expected_ids.size(); j < k; ++j) {
                    EXPECT_EQ(ids[i * k + j], -1);
                }
            }
        };

        SearchParametersHNSWSegmented params;
        params.labels = {2, 1, 2};
        check(index, &params, {0, 1, 2, 3, 5});
        params.mode = Mode::All;
        check(index, &params, {1, 3, 5});
        params.mode = Mode::Equal;
        check(index, &params, {1, 5});

        // External selectors use global IDs even when each segment uses
        // a different ordering of the subset of IDs.
        IDSelectorRange selector(2, 4);
        params.sel = &selector;
        params.mode = Mode::Any;
        check(index, &params, {2, 3});
        params.sel = nullptr;
        params.labels = {1, 999};
        check(index, &params, {0, 1, 3, 5});
        params.mode = Mode::All;
        check(index, &params, {});
        params.labels = {999};
        params.mode = Mode::Any;
        check(index, &params, {});
        check(index, nullptr, {0, 1, 2, 3, 4, 5, 6});

        VectorIOWriter writer;
        write_index(&index, &writer);
        VectorIOReader reader;
        reader.data = writer.data;
        auto loaded = read_index_up(&reader);
        ZeroCopyIOReader zero_copy_reader(
                writer.data.data(), writer.data.size());
        auto loaded_via_zero_copy = read_index_up(&zero_copy_reader);
        std::unique_ptr<Index> cloned(clone_index(&index));
        params.labels = {1, 2};
        params.mode = Mode::Equal;
        check(*loaded, &params, {1, 5});
        check(*cloned, &params, {1, 5});
        check(*loaded_via_zero_copy, &params, {1, 5});
        params.labels.clear();
        params.filter_expression = "(1 | 2) & 3";
        check(*loaded, &params, {3});
        params.filter_expression.clear();
        params.labels = {1, 2};

        auto* editable = dynamic_cast<IndexHNSWSegmentedFlat*>(
                loaded_via_zero_copy.get());
        ASSERT_NE(editable, nullptr);
        editable->add_with_labels(1, vectors.data(), {{1, 2}});
        EXPECT_EQ(editable->ntotal, index.ntotal + 1);

        auto* loaded_graph =
                dynamic_cast<IndexHNSWSegmentedFlat*>(loaded.get());
        ASSERT_NE(loaded_graph, nullptr);
        const std::vector<float> suffix(25, 11.f);
        const std::vector<LabelSet> suffix_labels(suffix.size(), {1, 2});
        loaded_graph->add_with_labels(
                suffix.size(), suffix.data(), suffix_labels);
        index.add_with_labels(suffix.size(), suffix.data(), suffix_labels);
        for (idx_t id = 0; id < index.ntotal; ++id) {
            EXPECT_EQ(loaded_graph->point_level(id), index.point_level(id));
            for (int level = 0; level <= index.point_level(id); ++level) {
                EXPECT_EQ(
                        loaded_graph->neighbors(id, level, 1),
                        index.neighbors(id, level, 1));
            }
        }
        loaded_graph->reset();
        EXPECT_EQ(loaded_graph->ntotal, 0);
        check(*loaded_graph, &params, {});
    }
}

} // namespace
