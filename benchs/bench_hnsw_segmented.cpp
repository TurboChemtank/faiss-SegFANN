#include <faiss/IndexHNSWSegmented.h>
#include <faiss/impl/FaissException.h>
#include <faiss/index_io.h>
#include <omp.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using faiss::idx_t;
using faiss::IndexHNSWSegmentedFlat;
using Mode = faiss::HNSWSegmentFilterMode;
using LabelSet = std::vector<faiss::HNSWSegmentLabel>;
using Clock = std::chrono::steady_clock;
namespace fs = std::filesystem;

template <class T>
std::vector<T> read_bin(const fs::path& path, uint32_t& rows, uint32_t& columns) {
    std::ifstream input(path, std::ios::binary);
    input.read(reinterpret_cast<char*>(&rows), sizeof(rows));
    input.read(reinterpret_cast<char*>(&columns), sizeof(columns));
    if (!input || !rows || !columns) {
        throw std::runtime_error("invalid header in " + path.string());
    }
    std::vector<T> values(static_cast<size_t>(rows) * columns);
    input.read(reinterpret_cast<char*>(values.data()), values.size() * sizeof(T));
    if (!input) {
        throw std::runtime_error("invalid payload in " + path.string());
    }
    return values;
}

std::vector<LabelSet> read_labels(const fs::path& path, size_t count) {
    std::ifstream input(path);
    std::vector<LabelSet> rows;
    rows.reserve(count);
    std::string line;
    while (std::getline(input, line)) {
        LabelSet labels;
        size_t start = 0;
        for (;;) {
            const auto end = line.find(',', start);
            labels.push_back(std::stoul(line.substr(start, end - start)));
            if (end == std::string::npos) {
                break;
            }
            start = end + 1;
        }
        std::sort(labels.begin(), labels.end());
        labels.erase(std::unique(labels.begin(), labels.end()), labels.end());
        rows.push_back(std::move(labels));
    }
    if (rows.size() != count) {
        throw std::runtime_error("label count mismatch in " + path.string());
    }
    return rows;
}

int thread_count() {
    int threads = 0;
#pragma omp parallel
    {
#pragma omp single
        threads = omp_get_num_threads();
    }
    return threads;
}

struct Measurements {
    double seconds;
    double recall;
    double average_us;
    double p50_us;
    double p95_us;
    double p99_us;
    double p999_us;
    double average_distances;
    size_t short_queries;
};

Measurements measure(
        const IndexHNSWSegmentedFlat& index,
        Mode mode,
        const std::vector<float>& queries,
        const std::vector<LabelSet>& filters,
        const std::vector<std::string>& expressions,
        const std::vector<LabelSet>& point_labels,
        const std::vector<uint32_t>& truth,
        size_t count,
        uint32_t k,
        int ef,
        bool bounded) {
    std::vector<idx_t> ids(count * k);
    std::vector<float> distances(count * k);
    std::vector<double> times(count);
    std::exception_ptr error;
    std::atomic<bool> failed{false};
    faiss::hnsw_stats.reset();
    const auto started = Clock::now();
#pragma omp parallel
    {
        faiss::SearchParametersHNSWSegmented params;
        params.mode = mode;
        params.efSearch = ef;
        params.bounded_queue = bounded;
#pragma omp for schedule(dynamic, 16)
        for (size_t i = 0; i < count; ++i) {
            if (failed.load(std::memory_order_relaxed)) {
                continue;
            }
            try {
                const size_t row = i * filters.size() / count;
                const auto before = Clock::now();
                if (expressions.empty()) {
                    params.labels = filters[row];
                } else {
                    params.filter_expression = expressions[row];
                }
                index.search(
                        1,
                        queries.data() + row * index.d,
                        k,
                        distances.data() + i * k,
                        ids.data() + i * k,
                        &params);
                times[i] = std::chrono::duration<double, std::micro>(Clock::now() - before)
                                   .count();
            } catch (...) {
                faiss::omp_capture_exception(error, [&] { failed = true; });
            }
        }
    }
    const double seconds = std::chrono::duration<double>(Clock::now() - started).count();
    faiss::omp_rethrow_if_exception(error);
    double sum = 0;
    size_t hits = 0, valid_truth = 0, short_queries = 0;
    for (size_t i = 0; i < count; ++i) {
        sum += times[i];
        const size_t row = i * filters.size() / count;
        const uint32_t* expected = truth.data() + row * k;
        const auto& query_labels = filters[row];
        const idx_t* result = ids.data() + i * k;
        for (uint32_t j = 0; j < k; ++j) {
            valid_truth += expected[j] < static_cast<uint64_t>(index.ntotal);
            const idx_t id = result[j];
            if (id >= 0) {
                const auto& labels = point_labels.at(id);
                const bool eligible = [&] {
                    if (mode == Mode::Equal) {
                        return labels == query_labels;
                    }
                    const auto has_label = [&](auto label) {
                        return std::binary_search(labels.begin(), labels.end(), label);
                    };
                    if (mode == Mode::Any) {
                        return std::any_of(query_labels.begin(), query_labels.end(), has_label);
                    }
                    return std::all_of(query_labels.begin(), query_labels.end(), has_label);
                }();
                if (!eligible || std::find(result, result + j, id) != result + j) {
                    throw std::runtime_error("invalid search result at query " + std::to_string(row));
                }
                hits += std::find(expected, expected + k, id) != expected + k;
            }
        }
        short_queries += ids[(i + 1) * k - 1] < 0;
    }
    std::sort(times.begin(), times.end());
    const auto percentile = [&](double p) {
        return times[std::min(count - 1, static_cast<size_t>(count * p))];
    };
    return {seconds,
            static_cast<double>(hits) / valid_truth,
            sum / count,
            percentile(0.5),
            percentile(0.95),
            percentile(0.99),
            percentile(0.999),
            static_cast<double>(faiss::hnsw_stats.ndis) / count,
            short_queries};
}

void search(
        const fs::path& data,
        const fs::path& index_path,
        const std::string& filter_name,
        size_t sample_size,
        bool bounded,
        const std::vector<int>& widths) {
    const Mode mode = filter_name == "or" ? Mode::Any
            : filter_name == "and"       ? Mode::All
                                         : Mode::Equal;
    if (filter_name != "or" && filter_name != "and" && filter_name != "equal") {
        throw std::runtime_error("unknown filter " + filter_name);
    }
    const auto started = Clock::now();
    auto opened = faiss::read_index_up(index_path.c_str());
    auto& index = dynamic_cast<const IndexHNSWSegmentedFlat&>(*opened);
    const auto load_seconds = std::chrono::duration<double>(Clock::now() - started).count();

    uint32_t rows = 0, dimension = 0, truth_rows = 0, k = 0;
    const auto queries = read_bin<float>(data / ("query_" + filter_name + ".bin"), rows, dimension);
    const auto filters = read_labels(data / ("query_" + filter_name + ".txt"), rows);
    const auto truth = read_bin<uint32_t>(data / ("gt_" + filter_name + ".bin"), truth_rows, k);
    if (dimension != static_cast<uint32_t>(index.d) || truth_rows != rows || k != 10) {
        throw std::runtime_error("query and ground truth metadata mismatch");
    }
    const auto point_labels = read_labels(data / "labels.txt", index.ntotal);
    std::vector<std::string> expressions;
    if (mode != Mode::Equal) {
        const char separator = mode == Mode::Any ? '|' : '&';
        expressions.reserve(filters.size());
        for (const auto& labels : filters) {
            std::string expression;
            for (const auto label : labels) {
                if (!expression.empty()) {
                    expression += separator;
                }
                expression += std::to_string(label);
            }
            expressions.push_back(std::move(expression));
        }
    }

    const size_t count = sample_size == 0 ? rows : std::min<size_t>(rows, sample_size);
    std::cerr << "mode=" << filter_name << " threads=" << thread_count()
              << " queries=" << count << '/' << rows << " index_load_s=" << load_seconds
              << " bounded=" << bounded << " filter_api="
              << (expressions.empty() ? "equal" : "expression") << std::endl;
    measure(index, mode, queries, filters, expressions, point_labels, truth,
            std::min<size_t>(count, 1024), k, widths.front(), bounded);

    std::cout << "mode,queries,efSearch,bounded,recall_at_10,qps,search_s,mean_us,p50_us,p95_us,p99_us,p999_us,avg_distances,short_queries"
              << std::endl;
    for (const int ef : widths) {
        auto result = measure(index, mode, queries, filters, expressions, point_labels,
                              truth, count, k, ef, bounded);
        std::cout << std::fixed << std::setprecision(6) << filter_name << ',' << count << ','
                  << ef << ',' << bounded << ',' << result.recall << ',' << count / result.seconds
                  << ',' << result.seconds << ',' << result.average_us << ',' << result.p50_us
                  << ',' << result.p95_us << ',' << result.p99_us << ',' << result.p999_us
                  << ',' << result.average_distances << ',' << result.short_queries << std::endl;
    }
}

} // namespace

int main(int argc, char** argv) {
    try {
        omp_set_dynamic(0);
        omp_set_num_threads(16);
        if (argc >= 8 && std::string(argv[1]) == "search") {
            std::vector<int> widths;
            for (int i = 7; i < argc; ++i) {
                widths.push_back(std::stoi(argv[i]));
            }
            search(argv[2], argv[3], argv[4], std::stoul(argv[5]), std::stoi(argv[6]) != 0, widths);
        } else {
            throw std::runtime_error(
                    "usage: benchmark search DATA INDEX MODE SAMPLE BOUNDED EF...");
        }
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
