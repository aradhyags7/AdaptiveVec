/**
 * AdaptiveVec Phase 0 Native C++ Test Suite
 * Validates algorithmic correctness, concurrency safety, numerical precision,
 * metric parity, edge cases, and memory accounting.
 */

#include "adaptive_hnsw.hpp"
#include "budget_allocator.hpp"
#include "auto_calibrator.hpp"
#include <iostream>
#include <vector>
#include <random>
#include <cassert>
#include <cmath>
#include <thread>
#include <atomic>
#include <algorithm>

using namespace adaptivevec;

static int g_tests_passed = 0;
static int g_tests_total = 0;

#define TEST_ASSERT(cond, msg) \
    do { \
        if (!(cond)) { \
            std::cerr << "[-] ASSERTION FAILED: " << msg << " (" << __FILE__ << ":" << __LINE__ << ")" << std::endl; \
            std::exit(1); \
        } \
    } while(0)

#define RUN_TEST(fn) \
    do { \
        g_tests_total++; \
        std::cout << "[TEST " << g_tests_total << "] Running " #fn " ... " << std::flush; \
        fn(); \
        g_tests_passed++; \
        std::cout << "PASSED" << std::endl; \
    } while(0)

// 1. Metric implementations across scalar and SIMD paths + odd dimensions
void test_metrics_parity_scalar_vs_simd() {
    std::mt19937 rng(12345);
    std::uniform_real_distribution<float> dist(-10.0f, 10.0f);

    std::vector<size_t> test_dims = {1, 7, 16, 64, 65, 127, 128, 384, 768};
    for (size_t d : test_dims) {
        std::vector<float> a(d);
        std::vector<float> b(d);
        for (size_t i = 0; i < d; ++i) {
            a[i] = dist(rng);
            b[i] = dist(rng);
        }

        // Exact scalar L2
        float scalar_l2 = 0.0f;
        for (size_t i = 0; i < d; ++i) {
            float diff = a[i] - b[i];
            scalar_l2 += diff * diff;
        }
        scalar_l2 = std::sqrt(scalar_l2);

        // Native l2_distance (AVX2/FMA with scalar fallback tail)
        float native_l2 = l2_distance(a.data(), b.data(), d);
        float err_l2 = std::abs(scalar_l2 - native_l2);
        TEST_ASSERT(err_l2 < 1e-4f * (scalar_l2 + 1.0f), "L2 distance parity failed for dim=" + std::to_string(d));

        // Scalar Cosine
        float dot = 0.0f, n_a = 0.0f, n_b = 0.0f;
        for (size_t i = 0; i < d; ++i) {
            dot += a[i] * b[i];
            n_a += a[i] * a[i];
            n_b += b[i] * b[i];
        }
        float denom = std::sqrt(n_a) * std::sqrt(n_b);
        float scalar_cos = 1.0f - (denom > 1e-10f ? dot / denom : 0.0f);

        // Native cosine_distance
        float native_cos = cosine_distance(a.data(), b.data(), d);
        float err_cos = std::abs(scalar_cos - native_cos);
        TEST_ASSERT(err_cos < 1e-4f, "Cosine distance parity failed for dim=" + std::to_string(d));
    }
}

// 2. Deterministic level generation (SplitMix64)
void test_deterministic_level_generation() {
    PolicyConfig cfg;
    cfg.global_seed = 42;
    cfg.use_deterministic_level_hash = true;

    AdaptiveHNSWIndex index1(32, SpaceType::L2, true, cfg);
    AdaptiveHNSWIndex index2(32, SpaceType::L2, true, cfg);

    for (tableint node_id = 0; node_id < 1000; ++node_id) {
        int l1 = index1.generate_node_level(node_id);
        int l2 = index2.generate_node_level(node_id);
        TEST_ASSERT(l1 == l2, "Deterministic level mismatch between independent index instances at node_id=" + std::to_string(node_id));
        TEST_ASSERT(l1 >= 0, "Node level must be non-negative");
    }

    // Level distribution check: level 0 should dominate
    int l0_count = 0;
    for (tableint node_id = 0; node_id < 10000; ++node_id) {
        if (index1.generate_node_level(node_id) == 0) l0_count++;
    }
    // Theoretical expectation for m_l = 1/ln(16) ~ 0.36 is ~ 93.75% in layer 0
    TEST_ASSERT(l0_count > 8500 && l0_count < 9800, "Level 0 distribution out of expected statistical bounds: " + std::to_string(l0_count));
}

// 3. Dynamic M(x) computation and Layer-Decoupled scaling bounds
void test_dynamic_m_efc_bounds() {
    NodeParams np;
    np.m = 16;
    np.ef_construction = 120;
    
    // Layer 0 scaling disabled
    int m0 = np.get_m_for_layer(0, true, 0.75f, 4);
    TEST_ASSERT(m0 == 16, "Layer 0 M must equal base M");

    // Upper layer scaling with lambda = 0.75, min = 4
    int m1 = np.get_m_for_layer(1, true, 0.75f, 4); // 16 * 0.75 = 12
    TEST_ASSERT(m1 == 12, "Layer 1 M expected 12, got " + std::to_string(m1));

    int m2 = np.get_m_for_layer(2, true, 0.75f, 4); // 16 * 0.5625 = 9
    TEST_ASSERT(m2 == 9, "Layer 2 M expected 9, got " + std::to_string(m2));

    int m5 = np.get_m_for_layer(5, true, 0.75f, 4); // Clamped to min_m = 4
    TEST_ASSERT(m5 == 4, "Layer 5 M expected clamp to 4, got " + std::to_string(m5));
}

// 4. Quantization fidelity: SQ8 and SQ4 encode/decode fidelity
void test_quantization_fidelity() {
    const size_t dim = 64;
    const size_t n_samples = 1000;
    std::vector<float> data(n_samples * dim);
    std::mt19937 rng(999);
    std::normal_distribution<float> norm(0.0f, 2.0f);
    for (size_t i = 0; i < data.size(); ++i) data[i] = norm(rng);

    // Test SQ8
    ScalarQuantizer sq8(dim);
    sq8.train(data.data(), n_samples);
    TEST_ASSERT(sq8.is_trained, "SQ8 training failed");

    std::vector<uint8_t> code8(dim);
    std::vector<float> reconstructed8(dim);
    sq8.encode(&data[0], code8.data());
    sq8.decode(code8.data(), reconstructed8.data());

    float max_err8 = 0.0f;
    for (size_t d = 0; d < dim; ++d) {
        float err = std::abs(data[d] - reconstructed8[d]);
        if (err > max_err8) max_err8 = err;
    }
    // 256 quantization bins over ~12 std devs range gives ~ 0.1 max error
    TEST_ASSERT(max_err8 < 0.2f, "SQ8 reconstruction error too high: " + std::to_string(max_err8));

    // Test SQ4
    ScalarQuantizer4Bit sq4(dim);
    sq4.train(data.data(), n_samples);
    TEST_ASSERT(sq4.is_trained, "SQ4 training failed");

    size_t packed_dim = (dim + 1) / 2;
    std::vector<uint8_t> code4(packed_dim);
    std::vector<float> reconstructed4(dim);
    sq4.encode(&data[0], code4.data());
    sq4.decode(code4.data(), reconstructed4.data());

    float max_err4 = 0.0f;
    for (size_t d = 0; d < dim; ++d) {
        float err = std::abs(data[d] - reconstructed4[d]);
        if (err > max_err4) max_err4 = err;
    }
    // 16 bins gives ~ 1.0 max error
    TEST_ASSERT(max_err4 < 1.5f, "SQ4 reconstruction error too high: " + std::to_string(max_err4));
}

// 5. Tombstones, neighborhood healing, atomic in-degrees, and synchronized blocking compaction
void test_tombstone_healing_and_compaction() {
    const size_t dim = 16;
    const size_t n_samples = 300;
    std::vector<float> data(n_samples * dim);
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    for (size_t i = 0; i < data.size(); ++i) data[i] = dist(rng);

    PolicyConfig cfg;
    AdaptiveHNSWIndex index(dim, SpaceType::L2, true, cfg);
    for (size_t i = 0; i < n_samples; ++i) {
        index.insert(&data[i * dim]);
    }
    TEST_ASSERT(index.num_elements == n_samples, "Index count mismatch");
    TEST_ASSERT(index.get_active_count() == n_samples, "Active count mismatch before deletion");

    // Delete 50 nodes
    for (tableint id = 10; id < 60; ++id) {
        index.delete_vector(id);
    }
    TEST_ASSERT(index.num_deleted.load() == 50, "Deleted count mismatch");
    TEST_ASSERT(index.get_active_count() == n_samples - 50, "Active count mismatch after deletion");

    // Search should never return a deleted node
    for (size_t q = 0; q < 20; ++q) {
        auto res = index.search(&data[q * dim], 10, 32);
        for (const auto& c : res) {
            TEST_ASSERT(c.id < 10 || c.id >= 60, "Search returned a tombstoned node: " + std::to_string(c.id));
        }
    }

    // Synchronized blocking compaction
    index.compact();
    TEST_ASSERT(index.num_deleted.load() == 0, "num_deleted must be 0 after compaction");
    TEST_ASSERT(index.num_elements == n_samples - 50, "num_elements must equal active count after compaction");
    TEST_ASSERT(index.get_active_count() == n_samples - 50, "Active count mismatch after compaction");

    // All node IDs in results must now be < num_elements
    for (size_t q = 0; q < 20; ++q) {
        auto res = index.search(&data[q * dim], 10, 32);
        for (const auto& c : res) {
            TEST_ASSERT(c.id < index.num_elements, "Result ID out of bounds after compaction");
        }
    }
}

// 6. Concurrency correctness: multi-threaded concurrent search and insertion under shared_mutex
void test_concurrency_correctness() {
    const size_t dim = 16;
    AdaptiveHNSWIndex index(dim, SpaceType::L2, false);

    // Pre-insert 100 vectors
    std::mt19937 rng(777);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    for (int i = 0; i < 100; ++i) {
        std::vector<float> v(dim);
        for (size_t d = 0; d < dim; ++d) v[d] = dist(rng);
        index.insert(v.data());
    }

    std::atomic<bool> stop_flag{false};
    std::atomic<uint64_t> search_count{0};

    // Use a finite workload because shared_mutex need not give waiting writers priority.
    constexpr int search_limit = 1000;
    auto reader_fn = [&]() {
        std::mt19937 lrng(std::hash<std::thread::id>{}(std::this_thread::get_id()));
        std::uniform_real_distribution<float> ldist(-1.0f, 1.0f);
        std::vector<float> q(dim);
        for (int query = 0; query < search_limit && !stop_flag.load(std::memory_order_relaxed); ++query) {
            for (size_t d = 0; d < dim; ++d) q[d] = ldist(lrng);
            auto res = index.search(q.data(), 5, 16);
            search_count.fetch_add(1, std::memory_order_relaxed);
        }
    };

    std::vector<std::thread> readers;
    for (int t = 0; t < 4; ++t) readers.emplace_back(reader_fn);

    // Main thread does concurrent insertions
    for (int i = 0; i < 150; ++i) {
        std::vector<float> v(dim);
        for (size_t d = 0; d < dim; ++d) v[d] = dist(rng);
        index.insert(v.data());
    }

    // Trigger compaction during concurrent search
    index.delete_vector(10);
    index.delete_vector(20);
    index.compact();

    // Allow reader threads to execute concurrent queries
    std::this_thread::sleep_for(std::chrono::milliseconds(50));

    stop_flag.store(true, std::memory_order_relaxed);
    for (auto& t : readers) t.join();

    TEST_ASSERT(search_count.load() > 0, "No concurrent searches completed");
    TEST_ASSERT(index.num_elements == 248, "Expected 100 + 150 - 2 = 248 elements");
}

// 7. Memory accounting accuracy and Configuration A vs B
void test_memory_breakdown() {
    const size_t dim = 32;
    const size_t n_samples = 200;
    std::vector<float> data(n_samples * dim, 0.5f);

    AdaptiveHNSWIndex index(dim, SpaceType::L2, true);
    for (size_t i = 0; i < n_samples; ++i) {
        index.insert(&data[i * dim]);
    }

    MemoryBreakdown mb1 = index.get_memory_breakdown();
    TEST_ASSERT(mb1.resident_fp32_bytes >= n_samples * dim * sizeof(float), "Resident FP32 memory under-reported");
    TEST_ASSERT(mb1.graph_adjacency_bytes > 0, "Graph adjacency bytes must be > 0");
    TEST_ASSERT(mb1.per_node_metadata_bytes > 0, "Per-node metadata bytes must be > 0");
    TEST_ASSERT(mb1.process_working_set_bytes > 0, "OS Working set must be > 0");
    TEST_ASSERT(mb1.total_owned_bytes > mb1.resident_fp32_bytes, "Total owned must include graph and metadata");

    // Quantize to SQ8 (Configuration B: Quantized with resident FP32)
    index.quantize_vectors(true, false);
    MemoryBreakdown mb2 = index.get_memory_breakdown();
    TEST_ASSERT(mb2.allocated_quantized_capacity_bytes >= n_samples * dim * sizeof(uint8_t), "Quantized capacity not recorded");
    TEST_ASSERT(mb2.resident_fp32_bytes == mb1.resident_fp32_bytes, "Resident FP32 should remain in Config B");

    // Drop raw vectors (Configuration A: Pure quantized storage)
    index.drop_raw_vectors();
    MemoryBreakdown mb3 = index.get_memory_breakdown();
    TEST_ASSERT(mb3.resident_fp32_bytes == 0, "Resident FP32 must be 0 after drop_raw_vectors()");
    TEST_ASSERT(mb3.allocated_quantized_capacity_bytes > 0, "Quantized capacity must remain after drop_raw_vectors()");
}

// 8. Boundary conditions: empty graph, single vector, duplicates, k > N
void test_boundary_conditions() {
    const size_t dim = 8;
    AdaptiveHNSWIndex index(dim, SpaceType::L2, false);

    std::vector<float> q(dim, 1.0f);
    // Empty search
    auto res_empty = index.search(q.data(), 10, 16);
    TEST_ASSERT(res_empty.empty(), "Empty index search must return empty result");

    // Single vector
    index.insert(q.data());
    auto res_single = index.search(q.data(), 10, 16);
    TEST_ASSERT(res_single.size() == 1, "Single element index search must return exactly 1 candidate");
    TEST_ASSERT(res_single[0].id == 0, "Candidate ID must be 0");
    TEST_ASSERT(res_single[0].dist == 0.0f, "Distance to self must be 0");

    // Duplicate vectors
    for (int i = 0; i < 20; ++i) {
        index.insert(q.data()); // insert identical vectors
    }
    TEST_ASSERT(index.num_elements == 21, "Duplicate vector insert count mismatch");
    auto res_dups = index.search(q.data(), 10, 32);
    TEST_ASSERT(res_dups.size() == 10, "Search on duplicate vectors must return k elements");

    // k > num_elements
    auto res_large_k = index.search(q.data(), 50, 32);
    TEST_ASSERT(res_large_k.size() == 21, "Search with k > N must return exactly N elements");
}

// 9. Bridge-Aware Hubness Regulation & Structural Bridge Estimation
void test_bridge_aware_hubness_regulation() {
    const size_t dim = 16;
    PolicyConfig policy;
    policy.enable_hubness_regulation = true;
    policy.enable_bridge_aware = true;
    policy.hubness_mu = 0.15f;
    policy.bridge_alpha = 1.0f;
    policy.bridge_estimator = 0; // Clustering coefficient

    AdaptiveHNSWIndex index(dim, SpaceType::L2, true, policy);

    // Create 2 distinct clusters: Cluster 1 around -4.0, Cluster 2 around +4.0
    // And 10 transit bridge points near 0.0
    std::mt19937 rng(42);
    std::normal_distribution<float> noise(0.0f, 0.2f);

    std::vector<float> data;
    // 50 points in Cluster 1
    for (int i = 0; i < 50; ++i) {
        for (size_t d = 0; d < dim; ++d) {
            data.push_back(-4.0f + noise(rng));
        }
    }
    // 10 bridge points
    for (int i = 0; i < 10; ++i) {
        for (size_t d = 0; d < dim; ++d) {
            data.push_back(0.0f + noise(rng));
        }
    }
    // 50 points in Cluster 2
    for (int i = 0; i < 50; ++i) {
        for (size_t d = 0; d < dim; ++d) {
            data.push_back(4.0f + noise(rng));
        }
    }

    size_t total_points = 110;
    index.batch_insert(data.data(), total_points, 2);

    TEST_ASSERT(index.num_elements == total_points, "Total points mismatch");
    
    // Check bridge scores
    float avg_b = index.get_average_bridge_score();
    TEST_ASSERT(avg_b >= 0.0f && avg_b <= 1.0f, "Average bridge score out of [0, 1]");

    // Verify bridge preservation ratio
    float b_ratio = index.get_bridge_preservation_ratio(0.3f);
    TEST_ASSERT(b_ratio > 0.0f, "Bridge preservation ratio must be > 0");

    // Perform queries near Cluster 1, Cluster 2, and Bridge
    std::vector<float> q1(dim, -4.0f);
    auto res1 = index.search(q1.data(), 5, 32);
    TEST_ASSERT(!res1.empty() && res1[0].id < 50, "Nearest neighbor for Cluster 1 query should be in Cluster 1");

    std::vector<float> q2(dim, 4.0f);
    auto res2 = index.search(q2.data(), 5, 32);
    TEST_ASSERT(!res2.empty() && res2[0].id >= 60, "Nearest neighbor for Cluster 2 query should be in Cluster 2");

    std::vector<float> q_bridge(dim, 0.0f);
    auto res_bridge = index.search(q_bridge.data(), 5, 32);
    TEST_ASSERT(!res_bridge.empty() && res_bridge[0].id >= 50 && res_bridge[0].id < 60, "Nearest neighbor for bridge query should be in bridge set");
}

// 10. Phase 2: Mixed-Precision Storage Pools, Knapsack Allocation & Search
void test_mixed_precision_storage_and_search() {
    const size_t dim = 15; // Odd dimension to test sub-byte padding
    const size_t n_samples = 300;
    std::mt19937 rng(1337);
    std::normal_distribution<float> dist(0.0f, 1.0f);

    std::vector<float> data(n_samples * dim);
    for (size_t i = 0; i < n_samples * dim; ++i) data[i] = dist(rng);

    PolicyConfig cfg;
    cfg.m_base = 16;
    cfg.ef_c_base = 64;
    AdaptiveHNSWIndex index(dim, SpaceType::L2, true, cfg);
    index.batch_insert(data.data(), n_samples, 2);

    TEST_ASSERT(!index.is_mixed_precision_active(), "Mixed precision should be inactive before allocation");

    // Pure quantized / mixed storage mode (drop raw vectors during allocation)
    index.policy.keep_raw_vectors = false;
    auto pdist = index.allocate_mixed_precision(AllocationStrategy::CombinedSensitivity, 0.4);
    TEST_ASSERT(index.is_mixed_precision_active(), "Mixed precision must be active");
    TEST_ASSERT(pdist.n_fp32 + pdist.n_sq8 + pdist.n_sq4 == n_samples, "Total allocated vectors mismatch");
    TEST_ASSERT(pdist.savings_ratio > 0.20, "Expected significant storage savings (>20%) for low-D vectors");

    // Perform search on odd-dimensional mixed-precision index
    std::vector<float> q(dim);
    for (size_t d = 0; d < dim; ++d) q[d] = data[d]; // search 1st vector
    auto res = index.search(q.data(), 5, 32);
    TEST_ASSERT(!res.empty(), "Search on mixed-precision index must return results");
    TEST_ASSERT(res[0].id == 0, "Top candidate should be self query");

    // Verify deletion and compaction with mixed precision pools
    index.delete_vector(0, true);
    TEST_ASSERT(index.get_active_count() == n_samples - 1, "Active count mismatch after deletion");
    index.compact();
    TEST_ASSERT(index.num_elements == n_samples - 1, "Element count mismatch after compaction");
    TEST_ASSERT(index.is_mixed_precision_active(), "Mixed precision must remain active after compaction");

    MemoryBreakdown mb = index.get_memory_breakdown();
    TEST_ASSERT(mb.allocated_quantized_capacity_bytes > 0, "Quantized pool capacity must be recorded");
    TEST_ASSERT(mb.total_owned_bytes > 0, "Total owned bytes must be > 0");
}

void test_phase2_1_numerical_correctness_gates() {
    // 1. Invariant: Quantizers must not be marked trained on 1-vector insertion
    PolicyConfig cfg;
    cfg.enable_sq8 = true;
    cfg.enable_sq4 = true;
    AdaptiveHNSWIndex idx(16, SpaceType::L2, false, cfg);
    std::vector<float> v0(16, 1.0f);
    idx.insert(v0.data());
    TEST_ASSERT(!idx.quantizer.is_trained, "Quantizer must not auto-train on single vector insertion");
    TEST_ASSERT(!idx.quantizer_sq4.is_trained, "Quantizer4Bit must not auto-train on single vector insertion");

    // 2. Invariant: search_beam must respect user ef
    AdaptiveHNSWIndex idx2(16, SpaceType::L2, false);
    std::vector<float> data(50 * 16, 0.5f);
    idx2.batch_insert(data.data(), 50, 2);
    auto pdist = idx2.allocate_mixed_precision(AllocationStrategy::UniformSQ8, 0.25);
    TEST_ASSERT(pdist.n_sq8 == 50, "UniformSQ8 mixed precision allocation count mismatch");
    auto res = idx2.search(data.data(), 10, 16);
    TEST_ASSERT(res.size() == 10, "Search must return exactly k=10 results");
}

void test_streaming_and_healing_after_fp32_purged() {
    size_t dim = 16;
    size_t n_initial = 100;
    AdaptiveHNSWIndex index(dim, SpaceType::L2, false);
    std::mt19937 rng(42);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    std::vector<float> data(n_initial * dim);
    for (auto& x : data) x = dist(rng);

    index.batch_insert(data.data(), n_initial, 2);
    index.policy.keep_raw_vectors = false;
    index.allocate_mixed_precision(AllocationStrategy::UniformSQ8, 0.25);

    // Verify raw data is purged
    TEST_ASSERT(index.data.empty(), "Raw data must be purged");
    TEST_ASSERT(index.is_mixed_precision_active(), "Mixed precision must be active");

    // Streaming insertion of 10 new vectors
    size_t n_stream = 10;
    for (size_t s = 0; s < n_stream; ++s) {
        std::vector<float> v(dim);
        for (auto& x : v) x = dist(rng);
        tableint id = index.insert(v.data());
        TEST_ASSERT(id == (tableint)(n_initial + s), "Streaming ID mismatch");
    }
    TEST_ASSERT(index.num_elements == n_initial + n_stream, "Total elements mismatch after stream");

    // Search for the last streamed vector
    std::vector<float> last_v(dim);
    index.get_vector_reconstructed((tableint)(n_initial + n_stream - 1), last_v.data());
    auto res = index.search(last_v.data(), 5, 32);
    TEST_ASSERT(!res.empty(), "Search after stream must return candidates");

    // 2-hop bridge healing on streamed node
    index.delete_vector((tableint)n_initial, true); // delete streamed node with healing
    TEST_ASSERT(index.get_active_count() == n_initial + n_stream - 1, "Active count mismatch");
    index.compact();
    TEST_ASSERT(index.num_elements == n_initial + n_stream - 1, "Element count mismatch after compaction");
}

void test_sq4_cosine_and_layer_dispatch() {
    size_t dim = 21; // Non-multiple of 16 to exercise both AVX2 and scalar tail paths
    size_t n = 120;
    std::mt19937 rng(123);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    std::vector<float> data(n * dim);
    for (auto& x : data) x = dist(rng);

    PolicyConfig cfg;
    cfg.enable_sq4 = true;
    cfg.keep_raw_vectors = true;
    cfg.enable_rerank = false;
    AdaptiveHNSWIndex idx_cos(dim, SpaceType::Cosine, false, cfg);
    idx_cos.train_quantizer(data.data(), n);
    idx_cos.batch_insert(data.data(), n, 2);

    // Check quantizer asymmetric_cosine_distance parity against decode + cosine_distance
    std::vector<float> reconstructed(dim);
    idx_cos.quantizer_sq4.decode(&idx_cos.quantized_data_sq4[0], reconstructed.data());
    dist_t expected_cos = cosine_distance(&data[5 * dim], reconstructed.data(), dim);
    dist_t actual_cos = idx_cos.quantizer_sq4.asymmetric_cosine_distance(&data[5 * dim], &idx_cos.quantized_data_sq4[0]);
    TEST_ASSERT(std::abs(expected_cos - actual_cos) < 1e-5f, "SQ4 asymmetric_cosine_distance must match reconstructed cosine distance");

    // Verify Cosine SQ4 search does not return L2^2 distances and finds self near the top
    auto res = idx_cos.search(&data[7 * dim], 5, 32);
    TEST_ASSERT(!res.empty(), "Cosine SQ4 search returned empty");
    TEST_ASSERT(res[0].dist >= 0.0f && res[0].dist < 0.25f, "Cosine SQ4 distance out of cosine bounds");
    bool found_self = false;
    for (const auto& c : res) {
        if (c.id == 7) found_self = true;
    }
    TEST_ASSERT(found_self, "Cosine SQ4 search failed to retrieve query vector itself");

    // Verify eval_layer_distance_sq respects use_asym_sq8 when FP32 data is present (Config B)
    PolicyConfig cfg_b;
    cfg_b.enable_sq8 = true;
    cfg_b.enable_rerank = true;
    cfg_b.keep_raw_vectors = true;
    AdaptiveHNSWIndex idx_b(dim, SpaceType::L2, false, cfg_b);
    idx_b.train_quantizer(data.data(), 60);
    idx_b.batch_insert(data.data(), 60, 1);
    for (size_t i = 60; i < 80; ++i) {
        idx_b.insert(&data[i * dim]);
    }
    dist_t exact_l2_sq = l2_sq_distance(&data[10 * dim], &data[3 * dim], dim);
    dist_t fp32_eval = idx_b.eval_layer_distance_sq(&data[10 * dim], 3, false, false);
    dist_t sq8_eval = idx_b.eval_layer_distance_sq(&data[10 * dim], 3, true, false);
    dist_t expected_sq8_eval = idx_b.quantizer.asymmetric_l2_sq_distance(&data[10 * dim], &idx_b.quantized_data[3 * dim]);
    TEST_ASSERT(std::abs(fp32_eval - exact_l2_sq) < 1e-5f, "use_asym_sq8=false must use FP32 when raw vectors exist");
    TEST_ASSERT(std::abs(sq8_eval - expected_sq8_eval) < 1e-5f, "use_asym_sq8=true must use SQ8 ADC");
}

void test_incremental_multi_batch_insert() {
    size_t dim = 16;
    std::mt19937 rng(456);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    std::vector<float> data(600 * dim);
    for (auto& x : data) x = dist(rng);

    PolicyConfig cfg;
    cfg.m_base = 8;
    cfg.ef_c_base = 40;
    AdaptiveHNSWIndex idx(dim, SpaceType::L2, true, cfg);

    // Phase 1: 40 sequential inserts
    for (size_t i = 0; i < 40; ++i) {
        tableint id = idx.insert(&data[i * dim]);
        TEST_ASSERT(id == (tableint)i, "Initial sequential insert ID mismatch");
    }
    // Phase 2: batch_insert crossing seed threshold (40 -> 280)
    idx.batch_insert(&data[40 * dim], 240, 4);
    TEST_ASSERT(idx.num_elements == 280, "num_elements mismatch after first batch_insert");
    TEST_ASSERT(idx.data.size() == 280 * dim, "data size mismatch after first batch_insert");

    // Phase 3: second batch_insert starting above 256 (280 -> 600)
    idx.batch_insert(&data[280 * dim], 320, 4);
    TEST_ASSERT(idx.num_elements == 600, "num_elements mismatch after second batch_insert");
    TEST_ASSERT(idx.data.size() == 600 * dim, "data size mismatch after second batch_insert");

    for (tableint probe : {(tableint)5, (tableint)150, (tableint)550}) {
        auto res = idx.search(&data[probe * dim], 3, 64);
        TEST_ASSERT(!res.empty() && res[0].id == probe, "Multi-batch incremental index failed exact self-lookup");
    }

    // Also test batch_insert when raw vectors are disabled (purged mode)
    PolicyConfig cfg_no_raw;
    cfg_no_raw.enable_sq8 = true;
    cfg_no_raw.keep_raw_vectors = false;
    AdaptiveHNSWIndex idx_no_raw(dim, SpaceType::L2, false, cfg_no_raw);
    idx_no_raw.train_quantizer(data.data(), 100);
    idx_no_raw.batch_insert(data.data(), 100, 4);
    TEST_ASSERT(idx_no_raw.num_elements == 100, "Purged batch_insert count mismatch");
    TEST_ASSERT(idx_no_raw.data.empty(), "Purged batch_insert must not allocate raw FP32 vectors");
    auto res_no_raw = idx_no_raw.search(&data[25 * dim], 5, 32);
    TEST_ASSERT(!res_no_raw.empty(), "Purged batch_insert search returned empty");
}

void test_concurrent_search_insert_delete_and_batch_search() {
    size_t dim = 16;
    size_t n_init = 300;
    size_t n_extra = 200;
    std::mt19937 rng(789);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    std::vector<float> init_data(n_init * dim);
    std::vector<float> extra_data(n_extra * dim);
    for (auto& x : init_data) x = dist(rng);
    for (auto& x : extra_data) x = dist(rng);

    AdaptiveHNSWIndex idx(dim, SpaceType::L2, true);
    idx.batch_insert(init_data.data(), n_init, 4);

    std::atomic<bool> stop_flag{false};
    constexpr size_t search_limit = 1000;
    std::vector<std::thread> readers;
    for (int t = 0; t < 3; ++t) {
        readers.emplace_back([&, t]() {
            for (size_t iter = 0; iter < search_limit && !stop_flag.load(std::memory_order_relaxed); ++iter) {
                const float* q = &init_data[((iter * 7 + t) % n_init) * dim];
                auto r = idx.search(q, 5, 32);
                for (const auto& c : r) {
                    TEST_ASSERT(c.id < n_init + n_extra, "Concurrent search returned out-of-range ID");
                }
                if (iter % 4 == 0) {
                    auto br = idx.batch_search(&init_data[0], 8, 5, 24, 2);
                    TEST_ASSERT(br.size() == 8, "Concurrent batch_search result size mismatch");
                }
            }
        });
    }

    std::thread writer([&]() {
        for (size_t i = 0; i < n_extra; ++i) {
            idx.insert(&extra_data[i * dim]);
            if (i % 5 == 0 && i < n_init) {
                idx.delete_vector((tableint)(i / 2), true);
            }
            if (i == 50) {
                // Force entry point deletion & safe migration under write lock
                idx.delete_vector(idx.enter_point, true);
            }
        }
        stop_flag.store(true, std::memory_order_relaxed);
    });

    writer.join();
    for (auto& th : readers) th.join();

    TEST_ASSERT(idx.num_elements == n_init + n_extra, "Final element count mismatch after concurrent workload");
    auto post_res = idx.batch_search(&extra_data[0], 10, 5, 32, 2);
    TEST_ASSERT(post_res.size() == 10, "Post-concurrency batch_search failed");
}

void test_section2_sla_gates_allocator_and_calibrator() {
    // 1. Multi-round Hare-Niemeyer budget conservation & bounds throw
    std::vector<double> cont = {8.9, 8.9, 8.1, 8.1};
    auto disc = BudgetAllocator::largest_remainder_discretization(cont, 40, 8, 12);
    long long disc_sum = 0;
    for (int v : disc) {
        TEST_ASSERT(v >= 8 && v <= 12, "Discretized degree out of bounds");
        disc_sum += v;
    }
    TEST_ASSERT(disc_sum == 40, "Multi-round Hare-Niemeyer must conserve total budget 40");

    bool threw_impossible = false;
    try {
        BudgetAllocator::largest_remainder_discretization(cont, 100, 8, 12);
    } catch (const std::invalid_argument&) {
        threw_impossible = true;
    }
    TEST_ASSERT(threw_impossible, "Impossible total budget must throw std::invalid_argument");

    // 2. ServingIndexManager compressed-mode payload discipline & Gates 2 / 6
    size_t dim = 16;
    size_t n = 120;
    std::mt19937 rng(909);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    std::vector<float> vecs(n * dim);
    for (auto& x : vecs) x = dist(rng);

    PolicyConfig cfg_sq8;
    cfg_sq8.enable_sq8 = true;
    cfg_sq8.enable_rerank = false;
    cfg_sq8.keep_raw_vectors = false;
    auto base_idx = std::make_shared<AdaptiveHNSWIndex>(dim, SpaceType::L2, false, cfg_sq8);
    base_idx->train_quantizer(vecs.data(), n);
    base_idx->batch_insert(vecs.data(), n, 2);

    ServingIndexManager mgr(base_idx);
    std::vector<float> extra(dim, 0.25f);
    mgr.insert(1000, extra.data());
    std::vector<float> recon(dim, 0.0f);
    TEST_ASSERT(mgr.get_vector(1000, recon.data()), "ServingIndexManager get_vector must reconstruct when raw vectors disabled");
    TEST_ASSERT(mgr.get_manager_overhead_bytes() < 64 * 1024, "Manager must not duplicate raw FP32 payloads when keep_raw_vectors=false");

    // Test Gate 6 compaction loss rejection
    std::vector<float> val_q(vecs.begin(), vecs.begin() + 20 * dim);
    std::vector<std::vector<tableint>> val_gt(20);
    for (size_t q = 0; q < 20; ++q) val_gt[q] = {(tableint)q};

    std::shared_ptr<AdaptiveHNSWIndex> cand = base_idx->clone();
    auto r_gate6 = mgr.evaluate_and_replace(
        cand, val_q.data(), 20, val_gt,
        0.5f, 100.0, 100.0f, 5, 32, 0, {}, {}, true, 0.0020, 1.05 // impossible baseline -> loss > 0.0020
    );
    TEST_ASSERT(r_gate6.status == ReplacementStatus::RejectedSlaViolation, "Gate 6 must reject excessive recall loss vs baseline");

    // Test direct replacement without snapshot_seq syncs labels
    auto cand_small = std::make_shared<AdaptiveHNSWIndex>(dim, SpaceType::L2, true);
    cand_small->batch_insert(vecs.data(), 50, 2);
    auto r_ok = mgr.evaluate_and_replace(cand_small, val_q.data(), 20, val_gt, 0.0f, 0.0, 100.0f, 5, 32);
    TEST_ASSERT(r_ok.status == ReplacementStatus::Success, "Direct replacement should succeed");
    TEST_ASSERT(mgr.get_active_label_count() == 50, "Direct replacement must synchronize label_to_id count");

    // 3. AutoCalibrator default flags & max_construction_time_s enforcement
    CalibrationConstraints c_fast_fail;
    TEST_ASSERT(c_fast_fail.require_conservative_recall == true, "require_conservative_recall must default to true");
    TEST_ASSERT(c_fast_fail.enable_adaptive_geometry == true, "enable_adaptive_geometry must default to true");
    c_fast_fail.target_recall = 0.80f;
    c_fast_fail.max_memory_mb = 50.0;
    c_fast_fail.max_construction_time_s = 1e-9; // Force construction timeout gate
    std::unique_ptr<AdaptiveHNSWIndex> cal_out = nullptr;
    CalibrationReport rep_fail = AutoCalibrator::calibrate(
        vecs.data(), n, dim, SpaceType::L2, val_q.data(), 20, val_gt, c_fast_fail, cal_out, "ConstructionTimeoutTest"
    );
    TEST_ASSERT(rep_fail.status == FeasibilityStatus::InfeasibleWithinSearchSpace, "Tiny construction budget must reject trials");
    bool saw_construction_reject = false;
    for (const auto& t : rep_fail.evaluated_trials) {
        if (t.stage == "Construction" && t.rejection_reason.find("max_construction_time_s") != std::string::npos) {
            saw_construction_reject = true;
            break;
        }
    }
    TEST_ASSERT(saw_construction_reject, "Expected Construction stage rejection citing max_construction_time_s");
}

int main() {
    std::cout << "=================================================================" << std::endl;
    std::cout << "          AdaptiveVec Phase 2 Native C++ Unit Test Suite         " << std::endl;
    std::cout << "=================================================================" << std::endl;

    RUN_TEST(test_metrics_parity_scalar_vs_simd);
    RUN_TEST(test_deterministic_level_generation);
    RUN_TEST(test_dynamic_m_efc_bounds);
    RUN_TEST(test_quantization_fidelity);
    RUN_TEST(test_tombstone_healing_and_compaction);
    RUN_TEST(test_concurrency_correctness);
    RUN_TEST(test_memory_breakdown);
    RUN_TEST(test_boundary_conditions);
    RUN_TEST(test_bridge_aware_hubness_regulation);
    RUN_TEST(test_mixed_precision_storage_and_search);
    RUN_TEST(test_phase2_1_numerical_correctness_gates);
    RUN_TEST(test_streaming_and_healing_after_fp32_purged);
    RUN_TEST(test_sq4_cosine_and_layer_dispatch);
    RUN_TEST(test_incremental_multi_batch_insert);
    RUN_TEST(test_concurrent_search_insert_delete_and_batch_search);
    RUN_TEST(test_section2_sla_gates_allocator_and_calibrator);

    std::cout << "\n=================================================================" << std::endl;
    std::cout << " ALL " << g_tests_passed << "/" << g_tests_total << " PHASE 2 C++ TESTS PASSED SUCCESSFULLY!" << std::endl;
    std::cout << "=================================================================" << std::endl;

    return 0;
}
