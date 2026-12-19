#pragma once

namespace ppcpp {

/** ONNX Runtime graph optimization level. */
enum class GraphOptimization {
    DISABLED, // Disable all optimizations.
    BASIC,    // Enable basic optimizations.
    EXTENDED, // Enable extended optimizations.
    ALL       // Enable all optimizations.
};

/** ONNX Runtime execution mode. */
enum class ExecutionMode {
    SEQUENTIAL, // Run operators sequentially on one thread.
    PARALLEL    // Run independent operators in parallel.
};

/** Configuration for an ONNX Runtime inference session. */
struct ModelConfig {
    int intra_op_num_threads = 6; // Threads used inside operators; must be > 0.
    int inter_op_num_threads = 1; // Threads used across operators; must be > 0.

    GraphOptimization graph_optimization = GraphOptimization::ALL; // Graph optimization level.
    ExecutionMode execution_mode = ExecutionMode::SEQUENTIAL;      // Execution mode.

    bool enable_cpu_mem_arena = true; // Enable the CPU memory arena.
    bool enable_mem_pattern = true;   // Enable memory pattern planning.
};

} // namespace ppcpp
