#pragma once

namespace ppcpp {

enum class GraphOptimization {
    DISABLED,
    BASIC,
    EXTENDED,
    ALL
};

enum class ExecutionMode {
    SEQUENTIAL,
    PARALLEL
};

struct ModelConfig {
    int intra_op_num_threads = 6;
    int inter_op_num_threads = 1;

    GraphOptimization graph_optimization = GraphOptimization::ALL;
    ExecutionMode execution_mode = ExecutionMode::SEQUENTIAL;

    bool enable_cpu_mem_arena = true;
    bool enable_mem_pattern = true;
};

} // namespace ppcpp
