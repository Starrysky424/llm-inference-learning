
#include "serving/llama_backend.hpp"

#include <sys/resource.h>

#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#ifndef SERVING_SOURCE_COMMIT
#    define SERVING_SOURCE_COMMIT "unknown"
#endif

#ifndef SERVING_LLAMA_VERSION
#    define SERVING_LLAMA_VERSION "unknown"
#endif

#ifndef SERVING_BUILD_TYPE
#    define SERVING_BUILD_TYPE "unknown"
#endif

#ifndef SERVING_CXX_COMPILER
#    define SERVING_CXX_COMPILER "unknown"
#endif

namespace {

struct BenchmarkConfig {
    std::string model_path;
    std::string prompt = "Explain how a transformer language model generates text.";

    int32_t max_new_tokens = 128;
    int32_t warmup         = 1;
    int32_t repeat         = 5;

    serving::LlamaBackendConfig backend;
    std::string                 csv_path;
};

struct BenchmarkRecord {
    int32_t                        run = 0;
    serving::LlamaGenerationResult result;
};

double get_peak_rss_mb() {
    rusage usage{};

    if (getrusage(RUSAGE_SELF, &usage) != 0) {
        throw std::runtime_error("getrusage failed");
    }

#if defined(__APPLE__)
    return static_cast<double>(usage.ru_maxrss) / (1024.0 * 1024.0);
#else
    // Linux ru_maxrss 的单位是 KB。
    return static_cast<double>(usage.ru_maxrss) / 1024.0;
#endif
}

std::string csv_escape(const std::string & value) {
    std::string result = "\"";

    for (char ch : value) {
        if (ch == '"') {
            result += "\"\"";
        } else {
            result += ch;
        }
    }

    result += "\"";
    return result;
}

int32_t parse_int(const std::string & value, const std::string & name) {
    try {
        return std::stoi(value);
    } catch (...) {
        throw std::invalid_argument("invalid value for " + name);
    }
}

void print_usage(const char * program) {
    std::cerr << "Usage:\n"
              << program << " --model model.gguf [options]\n\n"
              << "Options:\n"
              << "  --prompt TEXT       Prompt text\n"
              << "  --tokens N          Output token limit\n"
              << "  --threads N         CPU threads\n"
              << "  --ctx N             Context size\n"
              << "  --batch N           Batch size\n"
              << "  --warmup N          Warmup runs\n"
              << "  --repeat N          Benchmark runs\n"
              << "  --csv PATH          CSV output path\n";
}

BenchmarkConfig parse_args(int argc, char ** argv) {
    BenchmarkConfig config;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];

        auto require_value = [&]() -> std::string {
            if (i + 1 >= argc) {
                throw std::invalid_argument("missing value for " + arg);
            }

            return argv[++i];
        };

        if (arg == "--model") {
            config.model_path = require_value();
        } else if (arg == "--prompt") {
            config.prompt = require_value();
        } else if (arg == "--tokens") {
            config.max_new_tokens = parse_int(require_value(), arg);
        } else if (arg == "--threads") {
            config.backend.n_threads = parse_int(require_value(), arg);
        } else if (arg == "--ctx") {
            config.backend.n_ctx = static_cast<uint32_t>(parse_int(require_value(), arg));
        } else if (arg == "--batch") {
            config.backend.n_batch = static_cast<uint32_t>(parse_int(require_value(), arg));
        } else if (arg == "--warmup") {
            config.warmup = parse_int(require_value(), arg);
        } else if (arg == "--repeat") {
            config.repeat = parse_int(require_value(), arg);
        } else if (arg == "--csv") {
            config.csv_path = require_value();
        } else if (arg == "--help" || arg == "-h") {
            print_usage(argv[0]);
            std::exit(0);
        } else {
            throw std::invalid_argument("unknown argument: " + arg);
        }
    }

    if (config.model_path.empty()) {
        throw std::invalid_argument("--model is required");
    }

    if (config.max_new_tokens <= 0 || config.warmup < 0 || config.repeat <= 0 || config.backend.n_ctx == 0 ||
        config.backend.n_batch == 0 || config.backend.n_threads <= 0) {
        throw std::invalid_argument("invalid benchmark configuration");
    }

    return config;
}

void write_header(std::ostream & out) {
    out << "run,"
        << "source_commit,"
        << "llama_version,"
        << "build_type,"
        << "compiler,"
        << "model,"
        << "threads,"
        << "n_ctx,"
        << "n_batch,"
        << "prompt_tokens,"
        << "output_tokens,"
        << "ttft_ms,"
        << "tpot_ms,"
        << "tokens_per_second,"
        << "peak_rss_mb\n";
}

void write_record(std::ostream &                         out,
                  int32_t                                run,
                  const BenchmarkConfig &                config,
                  const serving::LlamaGenerationResult & result,
                  double                                 peak_rss_mb) {
    out << run << ',' << csv_escape(SERVING_SOURCE_COMMIT) << ',' << csv_escape(SERVING_LLAMA_VERSION) << ','
        << csv_escape(SERVING_BUILD_TYPE) << ',' << csv_escape(SERVING_CXX_COMPILER) << ','
        << csv_escape(config.model_path) << ',' << config.backend.n_threads << ',' << config.backend.n_ctx << ','
        << config.backend.n_batch << ',' << result.prompt_tokens << ',' << result.generated_tokens << ',' << std::fixed
        << std::setprecision(4) << result.ttft_ms << ',' << result.tpot_ms << ',' << result.tokens_per_second << ','
        << peak_rss_mb << '\n';
}

}  // namespace

int main(int argc, char ** argv) {
    try {
        const BenchmarkConfig config = parse_args(argc, argv);

        std::cerr << "=== Serving Baseline Benchmark ===\n";
        std::cerr << "Source commit: " << SERVING_SOURCE_COMMIT << '\n';
        std::cerr << "llama.cpp version: " << SERVING_LLAMA_VERSION << '\n';
        std::cerr << "Build type: " << SERVING_BUILD_TYPE << '\n';
        std::cerr << "Compiler: " << SERVING_CXX_COMPILER << '\n';
        std::cerr << "Model: " << config.model_path << '\n';
        std::cerr << "Threads: " << config.backend.n_threads << '\n';
        std::cerr << "Context: " << config.backend.n_ctx << '\n';
        std::cerr << "Batch: " << config.backend.n_batch << '\n';
        std::cerr << "Warmup: " << config.warmup << '\n';
        std::cerr << "Repeat: " << config.repeat << '\n';

        serving::LlamaBackend backend;

        std::cerr << "\nLoading model...\n";

        backend.load(config.model_path, config.backend);

        std::cerr << "Model loaded.\n";

        // Warmup：不计入正式结果。
        for (int32_t i = 0; i < config.warmup; ++i) {
            std::cerr << "Warmup " << (i + 1) << "/" << config.warmup << '\n';

            backend.generate(config.prompt, config.max_new_tokens);
        }

        std::vector<BenchmarkRecord> records;
        records.reserve(static_cast<size_t>(config.repeat));

        // 正式测试。
        for (int32_t i = 0; i < config.repeat; ++i) {
            std::cerr << "Benchmark " << (i + 1) << "/" << config.repeat << '\n';

            BenchmarkRecord record;
            record.run = i + 1;

            record.result = backend.generate(config.prompt, config.max_new_tokens);

            records.push_back(std::move(record));
        }

        // Peak RSS 是进程级峰值，包含模型加载、Context 和推理阶段。
        const double peak_rss_mb = get_peak_rss_mb();

        std::ofstream  file;
        std::ostream * output = &std::cout;

        if (!config.csv_path.empty()) {
            file.open(config.csv_path);

            if (!file.is_open()) {
                throw std::runtime_error("failed to open CSV output file");
            }

            output = &file;
        }

        write_header(*output);

        for (const auto & record : records) {
            write_record(*output, record.run, config, record.result, peak_rss_mb);
        }

        output->flush();

        std::cerr << "\nPeak RSS: " << std::fixed << std::setprecision(2) << peak_rss_mb << " MB\n";

        if (!config.csv_path.empty()) {
            std::cerr << "CSV saved to: " << config.csv_path << '\n';
        }

        return 0;

    } catch (const std::exception & e) {
        std::cerr << "Benchmark error: " << e.what() << '\n';

        return 1;
    }
}
