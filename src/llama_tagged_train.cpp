#include "arg.h"
#include "common.h"
#include "log.h"
#include "llama.h"
#include "ggml-opt.h"
#include "segmented_data.hpp"
#include "run_state.hpp"

#include <algorithm>
#include <clocale>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <iomanip>
#include <limits>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

volatile std::sig_atomic_t g_interrupted = 0;

void note_interruption(int) {
    g_interrupted = 1;
}

struct InterruptHandlers {
    void (*previous_int)(int) = SIG_DFL;
    void (*previous_term)(int) = SIG_DFL;
    bool installed = false;

    void install() {
        g_interrupted = 0;
        previous_int = std::signal(SIGINT, note_interruption);
        previous_term = std::signal(SIGTERM, note_interruption);
        installed = previous_int != SIG_ERR && previous_term != SIG_ERR;
        if (!installed) throw std::runtime_error("could not install interrupt handlers");
    }

    ~InterruptHandlers() {
        if (!installed) return;
        std::signal(SIGINT, previous_int);
        std::signal(SIGTERM, previous_term);
    }
};

struct TrainingControls {
    int train_epochs = 0;
    int64_t max_rows = 0;
    int checkpoint_every = 100;
    std::string run_dir;
    std::string resume_dir;
};

int64_t parse_positive_integer(const std::string & option, const std::string & value) {
    if (value.empty()) throw std::invalid_argument(option + " requires a value");
    std::size_t used = 0;
    const long long parsed = std::stoll(value, &used, 10);
    if (used != value.size() || parsed <= 0) {
        throw std::invalid_argument(option + " requires a positive integer, got " + value);
    }
    return static_cast<int64_t>(parsed);
}

void print_training_controls_help() {
    printf("resumable training controls:\n");
    printf("  --run-dir DIR          create a new resumable run (default: OUTPUT.run)\n");
    printf("  --resume DIR           resume DIR with its original model, data, and schedule\n");
    printf("  --train-epochs N       total epochs for a new run (default: common finetune epochs)\n");
    printf("  --max-rows N           stop this invocation after N consecutive optimizer rows\n");
    printf("  --checkpoint-every N   periodic checkpoint cadence in rows (default: 100)\n");
    printf("SIGINT or SIGTERM finishes the current window and publishes an exact resume checkpoint.\n");
    printf("Resume accepts only --max-rows, --checkpoint-every, and --output as overrides.\n");
}

std::vector<std::string> parse_controls(int argc, char ** argv, TrainingControls & controls) {
    std::vector<std::string> kept;
    kept.reserve(static_cast<std::size_t>(argc));
    if (argc > 0) kept.emplace_back(argv[0]);
    for (int i = 1; i < argc; ++i) {
        const std::string option = argv[i];
        if (option == "--max-windows") {
            throw std::invalid_argument("--max-windows sampled a different dataset; use --max-rows for bounded resumable runs");
        }
        if (option == "--train-epochs" || option == "--max-rows" || option == "--checkpoint-every" ||
            option == "--run-dir" || option == "--resume") {
            if (i + 1 >= argc) throw std::invalid_argument(option + " requires a value");
            const std::string value = argv[++i];
            if (option == "--train-epochs") {
                const int64_t parsed = parse_positive_integer(option, value);
                if (parsed > std::numeric_limits<int>::max()) throw std::invalid_argument(option + " is too large");
                controls.train_epochs = static_cast<int>(parsed);
            } else if (option == "--max-rows") {
                controls.max_rows = parse_positive_integer(option, value);
            } else if (option == "--checkpoint-every") {
                const int64_t parsed = parse_positive_integer(option, value);
                if (parsed > std::numeric_limits<int>::max()) throw std::invalid_argument(option + " is too large");
                controls.checkpoint_every = static_cast<int>(parsed);
            } else if (option == "--run-dir") {
                controls.run_dir = value;
            } else {
                controls.resume_dir = value;
            }
            continue;
        }
        kept.emplace_back(argv[i]);
    }
    return kept;
}

bool output_option(const std::string & option) {
    return option == "--output" || option == "-o";
}

bool model_option(const std::string & option) {
    return option == "--model" || option == "-m";
}

bool file_option(const std::string & option) {
    return option == "--file" || option == "-f";
}

std::string option_value(const std::vector<std::string> & arguments, const std::string & long_name,
                         const std::string & short_name) {
    for (std::size_t i = 1; i + 1 < arguments.size(); ++i) {
        if (arguments[i] == long_name || arguments[i] == short_name) return arguments[i + 1];
    }
    return "";
}

bool same_saved_option(const std::vector<std::string> & saved,
                       const std::string & option, const std::string & value) {
    for (std::size_t i = 1; i < saved.size(); ++i) {
        if (saved[i] != option) continue;
        if (value.empty()) return true;
        if (i + 1 < saved.size() && saved[i + 1] == value) return true;
    }
    return false;
}

std::vector<std::string> resume_arguments(
        const TrainingControls & controls,
        const std::vector<std::string> & supplied,
        const tagged_training::RunPosition & position) {
    if (supplied.empty()) throw std::runtime_error("missing executable argument");
    const std::filesystem::path run(controls.resume_dir);
    auto arguments = tagged_training::decode_arguments(
        tagged_training::read_text_file((run / "arguments.hex").string()));

    std::string output;
    for (std::size_t i = 1; i < supplied.size(); ++i) {
        const std::string option = supplied[i];
        if (option == "-h" || option == "--help" || option == "--usage") continue;
        if (output_option(option)) {
            if (i + 1 >= supplied.size()) throw std::invalid_argument("--output requires a value");
            output = supplied[++i];
            continue;
        }
        const bool has_value = i + 1 < supplied.size() &&
                               !supplied[i + 1].empty() && supplied[i + 1][0] != '-';
        const std::string value = has_value ? supplied[i + 1] : std::string();
        if (same_saved_option(arguments, option, value)) {
            if (has_value) ++i;
            continue;
        }
        throw std::invalid_argument(
            "resume cannot change " + option + "; use a fresh --run-dir for a different configuration");
    }

    arguments.insert(arguments.begin(), supplied[0]);

    const std::string model = (run / position.model).string();
    const std::string data = (run / "training.segments").string();
    if (output.empty()) output = option_value(arguments, "--output", "-o");
    bool replaced_model = false;
    bool replaced_file = false;
    bool replaced_output = false;
    for (std::size_t i = 1; i < arguments.size(); ++i) {
        if ((model_option(arguments[i]) || file_option(arguments[i]) || output_option(arguments[i])) &&
            i + 1 >= arguments.size()) {
            throw std::runtime_error("saved training arguments are incomplete");
        }
        if (model_option(arguments[i])) {
            arguments[++i] = model;
            replaced_model = true;
        } else if (file_option(arguments[i])) {
            arguments[++i] = data;
            replaced_file = true;
        } else if (output_option(arguments[i])) {
            arguments[++i] = output;
            replaced_output = true;
        }
    }
    if (!replaced_model || !replaced_file) throw std::runtime_error("saved run lacks model or data arguments");
    if (!replaced_output && !output.empty()) {
        arguments.push_back("--output");
        arguments.push_back(output);
    }
    return arguments;
}

using tagged_training::EncodedRecord;
using tagged_training::Kind;
using tagged_training::Record;

struct TokenStats {
    int64_t context_tokens = 0;
    int64_t tag_tokens = 0;
    int64_t repairs = 0;
};

bool runtime_safe_piece(const std::string & piece) {
    const std::size_t closers = static_cast<std::size_t>(std::count(piece.begin(), piece.end(), ')'));
    return closers == 0 || (closers == 1 && !piece.empty() && piece.back() == ')');
}

std::string render(const llama_vocab * vocab, const std::vector<llama_token> & tokens) {
    std::string result;
    for (llama_token token : tokens) result += common_token_to_piece(vocab, token, false);
    return result;
}

std::vector<llama_token> runtime_plain_tokens(
        const llama_vocab * vocab, const std::string & text, TokenStats & stats) {
    const auto canonical = common_tokenize(vocab, text, false);
    std::vector<llama_token> result;
    for (llama_token token : canonical) {
        const std::string piece = common_token_to_piece(vocab, token, false);
        if (runtime_safe_piece(piece)) {
            result.push_back(token);
            continue;
        }
        ++stats.repairs;
        std::size_t cursor = 0;
        for (std::size_t i = 0; i < piece.size(); ++i) {
            if (piece[i] != ')') continue;
            const auto part = common_tokenize(vocab, piece.substr(cursor, i + 1 - cursor), false);
            for (llama_token part_token : part) {
                if (!runtime_safe_piece(common_token_to_piece(vocab, part_token, false))) {
                    throw std::runtime_error("could not construct a runtime-safe training token");
                }
            }
            result.insert(result.end(), part.begin(), part.end());
            cursor = i + 1;
        }
        if (cursor < piece.size()) {
            const auto tail = common_tokenize(vocab, piece.substr(cursor), false);
            result.insert(result.end(), tail.begin(), tail.end());
        }
    }
    if (render(vocab, result) != text) {
        throw std::runtime_error("training token pieces do not reconstruct plain text exactly");
    }
    return result;
}

void append_tokens(EncodedRecord & output, const std::vector<llama_token> & tokens, bool trainable) {
    output.tokens.insert(output.tokens.end(), tokens.begin(), tokens.end());
    output.trainable.insert(output.trainable.end(), tokens.size(), trainable);
}

EncodedRecord encode_record(
        const llama_vocab * vocab, const Record & record, TokenStats & stats) {
    EncodedRecord result;
    const llama_token bos = llama_vocab_bos(vocab);
    if (bos != LLAMA_TOKEN_NULL) {
        result.tokens.push_back(bos);
        result.trainable.push_back(false);
    }
    for (const auto & segment : record) {
        std::vector<llama_token> tokens;
        bool trainable = true;
        switch (segment.kind) {
            case Kind::Document:
                tokens = common_tokenize(vocab, segment.text, false);
                break;
            case Kind::Plain:
                tokens = runtime_plain_tokens(vocab, segment.text, stats);
                break;
            case Kind::Context:
                tokens = common_tokenize(vocab, segment.text, false);
                trainable = false;
                stats.context_tokens += static_cast<int64_t>(tokens.size());
                break;
            case Kind::Tag:
                tokens = common_tokenize(vocab, segment.text, false);
                stats.tag_tokens += static_cast<int64_t>(tokens.size());
                break;
        }
        append_tokens(result, tokens, trainable);
    }
    const llama_token eos = llama_vocab_eos(vocab);
    if (eos != LLAMA_TOKEN_NULL) {
        result.tokens.push_back(eos);
        result.trainable.push_back(true);
    }
    return result;
}

ggml_opt_dataset_t make_dataset(const tagged_training::Windows & windows) {
    ggml_opt_dataset_t dataset = ggml_opt_dataset_init(
        GGML_TYPE_I32, GGML_TYPE_I32, windows.n_context, windows.n_context, windows.count, 1);
    if (!dataset) throw std::runtime_error("could not allocate llama.cpp training dataset");
    auto * data = static_cast<llama_token *>(ggml_opt_dataset_data(dataset)->data);
    auto * labels = static_cast<llama_token *>(ggml_opt_dataset_labels(dataset)->data);
    std::copy(windows.data.begin(), windows.data.end(), data);
    std::copy(windows.labels.begin(), windows.labels.end(), labels);
    return dataset;
}

std::string floating(float value) {
    std::ostringstream out;
    out << std::setprecision(std::numeric_limits<float>::max_digits10) << value;
    return out.str();
}

std::string base_model_identity(const common_params_model & model) {
    std::string identity;
    for (const std::string & path : model.get_paths()) {
        identity += path;
        identity.push_back('\0');
        identity += tagged_training::sha256_file(path);
        identity.push_back('\n');
    }
    return tagged_training::sha256_text(identity);
}

std::map<std::string, std::string> configuration_properties(
        const common_params & params,
        const std::string & base_sha256,
        const std::string & data_sha256,
        const tagged_training::Windows & windows) {
    const std::string data_hash = tagged_training::sha256_bytes(
        windows.data.data(), windows.data.size() * sizeof(windows.data[0]));
    const std::string label_hash = tagged_training::sha256_bytes(
        windows.labels.data(), windows.labels.size() * sizeof(windows.labels[0]));
    return {
        {"format", "1"},
        {"base_sha256", base_sha256},
        {"data_sha256", data_sha256},
        {"window_data_sha256", data_hash},
        {"window_labels_sha256", label_hash},
        {"windows", std::to_string(windows.count)},
        {"context", std::to_string(windows.n_context)},
        {"stride", std::to_string(windows.stride)},
        {"trainable_labels", std::to_string(windows.trainable_labels)},
        {"masked_labels", std::to_string(windows.masked_labels)},
        {"epochs", std::to_string(params.lr.epochs)},
        {"optimizer", std::to_string(static_cast<int>(params.optimizer))},
        {"learning_rate", floating(params.lr.lr0)},
        {"minimum_learning_rate", floating(params.lr.lr_min)},
        {"decay_epochs", floating(params.lr.decay_epochs)},
        {"scale_epoch", floating(params.lr.scale_epoch)},
        {"weight_decay", floating(params.lr.wd)},
        {"batch", std::to_string(params.n_batch)},
        {"ubatch", std::to_string(params.n_ubatch)},
    };
}

void compare_configuration(
        const std::map<std::string, std::string> & expected,
        const std::map<std::string, std::string> & actual) {
    if (expected == actual) return;
    for (const auto & property : expected) {
        const auto found = actual.find(property.first);
        if (found == actual.end() || found->second != property.second) {
            throw std::runtime_error("resume configuration mismatch for " + property.first +
                                     "; use a fresh --run-dir");
        }
    }
    throw std::runtime_error("resume configuration has unknown or missing properties; use a fresh --run-dir");
}

std::string generation_name(const char * prefix, const char * suffix, int64_t generation) {
    std::ostringstream name;
    name << prefix << std::setw(12) << std::setfill('0') << generation << suffix;
    return name.str();
}

void publish_checkpoint(
        const std::string & run_dir,
        llama_model * model,
        llama_context * ctx,
        tagged_training::RunPosition & position) {
    const int64_t old_generation = position.generation;
    const int64_t generation = old_generation + 1;
    const std::filesystem::path run(run_dir);
    const std::string model_name = generation_name("checkpoint-", ".gguf", generation);
    const std::string optimizer_name = generation_name("optimizer-", ".bin", generation);
    const std::filesystem::path model_path = run / model_name;
    const std::filesystem::path optimizer_path = run / optimizer_name;
    const std::filesystem::path model_temporary = run / (model_name + ".tmp");
    const std::filesystem::path optimizer_temporary = run / (optimizer_name + ".tmp");

    llama_model_save_to_file(model, model_temporary.string().c_str());
    if (!std::filesystem::exists(model_temporary)) {
        throw std::runtime_error("llama.cpp did not create the model checkpoint");
    }
    if (!llama_opt_state_save(ctx, optimizer_temporary.string().c_str())) {
        std::error_code ignored;
        std::filesystem::remove(model_temporary, ignored);
        throw std::runtime_error("could not save optimizer state");
    }
    std::error_code error;
    std::filesystem::rename(model_temporary, model_path, error);
    if (error) throw std::runtime_error("could not publish model generation: " + error.message());
    std::filesystem::rename(optimizer_temporary, optimizer_path, error);
    if (error) throw std::runtime_error("could not publish optimizer generation: " + error.message());

    tagged_training::RunPosition next = position;
    next.generation = generation;
    next.model = model_name;
    next.optimizer = optimizer_name;
    tagged_training::write_run_position(run_dir, next);
    position = next;

    if (old_generation > 0) {
        std::filesystem::remove(run / generation_name("checkpoint-", ".gguf", old_generation), error);
        std::filesystem::remove(run / generation_name("optimizer-", ".bin", old_generation), error);
        std::filesystem::remove(run / generation_name("state-", ".txt", old_generation), error);
    }
}

void validate_position(const tagged_training::RunPosition & position, int64_t windows, unsigned epochs) {
    if (position.next_epoch < 0 || position.next_window < 0 || position.completed_rows < 0 ||
        position.next_window > windows || position.next_epoch > static_cast<int64_t>(epochs) ||
        (position.next_epoch == static_cast<int64_t>(epochs) && position.next_window != 0)) {
        throw std::runtime_error("saved run position is outside the configured training sequence");
    }
    if (position.status == "complete" &&
        (position.next_epoch != static_cast<int64_t>(epochs) || position.next_window != 0)) {
        throw std::runtime_error("complete run has an invalid next position");
    }
}

bool resumable_run(const std::string & directory) {
    namespace fs = std::filesystem;
    std::error_code ec;
    const fs::path run(directory);
    if (!fs::is_directory(run, ec) || ec) return false;
    for (const char * required : {"config.txt", "arguments.hex", "training.segments"}) {
        if (!fs::exists(run / required, ec) || ec) return false;
    }
    try {
        const auto position = tagged_training::read_run_position(directory);
        if (position.model.empty() || position.optimizer.empty()) return false;
        if (!fs::exists(run / position.model, ec) || ec) return false;
        if (!fs::exists(run / position.optimizer, ec) || ec) return false;
    } catch (const std::exception &) {
        return false;
    }
    return true;
}

int run(int argc, char ** argv) {
    TrainingControls controls;
    std::vector<std::string> kept_arguments = parse_controls(argc, argv, controls);
    const bool wants_help = std::any_of(kept_arguments.begin() + 1, kept_arguments.end(),
        [](const std::string & argument) {
            return argument == "-h" || argument == "--help" || argument == "--usage";
        });
    if (wants_help) print_training_controls_help();

    if (!controls.run_dir.empty() && !controls.resume_dir.empty()) {
        throw std::invalid_argument("use only one of --run-dir and --resume");
    }

    if (controls.resume_dir.empty() && !wants_help) {
        std::string candidate = controls.run_dir;
        if (candidate.empty()) {
            const std::string output = option_value(kept_arguments, "--output", "-o");
            if (!output.empty()) candidate = output + ".run";
        }
        if (!candidate.empty() && resumable_run(candidate)) {
            if (controls.train_epochs > 0) {
                const auto saved = tagged_training::read_properties(
                    (std::filesystem::path(candidate) / "config.txt").string());
                const auto found = saved.find("epochs");
                if (found == saved.end() ||
                    found->second != std::to_string(controls.train_epochs)) {
                    throw std::invalid_argument(
                        "existing run " + candidate + " was configured for a different epoch count; "
                        "use a fresh --run-dir to change it");
                }
                controls.train_epochs = 0;
            }
            LOG_INF("adopting existing run %s\n", candidate.c_str());
            controls.resume_dir = candidate;
            controls.run_dir.clear();
        }
    }

    if (controls.train_epochs > 0 && controls.resume_dir.empty()) {
        kept_arguments.push_back("--epochs");
        kept_arguments.push_back(std::to_string(controls.train_epochs));
    }
    if (!controls.resume_dir.empty() && controls.train_epochs > 0) {
        throw std::invalid_argument("cannot change epochs on resume");
    }
    tagged_training::RunPosition position;
    if (!controls.resume_dir.empty()) {
        position = tagged_training::read_run_position(controls.resume_dir);
        const std::string config_path = (std::filesystem::path(controls.resume_dir) / "config.txt").string();
        if (position.configuration_sha256 != tagged_training::sha256_file(config_path)) {
            throw std::runtime_error("run configuration hash does not match the current state");
        }
        kept_arguments = resume_arguments(controls, kept_arguments, position);
        if (position.status == "complete" && !wants_help) {
            const std::string output = option_value(kept_arguments, "--output", "-o");
            if (output.empty()) throw std::invalid_argument("--output finetuned-model.gguf is required");
            tagged_training::copy_file_atomic(
                (std::filesystem::path(controls.resume_dir) / position.model).string(), output);
            LOG_INF("run is already complete; exported current model to %s\n", output.c_str());
            return 0;
        }
    }

    std::vector<char *> kept_argv;
    kept_argv.reserve(kept_arguments.size());
    for (const std::string & argument : kept_arguments) {
        kept_argv.push_back(const_cast<char *>(argument.c_str()));
    }

    common_params params;
    params.escape = false;
    params.val_split = 0.0f;

    common_init();
    if (!common_params_parse(static_cast<int>(kept_argv.size()), kept_argv.data(), params, LLAMA_EXAMPLE_FINETUNE)) return 1;
    params.lr.init();
    if (params.prompt_file.empty()) throw std::invalid_argument("--file typed-segment training data is required");
    if (params.out_file.empty()) throw std::invalid_argument("--output finetuned-model.gguf is required");
    if (controls.run_dir.empty() && controls.resume_dir.empty()) controls.run_dir = params.out_file + ".run";

    if (params.n_ctx == 0) params.n_ctx = 512;
    if (params.n_batch == 2048) params.n_batch = params.n_ctx;
    if (params.n_ubatch == 512) params.n_ubatch = params.n_ctx;
    if (params.n_ctx < 2 || params.n_batch != params.n_ctx || params.n_ubatch != params.n_ctx) {
        throw std::invalid_argument(
            "this trainer requires equal --ctx-size, --batch-size, and --ubatch-size values so each window is one optimizer row (default: 512)");
    }

    if (params.load_mode != LLAMA_LOAD_MODE_NONE) params.load_mode = LLAMA_LOAD_MODE_NONE;
    params.cache_type_k = GGML_TYPE_F32;
    params.cache_type_v = GGML_TYPE_F32;

    InterruptHandlers interrupts;
    interrupts.install();
    llama_backend_init();
    llama_numa_init(params.numa);
    auto llama_init = common_init_from_params(params);
    auto * model = llama_init->model();
    auto * ctx = llama_init->context();
    if (!model || !ctx) throw std::runtime_error("unable to load model or create training context");

    const int32_t n_context = static_cast<int32_t>(llama_n_ctx(ctx));
    const int32_t n_batch = std::min<int32_t>(params.n_batch, n_context);
    const int32_t n_ubatch = std::min<int32_t>(params.n_ubatch, n_batch);
    if (n_context < 2 || n_batch <= 0 || n_ubatch <= 0 ||
        n_context % n_batch != 0 || n_batch % n_ubatch != 0 || n_batch != n_ubatch) {
        throw std::invalid_argument("context, logical batch, and physical batch must be equal");
    }
    if (params.lr.epochs <= 0) throw std::invalid_argument("training requires at least one epoch");

    const std::string data_sha256 = tagged_training::sha256_file(params.prompt_file);
    const auto records = tagged_training::parse_records(tagged_training::read_text_file(params.prompt_file));
    const llama_vocab * vocab = llama_model_get_vocab(model);
    if (!vocab) throw std::runtime_error("model has no vocabulary");
    TokenStats token_stats;
    std::vector<EncodedRecord> encoded;
    encoded.reserve(records.size());
    for (const auto & record : records) encoded.push_back(encode_record(vocab, record, token_stats));

    const int32_t stride = std::max(1, n_context / 2);
    const auto windows = tagged_training::make_windows(encoded, n_context, stride);
    std::string base_sha256;
    std::string configuration_sha256;
    if (controls.resume_dir.empty()) {
        const std::filesystem::path run(controls.run_dir);
        if (std::filesystem::exists(run) && !std::filesystem::is_empty(run)) {
            throw std::invalid_argument("new --run-dir must not exist or must be empty");
        }
        std::filesystem::create_directories(run);
        base_sha256 = base_model_identity(params.model);
        const auto configuration = configuration_properties(params, base_sha256, data_sha256, windows);
        const std::string text = tagged_training::properties_text(configuration);
        configuration_sha256 = tagged_training::sha256_text(text);
        tagged_training::copy_file_atomic(params.prompt_file, (run / "training.segments").string());
        auto saved_arguments = kept_arguments;
        tagged_training::write_text_atomic((run / "arguments.hex").string(),
            tagged_training::encode_arguments(std::vector<std::string>(saved_arguments.begin() + 1, saved_arguments.end())));
        tagged_training::write_text_atomic((run / "config.txt").string(), text);
        position.configuration_sha256 = configuration_sha256;
    } else {
        const std::filesystem::path run(controls.resume_dir);
        const auto expected = tagged_training::read_properties((run / "config.txt").string());
        const auto base = expected.find("base_sha256");
        if (base == expected.end()) throw std::runtime_error("run configuration lacks base model identity");
        const auto actual = configuration_properties(params, base->second, data_sha256, windows);
        compare_configuration(expected, actual);
        configuration_sha256 = position.configuration_sha256;
    }
    validate_position(position, windows.count, params.lr.epochs);

    LOG_INF("records=%zu windows=%lld context=%d stride=%d trainable-labels=%lld masked-labels=%lld\n",
            records.size(), static_cast<long long>(windows.count), n_context, stride,
            static_cast<long long>(windows.trainable_labels),
            static_cast<long long>(windows.masked_labels));
    LOG_INF("context-tokens=%lld tag-tokens=%lld token-repairs=%lld\n",
            static_cast<long long>(token_stats.context_tokens),
            static_cast<long long>(token_stats.tag_tokens),
            static_cast<long long>(token_stats.repairs));

    ggml_opt_dataset_t dataset = make_dataset(windows);
    struct llama_opt_params opt_params {
        0,
        llama_opt_param_filter_all,
        nullptr,
        common_opt_lr_pars,
        &params.lr,
        params.optimizer,
    };
    llama_opt_init(ctx, model, opt_params);
    if (!controls.resume_dir.empty()) {
        const std::string optimizer = (std::filesystem::path(controls.resume_dir) / position.optimizer).string();
        if (!llama_opt_state_load(ctx, optimizer.c_str())) {
            throw std::runtime_error("could not load optimizer state or its basic settings are incompatible");
        }
    }

    const std::string & run_dir = controls.resume_dir.empty() ? controls.run_dir : controls.resume_dir;
    ggml_opt_result_t result_train = ggml_opt_result_init();
    int64_t rows_this_invocation = 0;
    int64_t last_checkpoint_row = position.completed_rows;
    std::string last_checkpoint_status = position.status;
    while (position.next_epoch < static_cast<int64_t>(params.lr.epochs) && g_interrupted == 0 &&
           (controls.max_rows == 0 || rows_this_invocation < controls.max_rows)) {
        if (position.next_window == windows.count) {
            ++position.next_epoch;
            position.next_window = 0;
            continue;
        }
        params.lr.epoch = static_cast<unsigned>(position.next_epoch);
        ggml_opt_result_reset(result_train);
        llama_opt_window(ctx, dataset, result_train, position.next_window,
                         ggml_opt_epoch_callback_progress_bar);
        ++position.next_window;
        ++position.completed_rows;
        ++rows_this_invocation;
        if (position.next_window == windows.count) {
            ++position.next_epoch;
            position.next_window = 0;
        }
        if (position.completed_rows % controls.checkpoint_every == 0 &&
            position.next_epoch < static_cast<int64_t>(params.lr.epochs)) {
            position.status = "active";
            publish_checkpoint(run_dir, model, ctx, position);
            last_checkpoint_row = position.completed_rows;
            last_checkpoint_status = position.status;
            fprintf(stderr, "\ncheckpoint generation=%lld completed-rows=%lld\n",
                    static_cast<long long>(position.generation),
                    static_cast<long long>(position.completed_rows));
        }
    }
    ggml_opt_result_free(result_train);
    ggml_opt_dataset_free(dataset);

    if (position.next_epoch >= static_cast<int64_t>(params.lr.epochs)) position.status = "complete";
    else if (g_interrupted != 0) position.status = "interrupted";
    else position.status = "active";
    if (position.generation == 0 || position.completed_rows != last_checkpoint_row ||
        position.status != last_checkpoint_status) {
        publish_checkpoint(run_dir, model, ctx, position);
    }
    tagged_training::copy_file_atomic((std::filesystem::path(run_dir) / position.model).string(), params.out_file);
    fprintf(stderr, "\nrun=%s status=%s generation=%lld next-epoch=%lld next-window=%lld completed-rows=%lld output=%s\n",
            run_dir.c_str(), position.status.c_str(), static_cast<long long>(position.generation),
            static_cast<long long>(position.next_epoch), static_cast<long long>(position.next_window),
            static_cast<long long>(position.completed_rows), params.out_file.c_str());
    llama_backend_free();
    return 0;
}

} // namespace

int main(int argc, char ** argv) {
    std::setlocale(LC_NUMERIC, "C");
    try {
        return run(argc, argv);
    } catch (const std::exception & error) {
        LOG_ERR("llama-tagged-train: %s\n", error.what());
        return 1;
    }
}
