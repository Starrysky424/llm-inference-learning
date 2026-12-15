
#include "serving/json_parser.hpp"



#include <cmath>
#include <cstdint>
#include <limits>
#include <nlohmann/json.hpp>
#include <string>

namespace serving {
namespace {

using Json = nlohmann::json;

// 检查对象是否存在不允许的字段。
// 避免客户端拼错字段名称后被静默忽略。
void reject_unknown_fields(const Json & object, const std::initializer_list<const char *> & allowed_fields) {
    for (auto it = object.begin(); it != object.end(); ++it) {
        bool found = false;

        for (const char * field : allowed_fields) {
            if (it.key() == field) {
                found = true;
                break;
            }
        }

        if (!found) {
            throw RequestError(400, "unknown JSON field: " + it.key());
        }
    }
}

// 获取非负整数。
// 同时处理 JSON 有符号整数和无符号整数。
std::uint64_t read_unsigned_integer(const Json & value, const std::string & field_name) {
    if (!value.is_number_integer()) {
        throw RequestError(400, field_name + " must be an integer");
    }

    if (value.is_number_unsigned()) {
        return value.get<std::uint64_t>();
    }

    const std::int64_t number = value.get<std::int64_t>();

    if (number < 0) {
        throw RequestError(400, field_name + " cannot be negative");
    }

    return static_cast<std::uint64_t>(number);
}

// 读取 uint32_t。
std::uint32_t read_uint32(const Json & value, const std::string & field_name) {
    const std::uint64_t number = read_unsigned_integer(value, field_name);

    if (number > std::numeric_limits<std::uint32_t>::max()) {
        throw RequestError(400, field_name + " exceeds uint32 range");
    }

    return static_cast<std::uint32_t>(number);
}

// 读取 float。
// 拒绝 NaN、Infinity 和超出 float 范围的数值。
float read_float(const Json & value, const std::string & field_name) {
    if (!value.is_number()) {
        throw RequestError(400, field_name + " must be a number");
    }

    const double number = value.get<double>();

    if (!std::isfinite(number) || number > std::numeric_limits<float>::max() ||
        number < -std::numeric_limits<float>::max()) {
        throw RequestError(400, field_name + " must be a finite float");
    }

    return static_cast<float>(number);
}

void parse_sampling(const Json & sampling, SamplingParams & params) {
    if (!sampling.is_object()) {
        throw RequestError(400, "sampling must be a JSON object");
    }

    reject_unknown_fields(sampling, { "temperature", "top_k", "top_p", "seed", "greedy" });

    if (sampling.contains("temperature")) {
        params.temperature = read_float(sampling.at("temperature"), "sampling.temperature");
    }

    if (sampling.contains("top_k")) {
        const std::uint64_t value = read_unsigned_integer(sampling.at("top_k"), "sampling.top_k");

        if (value > std::numeric_limits<std::size_t>::max()) {
            throw RequestError(400, "sampling.top_k exceeds size_t range");
        }

        params.top_k = static_cast<std::size_t>(value);
    }

    if (sampling.contains("top_p")) {
        params.top_p = read_float(sampling.at("top_p"), "sampling.top_p");
    }

    if (sampling.contains("seed")) {
        params.seed = read_uint32(sampling.at("seed"), "sampling.seed");
    }

    if (sampling.contains("greedy")) {
        const Json & value = sampling.at("greedy");

        if (!value.is_boolean()) {
            throw RequestError(400, "sampling.greedy must be a boolean");
        }

        params.greedy = value.get<bool>();
    }
}

InferenceRequest convert_json_to_request(const Json & root, const RequestLimits & limits) {
    if (!root.is_object()) {
        throw RequestError(400, "JSON root must be an object");
    }

    reject_unknown_fields(root, { "prompt", "max_new_tokens", "stream", "sampling" });

    InferenceRequest request;

    // Prompt：必填字段。
    if (!root.contains("prompt")) {
        throw RequestError(400, "missing required field: prompt");
    }

    if (!root.at("prompt").is_string()) {
        throw RequestError(400, "prompt must be a string");
    }

    request.prompt = root.at("prompt").get<std::string>();

    // 最大生成 Token 数。
    if (root.contains("max_new_tokens")) {
        request.max_new_tokens = read_uint32(root.at("max_new_tokens"), "max_new_tokens");
    }

    // 是否流式响应。
    if (root.contains("stream")) {
        const Json & value = root.at("stream");

        if (!value.is_boolean()) {
            throw RequestError(400, "stream must be a boolean");
        }

        request.stream = value.get<bool>();
    }

    // 采样参数。
    if (root.contains("sampling")) {
        parse_sampling(root.at("sampling"), request.sampling);
    }

    validate_inference_request(request, limits);

    return request;
}

}  // namespace

JsonParser::JsonParser(RequestLimits limits) : limits_(limits) {
    if (limits_.max_json_bytes == 0 || limits_.max_prompt_bytes == 0 || limits_.max_new_tokens == 0) {
        throw std::invalid_argument("Request limits must be greater than zero");
    }
}

InferenceRequest JsonParser::parse(const HttpRequest & http_request) const {
    return parse(http_request.body);
}

InferenceRequest JsonParser::parse(std::string_view json_body) const {
    if (json_body.empty()) {
        throw RequestError(400, "JSON request body cannot be empty");
    }

    if (json_body.size() > limits_.max_json_bytes) {
        throw RequestError(413, "JSON body exceeds configured size limit");
    }

    Json root;

    try {
        root = Json::parse(json_body.begin(), json_body.end());
    } catch (const Json::parse_error &) {
        throw RequestError(400, "invalid JSON syntax");
    } catch (const Json::exception &) {
        throw RequestError(400, "failed to parse JSON body");
    }

    return convert_json_to_request(root, limits_);
}

std::string serialize_inference_result_json(const InferenceResult & result) {
    nlohmann::json json;

    json["text"]             = result.text;
    json["generated_tokens"] = result.generated_tokens;

    // 将 JSON 对象编码为 UTF-8 JSON 字符串。
    return json.dump();
}
}  // namespace serving


