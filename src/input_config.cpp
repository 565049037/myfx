// SPDX-FileCopyrightText: 2026 HUANG Qiu-yu
// SPDX-License-Identifier: GPL-3.0-or-later

#include "input_config.hpp"

namespace myfx {
namespace {

const std::pair<const char*, const char*> legacy_keys[] = {
    {"vdif0文件路径：", "station_a_directory"},
    {"vdif1文件路径：", "station_b_directory"},
    {"vdif0文件名：", "station_a_filename"},
    {"vdif1文件名：", "station_b_filename"},
    {"vdif0文件名序号前缀和后缀：", "station_a_pattern"},
    {"vdif1文件名序号前缀和后缀：", "station_b_pattern"},
    {"vdif文件序号范围：", "file_numbers"},
    {"vdif0通道序号：", "station_a_channels"},
    {"vdif1通道序号：", "station_b_channels"},
    {"信号采样率(MHz)：", "sample_rate_mhz"},
    {"信号中心频率(GHz)：", "center_frequency_ghz"},
    {"积分时间(s)：", "integration_s"},
    {"单批计算最大时长：", "chunk_s"},
    {"FFT点数：", "fft_size"},
    {"时间范围(s)：", "time_range_s"},
    {"reference_mjd:", "reference_mjd"},
    {"reference_second:", "reference_second"},
    {"是否加窗：", "window"},
    {"是否量化补偿：", "quantization_correction"},
    {"量化补偿参数路径：", "quantization_directory"},
    {"vdif0时延模型(s)：", "station_a_delay_model"},
    {"vdif1时延模型(s)：", "station_b_delay_model"},
    {"vdif0时延(s)：", "station_a_delay_offset_s"},
    {"vdif1时延(s)：", "station_b_delay_offset_s"},
    {"vdif0时延率(ps/s)：", "station_a_delay_rate_ps_per_s"},
    {"vdif1时延率(ps/s)：", "station_b_delay_rate_ps_per_s"},
    {"swin文件路径：", "output_directory"},
    {"swin文件名前缀：", "output_prefix"},
    {"swin文件最大时长(s)：", "output_file_duration_s"},
};

std::string directory(std::string value) {
    if (value.size() >= 2 && value.front() == '"' && value.back() == '"')
        value = value.substr(1, value.size() - 2);
    if (value.empty()) throw std::runtime_error("Directory value is empty");
    if (value.back() != '/') value.push_back('/');
    return value;
}

StationInput station(const InputFile& config, const std::string& name) {
    StationInput station;
    station.directory = directory(config.text_field(name + "_directory"));
    const auto filename_key = name + "_filename";
    if (!config.value(filename_key).empty()) {
        station.filename = config.text_field(filename_key);
        if (station.filename.size() >= 2 && station.filename.front() == '"' && station.filename.back() == '"')
            station.filename = station.filename.substr(1, station.filename.size() - 2);
        if (station.filename.empty() || station.filename == "." || station.filename == ".." ||
            station.filename.find_first_of("/\\") != std::string::npos)
            throw std::runtime_error("Expected a filename within the station directory for " + filename_key);
    } else {
        std::istringstream tokens(config.required(name + "_pattern"));
        if (!(tokens >> std::quoted(station.prefix) >> std::quoted(station.suffix)) ||
            (!config.is_legacy() && !(tokens >> std::ws).eof()))
            throw std::runtime_error("Expected a prefix and suffix for " + name + "_pattern");
    }

    station.channels = config.numbers<int>(name + "_channels");
    if (station.channels.empty() ||
        std::any_of(station.channels.begin(), station.channels.end(), [](int x) { return x < 0; }))
        throw std::runtime_error("Specify nonnegative channel indices for " + name + "_channels");

    const auto polynomial = config.numbers<double>(name + "_delay_model", false);
    if (polynomial.size() > station.delay_model.size())
        throw std::runtime_error("At most six coefficients are supported for " + name + "_delay_model");
    std::copy(polynomial.begin(), polynomial.end(), station.delay_model.begin());
    station.delay_offset_s = config.number<double>(name + "_delay_offset_s", false);
    station.delay_rate_ps_per_s = config.number<double>(name + "_delay_rate_ps_per_s", false);
    return station;
}

}  // namespace

InputFile::InputFile(const std::string& path) {
    std::ifstream file(path);
    if (!file)
        throw std::runtime_error("Cannot open configuration. Copy input.example to a local file and fill it in.");
    std::vector<std::string> lines;
    std::string line;
    while (std::getline(file, line)) {
        if (lines.empty() && line.compare(0, 3, "\xEF\xBB\xBF") == 0) line.erase(0, 3);
        line = trim(line);
        if (!line.empty() && line.front() != '#') lines.push_back(line);
    }
    if (file.bad()) throw std::runtime_error("Cannot read configuration");

    const auto block = std::find_if(lines.begin(), lines.end(),
        [](const std::string& s) { return s.rfind("$myfx", 0) == 0; });
    legacy_ = block != lines.end();
    if (legacy_) {
        for (auto it = block + 1; it != lines.end() && it->front() != '$'; ++it) {
            for (const auto& entry : legacy_keys) {
                const std::string label(entry.first);
                if (it->rfind(label, 0) == 0)
                    values_[entry.second] = trim(it->substr(label.size()));
            }
        }
    } else {
        for (const auto& item : lines) {
            const auto equals = item.find('=');
            if (equals == std::string::npos)
                throw std::runtime_error("Expected key = value in configuration");
            const auto key = trim(item.substr(0, equals));
            const auto known_key = [&key](const auto& entry) { return key == entry.second; };
            if (std::none_of(std::begin(legacy_keys), std::end(legacy_keys), known_key))
                throw std::runtime_error("Unknown configuration key: " + key);
            if (!values_.emplace(key, trim(item.substr(equals + 1))).second)
                throw std::runtime_error("Duplicate configuration key: " + key);
        }
    }
}

std::string InputFile::value(const std::string& key, const std::string& fallback) const {
    const auto it = values_.find(key);
    if (it == values_.end() || it->second.empty()) return fallback;
    return it->second;
}

std::string InputFile::required(const std::string& key) const {
    auto result = value(key);
    if (result.empty()) throw std::runtime_error("Missing configuration value: " + key);
    return result;
}

std::string InputFile::text_field(const std::string& key) const {
    const auto raw = required(key);
    if (!legacy_) return raw;
    std::istringstream stream(raw);
    std::string token;
    if (!(stream >> std::quoted(token)))
        throw std::runtime_error("Invalid value for " + key);
    return token;
}

bool InputFile::flag(const std::string& key) const {
    if (legacy_) {
        std::istringstream stream(value(key));
        std::string token;
        stream >> token;
        return token.find("是") != std::string::npos;
    }
    const auto setting = value(key, "false");
    if (setting == "true" || setting == "yes" || setting == "1" || setting == "是") return true;
    if (setting == "false" || setting == "no" || setting == "0" || setting == "否") return false;
    throw std::runtime_error("Expected true or false for " + key);
}

RunInput read_input(const std::string& path) {
    const InputFile config(path);
    RunInput run{};
    run.a = station(config, "station_a");
    run.b = station(config, "station_b");
    if (!config.is_legacy() && run.a.channels.size() != run.b.channels.size())
        throw std::runtime_error("The station channel lists must have the same length");

    if (run.a.filename.empty() || run.b.filename.empty() || !config.value("file_numbers").empty()) {
        const auto files = config.numbers<int>("file_numbers");
        if (files.size() != 2 || files[0] < 0 || files[1] < files[0] ||
            files[1] == std::numeric_limits<int>::max())
            throw std::runtime_error("Expected an inclusive nonnegative range for file_numbers");
        run.first_file = files[0];
        run.last_file = files[1];
    }

    const bool has_mjd = !config.value("reference_mjd").empty();
    const bool has_second = !config.value("reference_second").empty();
    if (has_mjd != has_second)
        throw std::runtime_error("reference_mjd and reference_second must be set together");
    if (has_mjd) {
        run.reference_mjd = config.number<int>("reference_mjd");
        run.reference_second = config.number<double>("reference_second");
        run.has_reference_time = true;
    }

    const auto times = config.numbers<double>("time_range_s");
    if (times.size() != 2 || times[0] < 0 || times[1] <= times[0])
        throw std::runtime_error("Expected start < end for time_range_s");
    run.start_s = times[0];
    run.end_s = times[1];
    run.sample_rate_mhz = config.number<double>("sample_rate_mhz");
    run.center_frequency_ghz = config.number<double>("center_frequency_ghz");
    run.fft_size = config.number<int>("fft_size");
    run.integration_s = config.number<double>("integration_s");
    run.chunk_s = config.number<double>("chunk_s");
    run.output_file_duration_s = config.number<double>("output_file_duration_s");
    if (!(run.sample_rate_mhz > 0 && run.center_frequency_ghz >= 0 && run.fft_size >= 2 &&
          run.integration_s > 0 && run.chunk_s > 0 && run.output_file_duration_s > 0) ||
        !std::isfinite(run.sample_rate_mhz*1e6) || !std::isfinite(run.center_frequency_ghz*1e9))
        throw std::runtime_error("Invalid sample rate, center frequency, FFT size, or duration");
    run.window = config.flag("window");
    run.quantization_correction = config.flag("quantization_correction");
    if (run.quantization_correction)
        run.quantization_directory = directory(config.text_field("quantization_directory"));
    run.output_directory = directory(config.text_field("output_directory"));
    run.output_prefix = config.text_field("output_prefix");
    if (run.output_prefix == "." || run.output_prefix == ".." ||
        run.output_prefix.find_first_of("/\\") != std::string::npos)
        throw std::runtime_error("output_prefix must be a filename prefix");
    return run;
}

}  // namespace myfx
