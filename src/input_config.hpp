// SPDX-FileCopyrightText: 2026 HUANG Qiu-yu
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <limits>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace myfx {

struct StationInput {
    std::string directory;
    std::string filename;
    std::string prefix;
    std::string suffix;
    std::vector<int> channels;
    std::array<double, 6> delay_model{};
    double delay_offset_s = 0;
    double delay_rate_ps_per_s = 0;
};

struct RunInput {
    StationInput a, b;
    int first_file, last_file, fft_size;
    double sample_rate_mhz, center_frequency_ghz;
    bool has_reference_time = false;
    int reference_mjd = 0;
    double reference_second = 0;
    double start_s, end_s, integration_s, chunk_s;
    bool window, quantization_correction;
    std::string quantization_directory, output_directory, output_prefix;
    double output_file_duration_s;
};

inline std::string trim(std::string value) {
    const auto first = value.find_first_not_of(" \t\r\n");
    if (first == std::string::npos) return {};
    return value.substr(first, value.find_last_not_of(" \t\r\n") - first + 1);
}

class InputFile {
public:
    explicit InputFile(const std::string& path);
    std::string value(const std::string& key, const std::string& fallback = "") const;
    std::string required(const std::string& key) const;
    std::string text_field(const std::string& key) const;
    bool flag(const std::string& key) const;
    bool is_legacy() const { return legacy_; }

    template<typename T>
    std::vector<T> numbers(const std::string& key, bool required_value = true) const {
        const auto raw = required_value ? required(key) : value(key);
        std::istringstream stream(raw);
        std::vector<T> result;
        if (legacy_) {
            T item;
            while (stream >> item) {
                if (!std::isfinite(item))
                    throw std::runtime_error("Invalid number for " + key);
                result.push_back(item);
            }
            return result;
        }
        std::string token;
        while (stream >> token) {
            std::istringstream parsed(token);
            T item;
            if (!(parsed >> item) || !parsed.eof() || !std::isfinite(item))
                throw std::runtime_error("Invalid number for " + key);
            result.push_back(item);
        }
        return result;
    }

    template<typename T>
    T number(const std::string& key, bool required_value = true) const {
        const auto result = numbers<T>(key, required_value);
        if (result.empty() && !required_value) return T{};
        if (result.size() != 1)
            throw std::runtime_error("Expected one number for " + key);
        return result.front();
    }

private:
    std::map<std::string, std::string> values_;
    bool legacy_ = false;
};

RunInput read_input(const std::string& path);

}  // namespace myfx
