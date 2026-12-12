#include "inkling2/safetensors.hpp"

#include <cctype>
#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <stdexcept>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace inkling2 {
namespace {

TensorDType parse_dtype(const std::string& s) {
    if (s == "F32") return TensorDType::F32;
    if (s == "BF16") return TensorDType::BF16;
    if (s == "F16") return TensorDType::F16;
    if (s == "U8") return TensorDType::U8;
    if (s == "F8_E4M3") return TensorDType::F8_E4M3;
    if (s == "I32") return TensorDType::I32;
    if (s == "I64") return TensorDType::I64;
    return TensorDType::Unknown;
}

class JsonCursor {
public:
    JsonCursor(const char* data, size_t len) : data_(data), len_(len), pos_(0) {}

    void skip_ws() {
        while (pos_ < len_ && std::isspace(static_cast<unsigned char>(data_[pos_]))) ++pos_;
    }

    bool consume(char c) {
        skip_ws();
        if (pos_ < len_ && data_[pos_] == c) {
            ++pos_;
            return true;
        }
        return false;
    }

    char peek() {
        skip_ws();
        return pos_ < len_ ? data_[pos_] : '\0';
    }

    bool parse_string(std::string& out) {
        skip_ws();
        if (pos_ >= len_ || data_[pos_] != '"') return false;
        ++pos_;
        out.clear();
        while (pos_ < len_) {
            char c = data_[pos_++];
            if (c == '"') return true;
            if (c == '\\') {
                if (pos_ >= len_) return false;
                char esc = data_[pos_++];
                switch (esc) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    default: out.push_back(esc); break;
                }
            } else {
                out.push_back(c);
            }
        }
        return false;
    }

    bool parse_u64(uint64_t& out) {
        skip_ws();
        if (pos_ >= len_ || !std::isdigit(static_cast<unsigned char>(data_[pos_]))) return false;
        uint64_t v = 0;
        while (pos_ < len_ && std::isdigit(static_cast<unsigned char>(data_[pos_]))) {
            v = v * 10u + static_cast<uint64_t>(data_[pos_++] - '0');
        }
        out = v;
        return true;
    }

    bool skip_value() {
        char c = peek();
        if (c == '"') {
            std::string tmp;
            return parse_string(tmp);
        }
        if (c == '{') {
            ++pos_;
            if (consume('}')) return true;
            while (true) {
                std::string k;
                if (!parse_string(k) || !consume(':') || !skip_value()) return false;
                if (consume('}')) return true;
                if (!consume(',')) return false;
            }
        }
        if (c == '[') {
            ++pos_;
            if (consume(']')) return true;
            while (true) {
                if (!skip_value()) return false;
                if (consume(']')) return true;
                if (!consume(',')) return false;
            }
        }
        // number / bool / null
        while (pos_ < len_) {
            char ch = data_[pos_];
            if (ch == ',' || ch == '}' || ch == ']' || std::isspace(static_cast<unsigned char>(ch))) break;
            ++pos_;
        }
        return true;
    }

private:
    const char* data_;
    size_t len_;
    size_t pos_;
};

}  // namespace

SafetensorsFile::~SafetensorsFile() {
    close();
}

void SafetensorsFile::close() {
    if (mapped_ != nullptr && mapped_ != MAP_FAILED) {
        munmap(mapped_, static_cast<size_t>(mapped_size_));
    }
    mapped_ = nullptr;
    if (fd_ >= 0) {
        ::close(fd_);
        fd_ = -1;
    }
    file_size_ = 0;
    mapped_size_ = 0;
    data_base_offset_ = 0;
    tensors_.clear();
}

bool SafetensorsFile::open(const std::string& path, std::string& err) {
    close();
    fd_ = ::open(path.c_str(), O_RDONLY);
    if (fd_ < 0) {
        err = "cannot open safetensors file '" + path + "': " + std::strerror(errno);
        return false;
    }
    struct stat st{};
    if (fstat(fd_, &st) != 0 || st.st_size < 16) {
        err = "invalid safetensors file size for '" + path + "'";
        close();
        return false;
    }
    file_size_ = static_cast<uint64_t>(st.st_size);
    const uint64_t page_size = static_cast<uint64_t>(sysconf(_SC_PAGESIZE));
    mapped_size_ = (file_size_ + page_size - 1u) & ~(page_size - 1u);

    void* ptr = mmap(nullptr, static_cast<size_t>(mapped_size_), PROT_READ, MAP_PRIVATE, fd_, 0);
    if (ptr == MAP_FAILED) {
        err = "mmap failed for '" + path + "': " + std::strerror(errno);
        close();
        return false;
    }
    mapped_ = static_cast<uint8_t*>(ptr);
    madvise(mapped_, static_cast<size_t>(file_size_), MADV_WILLNEED);

    uint64_t header_len = 0;
    std::memcpy(&header_len, mapped_, sizeof(uint64_t));
    if (header_len == 0 || 8u + header_len > file_size_) {
        err = "corrupt safetensors header length in '" + path + "'";
        close();
        return false;
    }
    data_base_offset_ = 8u + header_len;

    JsonCursor cur(reinterpret_cast<const char*>(mapped_ + 8), static_cast<size_t>(header_len));
    if (!cur.consume('{')) {
        err = "safetensors header JSON does not start with '{'";
        close();
        return false;
    }
    if (cur.consume('}')) return true;

    while (true) {
        std::string key;
        if (!cur.parse_string(key) || !cur.consume(':')) {
            err = "failed parsing safetensors header key";
            close();
            return false;
        }
        if (key == "__metadata__") {
            if (!cur.skip_value()) {
                err = "failed skipping __metadata__";
                close();
                return false;
            }
        } else {
            if (!cur.consume('{')) {
                err = "expected object for tensor '" + key + "'";
                close();
                return false;
            }
            TensorInfo info;
            info.name = key;
            uint64_t off0 = 0, off1 = 0;
            bool has_offsets = false;
            if (!cur.consume('}')) {
                while (true) {
                    std::string field;
                    if (!cur.parse_string(field) || !cur.consume(':')) {
                        err = "failed parsing field of tensor '" + key + "'";
                        close();
                        return false;
                    }
                    if (field == "dtype") {
                        std::string dt;
                        if (!cur.parse_string(dt)) {
                            err = "bad dtype for tensor '" + key + "'";
                            close();
                            return false;
                        }
                        info.dtype = parse_dtype(dt);
                    } else if (field == "shape") {
                        if (!cur.consume('[')) {
                            err = "bad shape for tensor '" + key + "'";
                            close();
                            return false;
                        }
                        if (!cur.consume(']')) {
                            while (true) {
                                uint64_t dim = 0;
                                if (!cur.parse_u64(dim)) {
                                    err = "bad shape dim for tensor '" + key + "'";
                                    close();
                                    return false;
                                }
                                info.shape.push_back(dim);
                                if (cur.consume(']')) break;
                                if (!cur.consume(',')) {
                                    err = "bad shape separator for tensor '" + key + "'";
                                    close();
                                    return false;
                                }
                            }
                        }
                    } else if (field == "data_offsets") {
                        if (!cur.consume('[') || !cur.parse_u64(off0) || !cur.consume(',') ||
                            !cur.parse_u64(off1) || !cur.consume(']')) {
                            err = "bad data_offsets for tensor '" + key + "'";
                            close();
                            return false;
                        }
                        has_offsets = true;
                    } else {
                        if (!cur.skip_value()) {
                            err = "failed skipping unknown field in tensor '" + key + "'";
                            close();
                            return false;
                        }
                    }
                    if (cur.consume('}')) break;
                    if (!cur.consume(',')) {
                        err = "expected ',' in tensor object '" + key + "'";
                        close();
                        return false;
                    }
                }
            }
            if (!has_offsets || off1 < off0 || data_base_offset_ + off1 > file_size_) {
                err = "invalid byte range for tensor '" + key + "'";
                close();
                return false;
            }
            info.file_offset = data_base_offset_ + off0;
            info.byte_size = off1 - off0;
            tensors_.emplace(info.name, std::move(info));
        }
        if (cur.consume('}')) break;
        if (!cur.consume(',')) {
            err = "expected ',' between safetensors header entries";
            close();
            return false;
        }
    }
    return true;
}

const TensorInfo* SafetensorsFile::find(const std::string& name) const {
    auto it = tensors_.find(name);
    return (it == tensors_.end()) ? nullptr : &it->second;
}

const TensorInfo& SafetensorsFile::require(const std::string& name) const {
    const TensorInfo* info = find(name);
    if (!info) {
        throw std::runtime_error("missing required tensor in safetensors: " + name);
    }
    return *info;
}

}  // namespace inkling2
