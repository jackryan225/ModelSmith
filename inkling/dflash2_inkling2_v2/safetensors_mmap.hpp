#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_map>
#include <vector>

namespace inkling2 {

struct SafetensorEntry {
    std::string name;
    std::string dtype;
    std::vector<int64_t> shape;
    uint64_t data_offset = 0;  // offset from start of file
    uint64_t nbytes = 0;
};

// Minimal, zero-dependency, zero-copy POSIX mmap safetensors reader.
// File is mapped page-aligned so Metal can wrap it via newBufferWithBytesNoCopy.
class SafetensorsMmap {
public:
    SafetensorsMmap() = default;
    ~SafetensorsMmap() { close(); }

    SafetensorsMmap(const SafetensorsMmap&) = delete;
    SafetensorsMmap& operator=(const SafetensorsMmap&) = delete;
    SafetensorsMmap(SafetensorsMmap&& o) noexcept { move_from(o); }
    SafetensorsMmap& operator=(SafetensorsMmap&& o) noexcept {
        if (this != &o) {
            close();
            move_from(o);
        }
        return *this;
    }

    bool open(const std::string& path, std::string& err) {
        close();
        fd_ = ::open(path.c_str(), O_RDONLY);
        if (fd_ < 0) {
            err = "failed to open safetensors file: " + path;
            return false;
        }
        struct stat st {};
        if (::fstat(fd_, &st) != 0 || st.st_size < 8) {
            err = "failed to stat safetensors file: " + path;
            close();
            return false;
        }
        file_size_ = static_cast<size_t>(st.st_size);
        void* p = ::mmap(nullptr, file_size_, PROT_READ, MAP_PRIVATE, fd_, 0);
        if (p == MAP_FAILED) {
            err = "mmap failed for: " + path;
            close();
            return false;
        }
        data_ = static_cast<const uint8_t*>(p);
        uint64_t header_len = 0;
        std::memcpy(&header_len, data_, 8);
        if (8 + header_len > file_size_) {
            err = "invalid safetensors header length in: " + path;
            close();
            return false;
        }
        data_base_ = 8 + header_len;
        const std::string hdr(reinterpret_cast<const char*>(data_ + 8), static_cast<size_t>(header_len));
        if (!parse_header(hdr, err)) {
            close();
            return false;
        }
        path_ = path;
        return true;
    }

    void close() {
        if (data_) {
            ::munmap(const_cast<uint8_t*>(data_), file_size_);
            data_ = nullptr;
        }
        if (fd_ >= 0) {
            ::close(fd_);
            fd_ = -1;
        }
        file_size_ = 0;
        data_base_ = 0;
        entries_.clear();
        path_.clear();
    }

    bool is_open() const { return data_ != nullptr; }
    const uint8_t* raw_base() const { return data_; }
    size_t file_size() const { return file_size_; }
    const std::string& path() const { return path_; }

    const SafetensorEntry* find(const std::string& name) const {
        auto it = entries_.find(name);
        return it == entries_.end() ? nullptr : &it->second;
    }

    const SafetensorEntry& require(const std::string& name) const {
        const SafetensorEntry* e = find(name);
        if (!e) throw std::runtime_error("missing tensor in " + path_ + ": " + name);
        return *e;
    }

    const uint8_t* tensor_ptr(const std::string& name) const {
        const SafetensorEntry& e = require(name);
        return data_ + e.data_offset;
    }

    const std::unordered_map<std::string, SafetensorEntry>& entries() const { return entries_; }

private:
    void move_from(SafetensorsMmap& o) noexcept {
        fd_ = o.fd_;
        data_ = o.data_;
        file_size_ = o.file_size_;
        data_base_ = o.data_base_;
        entries_ = std::move(o.entries_);
        path_ = std::move(o.path_);
        o.fd_ = -1;
        o.data_ = nullptr;
        o.file_size_ = 0;
        o.data_base_ = 0;
    }

    static void skip_ws(const std::string& s, size_t& i) {
        while (i < s.size() && (s[i] == ' ' || s[i] == '\t' || s[i] == '\n' || s[i] == '\r')) ++i;
    }

    static bool parse_string(const std::string& s, size_t& i, std::string& out) {
        skip_ws(s, i);
        if (i >= s.size() || s[i] != '"') return false;
        ++i;
        out.clear();
        while (i < s.size() && s[i] != '"') {
            if (s[i] == '\\' && i + 1 < s.size()) {
                ++i;
                char c = s[i];
                if (c == 'n') out.push_back('\n');
                else if (c == 't') out.push_back('\t');
                else if (c == 'r') out.push_back('\r');
                else out.push_back(c);
            } else {
                out.push_back(s[i]);
            }
            ++i;
        }
        if (i >= s.size() || s[i] != '"') return false;
        ++i;
        return true;
    }

    static bool parse_uint64(const std::string& s, size_t& i, uint64_t& out) {
        skip_ws(s, i);
        if (i >= s.size() || s[i] < '0' || s[i] > '9') return false;
        uint64_t v = 0;
        while (i < s.size() && s[i] >= '0' && s[i] <= '9') {
            v = v * 10 + static_cast<uint64_t>(s[i] - '0');
            ++i;
        }
        out = v;
        return true;
    }

    static bool skip_value(const std::string& s, size_t& i) {
        skip_ws(s, i);
        if (i >= s.size()) return false;
        if (s[i] == '"') {
            std::string tmp;
            return parse_string(s, i, tmp);
        }
        if (s[i] == '{') {
            ++i;
            skip_ws(s, i);
            if (i < s.size() && s[i] == '}') { ++i; return true; }
            while (i < s.size()) {
                std::string k;
                if (!parse_string(s, i, k)) return false;
                skip_ws(s, i);
                if (i >= s.size() || s[i] != ':') return false;
                ++i;
                if (!skip_value(s, i)) return false;
                skip_ws(s, i);
                if (i < s.size() && s[i] == ',') { ++i; continue; }
                if (i < s.size() && s[i] == '}') { ++i; return true; }
                return false;
            }
            return false;
        }
        if (s[i] == '[') {
            ++i;
            skip_ws(s, i);
            if (i < s.size() && s[i] == ']') { ++i; return true; }
            while (i < s.size()) {
                if (!skip_value(s, i)) return false;
                skip_ws(s, i);
                if (i < s.size() && s[i] == ',') { ++i; continue; }
                if (i < s.size() && s[i] == ']') { ++i; return true; }
                return false;
            }
            return false;
        }
        while (i < s.size() && s[i] != ',' && s[i] != '}' && s[i] != ']' && s[i] != ' ' && s[i] != '\n' && s[i] != '\r')
            ++i;
        return true;
    }

    bool parse_header(const std::string& s, std::string& err) {
        size_t i = 0;
        skip_ws(s, i);
        if (i >= s.size() || s[i] != '{') {
            err = "safetensors header does not start with '{'";
            return false;
        }
        ++i;
        skip_ws(s, i);
        if (i < s.size() && s[i] == '}') return true;
        while (i < s.size()) {
            std::string key;
            if (!parse_string(s, i, key)) {
                err = "malformed key in safetensors header";
                return false;
            }
            skip_ws(s, i);
            if (i >= s.size() || s[i] != ':') {
                err = "expected ':' after key " + key;
                return false;
            }
            ++i;
            if (key == "__metadata__") {
                if (!skip_value(s, i)) {
                    err = "failed to skip __metadata__";
                    return false;
                }
            } else {
                skip_ws(s, i);
                if (i >= s.size() || s[i] != '{') {
                    err = "expected object for tensor " + key;
                    return false;
                }
                ++i;
                SafetensorEntry ent;
                ent.name = key;
                uint64_t off0 = 0, off1 = 0;
                bool has_off = false;
                skip_ws(s, i);
                while (i < s.size() && s[i] != '}') {
                    std::string field;
                    if (!parse_string(s, i, field)) {
                        err = "malformed field in tensor " + key;
                        return false;
                    }
                    skip_ws(s, i);
                    if (i >= s.size() || s[i] != ':') return false;
                    ++i;
                    if (field == "dtype") {
                        if (!parse_string(s, i, ent.dtype)) return false;
                    } else if (field == "shape") {
                        skip_ws(s, i);
                        if (i >= s.size() || s[i] != '[') return false;
                        ++i;
                        skip_ws(s, i);
                        while (i < s.size() && s[i] != ']') {
                            uint64_t dim = 0;
                            if (!parse_uint64(s, i, dim)) return false;
                            ent.shape.push_back(static_cast<int64_t>(dim));
                            skip_ws(s, i);
                            if (i < s.size() && s[i] == ',') ++i;
                        }
                        if (i >= s.size() || s[i] != ']') return false;
                        ++i;
                    } else if (field == "data_offsets") {
                        skip_ws(s, i);
                        if (i >= s.size() || s[i] != '[') return false;
                        ++i;
                        if (!parse_uint64(s, i, off0)) return false;
                        skip_ws(s, i);
                        if (i >= s.size() || s[i] != ',') return false;
                        ++i;
                        if (!parse_uint64(s, i, off1)) return false;
                        skip_ws(s, i);
                        if (i >= s.size() || s[i] != ']') return false;
                        ++i;
                        has_off = true;
                    } else {
                        if (!skip_value(s, i)) return false;
                    }
                    skip_ws(s, i);
                    if (i < s.size() && s[i] == ',') ++i;
                    skip_ws(s, i);
                }
                if (i >= s.size() || s[i] != '}' || !has_off || off1 < off0) {
                    err = "malformed tensor entry " + key;
                    return false;
                }
                ++i;
                ent.data_offset = data_base_ + off0;
                ent.nbytes = off1 - off0;
                if (ent.data_offset + ent.nbytes > file_size_) {
                    err = "tensor out of bounds: " + key;
                    return false;
                }
                entries_.emplace(key, std::move(ent));
            }
            skip_ws(s, i);
            if (i < s.size() && s[i] == ',') { ++i; continue; }
            if (i < s.size() && s[i] == '}') { ++i; return true; }
            err = "unexpected token in safetensors header";
            return false;
        }
        return true;
    }

    int fd_ = -1;
    const uint8_t* data_ = nullptr;
    size_t file_size_ = 0;
    uint64_t data_base_ = 0;
    std::string path_;
    std::unordered_map<std::string, SafetensorEntry> entries_;
};

}  // namespace inkling2
