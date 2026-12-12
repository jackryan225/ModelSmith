#include "inkling2/tokenizer.hpp"

#include <algorithm>
#include <cctype>
#include <fstream>
#include <limits>
#include <sstream>

namespace inkling2 {
namespace {

int b64_val(unsigned char c) {
    if (c >= 'A' && c <= 'Z') return c - 'A';
    if (c >= 'a' && c <= 'z') return c - 'a' + 26;
    if (c >= '0' && c <= '9') return c - '0' + 52;
    if (c == '+') return 62;
    if (c == '/') return 63;
    return -1;
}

bool base64_decode(std::string_view in, std::string& out) {
    out.clear();
    out.reserve((in.size() * 3u) / 4u + 1u);
    int val = 0;
    int valb = -8;
    for (unsigned char c : in) {
        if (c == '=') break;
        const int d = b64_val(c);
        if (d < 0) return false;
        val = (val << 6) + d;
        valb += 6;
        if (valb >= 0) {
            out.push_back(static_cast<char>((val >> valb) & 0xFF));
            valb -= 8;
        }
    }
    return true;
}

// Decode one UTF-8 codepoint starting at text[pos]; returns length in bytes (>= 1).
size_t decode_utf8(std::string_view text, size_t pos, uint32_t& cp) {
    const unsigned char b0 = static_cast<unsigned char>(text[pos]);
    if (b0 < 0x80u) {
        cp = b0;
        return 1;
    }
    if ((b0 & 0xE0u) == 0xC0u && pos + 1 < text.size()) {
        cp = ((b0 & 0x1Fu) << 6u) | (static_cast<unsigned char>(text[pos + 1]) & 0x3Fu);
        return 2;
    }
    if ((b0 & 0xF0u) == 0xE0u && pos + 2 < text.size()) {
        cp = ((b0 & 0x0Fu) << 12u) |
             ((static_cast<unsigned char>(text[pos + 1]) & 0x3Fu) << 6u) |
             (static_cast<unsigned char>(text[pos + 2]) & 0x3Fu);
        return 3;
    }
    if ((b0 & 0xF8u) == 0xF0u && pos + 3 < text.size()) {
        cp = ((b0 & 0x07u) << 18u) |
             ((static_cast<unsigned char>(text[pos + 1]) & 0x3Fu) << 12u) |
             ((static_cast<unsigned char>(text[pos + 2]) & 0x3Fu) << 6u) |
             (static_cast<unsigned char>(text[pos + 3]) & 0x3Fu);
        return 4;
    }
    cp = b0;
    return 1;
}

bool is_ascii_space(uint32_t cp) {
    return cp == ' ' || cp == '\t' || cp == '\n' || cp == '\r' || cp == '\v' || cp == '\f' || cp == 0xA0u;
}
bool is_newline(uint32_t cp) {
    return cp == '\r' || cp == '\n';
}
bool is_digit(uint32_t cp) {
    return cp >= '0' && cp <= '9';
}
bool is_upper_letter(uint32_t cp) {
    return (cp >= 'A' && cp <= 'Z') || (cp >= 0xC0u && cp <= 0xD6u) || (cp >= 0xD8u && cp <= 0xDEu);
}
bool is_lower_letter(uint32_t cp) {
    return (cp >= 'a' && cp <= 'z') || (cp >= 0xDFu && cp <= 0xF6u) || (cp >= 0xF8u && cp <= 0xFFu);
}
bool is_other_letter(uint32_t cp) {
    // Broad non-ASCII letter support (Latin-ext, Greek, Cyrillic, CJK, etc.)
    return (cp >= 0x0100u && cp <= 0x02AFu) || (cp >= 0x0370u && cp <= 0x1FFFu) ||
           (cp >= 0x3040u && cp <= 0x9FFFu) || (cp >= 0xAC00u && cp <= 0xD7AFu);
}
bool is_letter(uint32_t cp) {
    return is_upper_letter(cp) || is_lower_letter(cp) || is_other_letter(cp);
}

// Match English contractions (?i:'s|'t|'re|'ve|'m|'ll|'d)
size_t match_contraction(std::string_view text, size_t pos) {
    if (pos + 1 >= text.size() || text[pos] != '\'') return 0;
    const char c1 = static_cast<char>(std::tolower(static_cast<unsigned char>(text[pos + 1])));
    if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') return 2;
    if (pos + 2 < text.size()) {
        const char c2 = static_cast<char>(std::tolower(static_cast<unsigned char>(text[pos + 2])));
        if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) return 3;
    }
    return 0;
}

}  // namespace

bool Tokenizer::load_from_checkpoint_dir(const std::string& checkpoint_dir, std::string& err) {
    return load_tiktoken_file(checkpoint_dir + "/tiktoken/tokenizer.model", err);
}

bool Tokenizer::load_tiktoken_file(const std::string& path, std::string& err) {
    std::ifstream in(path);
    if (!in.is_open()) {
        err = "cannot open tiktoken model '" + path + "'";
        return false;
    }
    id_to_bytes_.clear();
    bytes_to_id_.clear();
    special_tokens_.clear();

    std::string line;
    std::string decoded;
    while (std::getline(in, line)) {
        if (line.empty()) continue;
        const size_t sp = line.find(' ');
        if (sp == std::string::npos) continue;
        const std::string_view b64(line.data(), sp);
        const int32_t rank = std::stoi(line.substr(sp + 1));
        if (!base64_decode(b64, decoded)) {
            err = "bad base64 entry at rank " + std::to_string(rank);
            return false;
        }
        if (rank < 0) continue;
        if (static_cast<size_t>(rank) >= id_to_bytes_.size()) {
            id_to_bytes_.resize(static_cast<size_t>(rank) + 1u);
        }
        id_to_bytes_[static_cast<size_t>(rank)] = decoded;
        if (rank >= 199998) {
            special_tokens_.emplace_back(decoded, rank);
        } else {
            bytes_to_id_.emplace(decoded, rank);
        }
    }
    if (id_to_bytes_.empty()) {
        err = "empty tiktoken vocabulary in '" + path + "'";
        return false;
    }
    // Sort special tokens longest-first for greedy prefix matching.
    std::sort(special_tokens_.begin(), special_tokens_.end(),
              [](const auto& a, const auto& b) { return a.first.size() > b.first.size(); });
    return true;
}

void Tokenizer::pretokenize_o200k(std::string_view text, std::vector<std::string_view>& pieces) const {
    const size_t n = text.size();
    size_t i = 0;
    while (i < n) {
        uint32_t cp0 = 0;
        const size_t len0 = decode_utf8(text, i, cp0);

        // Alternative 1 & 2: [^\r\n\p{L}\p{N}]? (letters...) + optional contraction
        {
            size_t j = i;
            bool had_prefix = false;
            if (!is_newline(cp0) && !is_letter(cp0) && !is_digit(cp0)) {
                j += len0;
                had_prefix = true;
            }
            if (j < n) {
                uint32_t c = 0;
                size_t l = decode_utf8(text, j, c);
                if (is_letter(c)) {
                    // Alt 1: [Lu|Lo]* [Ll|Lo]+
                    size_t p1 = j;
                    bool has_lower_or_other = false;
                    while (p1 < n) {
                        uint32_t ch = 0;
                        size_t cl = decode_utf8(text, p1, ch);
                        if (is_upper_letter(ch)) {
                            if (has_lower_or_other) break;
                            p1 += cl;
                        } else if (is_lower_letter(ch) || is_other_letter(ch)) {
                            has_lower_or_other = true;
                            p1 += cl;
                        } else {
                            break;
                        }
                    }
                    if (has_lower_or_other) {
                        p1 += match_contraction(text, p1);
                        pieces.push_back(text.substr(i, p1 - i));
                        i = p1;
                        continue;
                    }
                    // Alt 2: [Lu|Lo]+ [Ll|Lo]*
                    size_t p2 = j;
                    bool has_upper_or_other = false;
                    bool in_lower = false;
                    while (p2 < n) {
                        uint32_t ch = 0;
                        size_t cl = decode_utf8(text, p2, ch);
                        if (is_upper_letter(ch)) {
                            if (in_lower) break;
                            has_upper_or_other = true;
                            p2 += cl;
                        } else if (is_other_letter(ch)) {
                            if (!in_lower) has_upper_or_other = true;
                            p2 += cl;
                        } else if (is_lower_letter(ch)) {
                            if (!has_upper_or_other) break;
                            in_lower = true;
                            p2 += cl;
                        } else {
                            break;
                        }
                    }
                    if (has_upper_or_other) {
                        p2 += match_contraction(text, p2);
                        pieces.push_back(text.substr(i, p2 - i));
                        i = p2;
                        continue;
                    }
                }
                (void)l;
                (void)had_prefix;
            }
        }

        // Alternative 3: \p{N}{1,3}
        if (is_digit(cp0)) {
            size_t j = i + len0;
            int cnt = 1;
            while (j < n && cnt < 3) {
                uint32_t c = 0;
                size_t l = decode_utf8(text, j, c);
                if (!is_digit(c)) break;
                j += l;
                ++cnt;
            }
            pieces.push_back(text.substr(i, j - i));
            i = j;
            continue;
        }

        // Alternative 4:  ?[^\s\p{L}\p{N}]+[\r\n/]*
        {
            size_t j = i;
            if (cp0 == ' ' && j + 1 < n) {
                uint32_t c1 = 0;
                decode_utf8(text, j + 1, c1);
                if (!is_ascii_space(c1) && !is_letter(c1) && !is_digit(c1)) {
                    ++j;
                }
            }
            size_t start_sym = j;
            while (j < n) {
                uint32_t c = 0;
                size_t l = decode_utf8(text, j, c);
                if (is_ascii_space(c) || is_letter(c) || is_digit(c)) break;
                j += l;
            }
            if (j > start_sym) {
                while (j < n && (text[j] == '\r' || text[j] == '\n' || text[j] == '/')) ++j;
                pieces.push_back(text.substr(i, j - i));
                i = j;
                continue;
            }
        }

        // Alternative 5: \s*[\r\n]+
        if (is_ascii_space(cp0)) {
            size_t j = i;
            size_t last_nl = std::string_view::npos;
            while (j < n) {
                uint32_t c = 0;
                size_t l = decode_utf8(text, j, c);
                if (!is_ascii_space(c)) break;
                if (is_newline(c)) last_nl = j + l;
                else if (last_nl != std::string_view::npos) break;
                j += l;
            }
            if (last_nl != std::string_view::npos) {
                pieces.push_back(text.substr(i, last_nl - i));
                i = last_nl;
                continue;
            }
            // Alternative 6: \s+(?!\S)
            size_t sp_end = i;
            while (sp_end < n) {
                uint32_t c = 0;
                size_t l = decode_utf8(text, sp_end, c);
                if (!is_ascii_space(c)) break;
                sp_end += l;
            }
            if (sp_end < n && sp_end > i + len0) {
                // Leave last whitespace char attached to following word/symbol if any
                size_t prev = i;
                while (prev < sp_end) {
                    uint32_t c = 0;
                    size_t l = decode_utf8(text, prev, c);
                    if (prev + l == sp_end) break;
                    prev += l;
                }
                pieces.push_back(text.substr(i, prev - i));
                i = prev;
                continue;
            }
            // Alternative 7: \s+
            pieces.push_back(text.substr(i, sp_end - i));
            i = sp_end;
            continue;
        }

        // Fallback single codepoint
        pieces.push_back(text.substr(i, len0));
        i += len0;
    }
}

void Tokenizer::bpe_encode_piece(std::string_view piece, std::vector<int32_t>& out) const {
    if (piece.empty()) return;
    // Fast path: whole piece already in vocab
    {
        auto it = bytes_to_id_.find(std::string(piece));
        if (it != bytes_to_id_.end()) {
            out.push_back(it->second);
            return;
        }
    }
    // Standard tiktoken BPE byte-pair rank merging
    struct Part {
        size_t start;
        int32_t rank;
    };
    const size_t n = piece.size();
    constexpr int32_t kInf = std::numeric_limits<int32_t>::max();
    std::vector<Part> parts;
    parts.reserve(n + 1);
    for (size_t i = 0; i <= n; ++i) parts.push_back({i, kInf});

    auto pair_rank = [&](size_t idx) -> int32_t {
        if (idx + 2 >= parts.size()) return kInf;
        const size_t a = parts[idx].start;
        const size_t b = parts[idx + 2].start;
        auto it = bytes_to_id_.find(std::string(piece.substr(a, b - a)));
        return (it == bytes_to_id_.end()) ? kInf : it->second;
    };

    for (size_t i = 0; i + 2 < parts.size(); ++i) {
        parts[i].rank = pair_rank(i);
    }

    while (parts.size() > 2) {
        int32_t min_rank = kInf;
        size_t min_idx = 0;
        for (size_t i = 0; i + 2 < parts.size(); ++i) {
            if (parts[i].rank < min_rank) {
                min_rank = parts[i].rank;
                min_idx = i;
            }
        }
        if (min_rank == kInf) break;
        parts.erase(parts.begin() + static_cast<std::ptrdiff_t>(min_idx + 1));
        parts[min_idx].rank = pair_rank(min_idx);
        if (min_idx > 0) parts[min_idx - 1].rank = pair_rank(min_idx - 1);
    }

    for (size_t i = 0; i + 1 < parts.size(); ++i) {
        const size_t a = parts[i].start;
        const size_t b = parts[i + 1].start;
        auto it = bytes_to_id_.find(std::string(piece.substr(a, b - a)));
        if (it != bytes_to_id_.end()) {
            out.push_back(it->second);
        }
    }
}

std::vector<int32_t> Tokenizer::encode(std::string_view text, bool parse_special_tokens) const {
    std::vector<int32_t> ids;
    if (text.empty()) return ids;

    size_t pos = 0;
    size_t plain_start = 0;
    auto flush_plain = [&](size_t end) {
        if (end <= plain_start) return;
        std::vector<std::string_view> pieces;
        pretokenize_o200k(text.substr(plain_start, end - plain_start), pieces);
        for (std::string_view pc : pieces) bpe_encode_piece(pc, ids);
    };

    if (parse_special_tokens && !special_tokens_.empty()) {
        while (pos < text.size()) {
            bool matched = false;
            if (text[pos] == '<' && pos + 1 < text.size() && text[pos + 1] == '|') {
                for (const auto& [tok, id] : special_tokens_) {
                    if (text.substr(pos, tok.size()) == tok) {
                        flush_plain(pos);
                        ids.push_back(id);
                        pos += tok.size();
                        plain_start = pos;
                        matched = true;
                        break;
                    }
                }
            }
            if (!matched) ++pos;
        }
    }
    flush_plain(text.size());
    return ids;
}

std::string Tokenizer::decode_token(int32_t id) const {
    if (id < 0 || static_cast<size_t>(id) >= id_to_bytes_.size()) return {};
    return id_to_bytes_[static_cast<size_t>(id)];
}

std::string Tokenizer::decode(const std::vector<int32_t>& ids) const {
    std::string out;
    for (int32_t id : ids) {
        if (id >= 0 && static_cast<size_t>(id) < id_to_bytes_.size()) {
            out.append(id_to_bytes_[static_cast<size_t>(id)]);
        }
    }
    return out;
}

}  // namespace inkling2
