#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace inkling2 {

// Standalone C++20 o200k tiktoken BPE tokenizer for Inkling-2-Mini.
// Loads directly from checkpoint's tiktoken/tokenizer.model (200,058 tokens including specials).
class Tokenizer {
public:
    Tokenizer() = default;

    bool load_from_checkpoint_dir(const std::string& checkpoint_dir, std::string& err);
    bool load_tiktoken_file(const std::string& tiktoken_model_path, std::string& err);

    std::vector<int32_t> encode(std::string_view text, bool parse_special_tokens = true) const;
    std::string decode(const std::vector<int32_t>& ids) const;
    std::string decode_token(int32_t id) const;

    size_t vocab_size() const noexcept { return id_to_bytes_.size(); }

private:
    void bpe_encode_piece(std::string_view piece, std::vector<int32_t>& out) const;
    void pretokenize_o200k(std::string_view text, std::vector<std::string_view>& pieces) const;

    std::vector<std::string> id_to_bytes_;
    std::unordered_map<std::string, int32_t> bytes_to_id_;
    std::vector<std::pair<std::string, int32_t>> special_tokens_;  // sorted longest-first
};

}  // namespace inkling2
