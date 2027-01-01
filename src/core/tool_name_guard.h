#pragma once
/*
 * [TOOL_CALLS] Name Guard & Parse-Time Declared-Tool Resolver (MIT, header-only, zero CUDA).
 * Adapted from andginja/spark.cu PRs #85 & #87 (commits e0697fb26c & 0fe850c24e, MIT License).
 *
 * Keeps the span between [TOOL_CALLS] and [ARGS] on a tool name declared in the request,
 * and provides parse-time repair / plain-content fallback for undeclared tool names:
 *   - Default ON (disable via SPARKLES_TOOL_NAME_GUARD=0 or SPARK_TOOL_NAME_GUARD=0).
 *   - Requests without declared tools are 100% unaffected (zero overhead, byte-identical).
 *   - Shared lexical state (ToolCallLexicalState) tracks [THINK] blocks and open JSON
 *     strings so literal [TOOL_CALLS] inside reasoning or code/file payloads never trigger
 *     the guard prematurely.
 *   - Never forces halfway through a shared prefix when multiple tools are declared
 *     (may_redirect() releases the guard so an ambiguous drift falls back to content
 *     rather than invoking the wrong tool).
 */

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace sparkles {

using ToolNameList = std::shared_ptr<const std::vector<std::string>>;

/* Default-ON dynamic env check (SPARKLES_TOOL_NAME_GUARD=0 or SPARK_TOOL_NAME_GUARD=0 disables). */
inline bool tool_name_guard_env_enabled() noexcept {
    auto is_disabled = [](const char* v) noexcept -> bool {
        if (!v || !*v) return false;
        return std::strcmp(v, "0") == 0 || std::strcmp(v, "false") == 0 ||
               std::strcmp(v, "FALSE") == 0 || std::strcmp(v, "off") == 0;
    };
    if (const char* v = std::getenv("SPARKLES_TOOL_NAME_GUARD")) {
        return !is_disabled(v);
    }
    if (const char* v = std::getenv("SPARK_TOOL_NAME_GUARD")) {
        return !is_disabled(v);
    }
    return true;
}

/* Parse-time declared tool-name resolver (adapted from spark.cu #87 commit 0fe850c24e):
 *   1. Exact case-sensitive match returns immediately.
 *   2. Unique case-insensitive match returns the canonical declared name (ambiguous
 *      case collisions return -1).
 *   3. Any span containing whitespace is prose, not a tool name -> returns -1.
 *   4. Otherwise, if a whitespace-free span holds exactly ONE declared name delimited
 *      immediately on the left (if not at index 0) and on the right (if not at end) by
 *      '.' or ':', repair to that canonical name (e.g. `function.get_weather`,
 *      `to=function.get_weather`, `ns::get_weather` -> `get_weather`).
 *      Identifiers like `get_weather_v2`, `myget_weather`, or `get_time/get_weather`
 *      are NOT repaired and return -1. */
inline int resolve_declared_tool_name(std::string_view name,
                                      const std::vector<std::string>& sorted_names) noexcept {
    if (name.empty() || sorted_names.empty()) return -1;

    /* 1. Exact case-sensitive match */
    for (size_t i = 0u; i < sorted_names.size(); ++i) {
        if (!sorted_names[i].empty() && name == sorted_names[i]) {
            return static_cast<int>(i);
        }
    }

    /* 2. Unique case-insensitive match */
    auto ascii_lower = [](char c) noexcept -> char {
        return (c >= 'A' && c <= 'Z') ? static_cast<char>(c + ('a' - 'A')) : c;
    };
    auto same_ci = [&](std::string_view a, std::string_view b) noexcept -> bool {
        if (a.size() != b.size()) return false;
        for (size_t i = 0u; i < a.size(); ++i) {
            if (ascii_lower(a[i]) != ascii_lower(b[i])) return false;
        }
        return true;
    };
    int ci_found = -1;
    for (size_t i = 0u; i < sorted_names.size(); ++i) {
        if (sorted_names[i].empty()) continue;
        if (same_ci(name, sorted_names[i])) {
            if (ci_found >= 0) return -1; /* Ambiguous case-insensitive collision */
            ci_found = static_cast<int>(i);
        }
    }
    if (ci_found >= 0) return ci_found;

    /* 3. Whitespace indicates prose, never a decorated tool name */
    if (name.find_first_of(" \t\r\n") != std::string_view::npos) return -1;

    /* 4. Unique '.' / ':'-delimited declared name inside whitespace-free span */
    auto is_sep = [](char c) noexcept -> bool { return c == '.' || c == ':'; };
    int found = -1;
    for (size_t i = 0u; i < sorted_names.size(); ++i) {
        const std::string& cand = sorted_names[i];
        if (cand.empty()) continue;
        size_t pos = 0u;
        bool matched_this = false;
        while ((pos = name.find(cand, pos)) != std::string_view::npos) {
            const bool left_ok  = (pos == 0u) || is_sep(name[pos - 1u]);
            const size_t after  = pos + cand.size();
            const bool right_ok = (after == name.size()) || is_sep(name[after]);
            if (left_ok && right_ok) {
                matched_this = true;
                break;
            }
            pos += 1u;
        }
        if (matched_this) {
            if (found >= 0) return -1; /* Ambiguous: multiple declared names inside span */
            found = static_cast<int>(i);
        }
    }
    return found;
}

/*
 * Shared incremental lexical state matching M5StreamDecoder's JSON-depth & [THINK] rules.
 * Ensures literal [TOOL_CALLS] inside [THINK]...[/THINK] or inside an open JSON string
 * argument (e.g. code/file-edit payloads) never falsely activates ToolNameGuard.
 */
struct ToolCallLexicalState {
    bool     in_think        = false;
    bool     in_tool_call    = false;
    bool     in_args_or_json = false;
    bool     in_call_id      = false;
    bool     in_string       = false;
    bool     escape          = false;
    uint32_t brace_depth     = 0u;
    uint32_t bracket_depth   = 0u;

    inline void reset(bool start_in_think = false) noexcept {
        in_think        = start_in_think;
        in_tool_call    = false;
        in_args_or_json = false;
        in_call_id      = false;
        in_string       = false;
        escape          = false;
        brace_depth     = 0u;
        bracket_depth   = 0u;
    }

    inline bool inside_open_json_string() const noexcept {
        return in_tool_call && in_string && (brace_depth > 0u || bracket_depth > 0u);
    }

    inline void feed_json_bytes(std::string_view bytes) noexcept {
        for (unsigned char c : bytes) {
            if (in_string) {
                if (escape) {
                    escape = false;
                } else if (c == '\\') {
                    escape = true;
                } else if (c == '"') {
                    in_string = false;
                }
            } else {
                if (c == '"') {
                    if (brace_depth > 0u || bracket_depth > 0u) in_string = true;
                } else if (c == '{') {
                    ++brace_depth;
                } else if (c == '}' && brace_depth > 0u) {
                    --brace_depth;
                } else if (c == '[') {
                    ++bracket_depth;
                } else if (c == ']' && bracket_depth > 0u) {
                    --bracket_depth;
                }
            }
        }
    }

    /* Observe one committed token; returns true iff this token legitimately opens a real
     * [TOOL_CALLS] name span (outside [THINK] and outside any open JSON string). */
    inline bool observe(int32_t tok, std::string_view piece,
                        int32_t think_open_id, int32_t think_close_id,
                        int32_t tool_calls_id, int32_t args_id,
                        int32_t call_id_tok = -1, int32_t eos_id = -1) noexcept {
        if (eos_id >= 0 && tok == eos_id) {
            in_tool_call    = false;
            in_args_or_json = false;
            in_call_id      = false;
            in_string       = false;
            escape          = false;
            brace_depth     = 0u;
            bracket_depth   = 0u;
            return false;
        }
        /* Structural tokens inside an open JSON string are literal string characters, never transitions. */
        if (inside_open_json_string()) {
            if (!piece.empty()) feed_json_bytes(piece);
            return false;
        }
        if (think_open_id >= 0 && tok == think_open_id) {
            in_think        = true;
            in_tool_call    = false;
            in_args_or_json = false;
            in_call_id      = false;
            in_string       = false;
            escape          = false;
            brace_depth     = 0u;
            bracket_depth   = 0u;
            return false;
        }
        if (think_close_id >= 0 && tok == think_close_id) {
            in_think = false;
            return false;
        }
        if (!in_think && tool_calls_id >= 0 && tok == tool_calls_id) {
            in_tool_call    = true;
            in_args_or_json = false;
            in_call_id      = false;
            in_string       = false;
            escape          = false;
            brace_depth     = 0u;
            bracket_depth   = 0u;
            return true;
        }
        if (in_tool_call) {
            if (args_id >= 0 && tok == args_id) {
                in_args_or_json = true;
                in_call_id      = false;
                in_string       = false;
                escape          = false;
                brace_depth     = 0u;
                bracket_depth   = 0u;
                return false;
            }
            if (call_id_tok >= 0 && tok == call_id_tok && !in_args_or_json) {
                in_call_id = true;
                return false;
            }
            if (!piece.empty() && !in_call_id) {
                feed_json_bytes(piece);
            }
        }
        return false;
    }
};

/*
 * Decode-Time Tool-Name Guard (adapted from andginja/spark.cu PR #85 commit e0697fb26c).
 * Matches on raw token bytes so any BPE tokenization of a declared name is accepted.
 */
class ToolNameGuard {
public:
    void reset(bool start_in_think = false) noexcept {
        names_.reset();
        prefix_.clear();
        active_ = false;
        lex_.reset(start_in_think);
    }

    /* Direct observation (matches spark.cu #85 semantics for standalone callers / unit tests).
     * `piece` must be empty for special tokens. */
    void observe(int32_t tok, std::string_view piece, const ToolNameList& names,
                 int32_t tool_calls_id, int32_t args_id) {
        if (tool_calls_id >= 0 && tok == tool_calls_id) {
            names_ = names;
            prefix_.clear();
            active_ = (names_ != nullptr && !names_->empty());
            return;
        }
        if (!active_) return;
        if ((args_id >= 0 && tok == args_id) || !extends_name(piece)) {
            active_ = false;
            return;
        }
        prefix_.append(piece.data(), piece.size());
    }

    /* Lexical-aware observation for serving (guards against [THINK] and open JSON strings).
     * `can_activate` allows callers to enforce extra gating (e.g. ConstrainedDecodeSession phase). */
    void observe_lexical(int32_t tok, std::string_view piece, const ToolNameList& names,
                         int32_t think_open_id, int32_t think_close_id,
                         int32_t tool_calls_id, int32_t args_id,
                         int32_t call_id_tok = -1, int32_t eos_id = -1,
                         bool can_activate = true) {
        const bool opened_real_tool = lex_.observe(
            tok, piece, think_open_id, think_close_id, tool_calls_id, args_id, call_id_tok, eos_id);
        if (opened_real_tool) {
            names_ = names;
            prefix_.clear();
            active_ = can_activate && (names_ != nullptr && !names_->empty());
            return;
        }
        if (!active_) return;
        if (!lex_.in_tool_call || lex_.in_call_id ||
            (args_id >= 0 && tok == args_id) || !extends_name(piece)) {
            active_ = false;
            return;
        }
        prefix_.append(piece.data(), piece.size());
    }

    /* Commit a speculative round: returns how many tokens may be kept and observes them.
     * Cuts strictly before the first token (j > 0) that leaves the declared names. */
    template <class PieceFn>
    int32_t commit_round(const int32_t* emitted, int32_t n_emit, const ToolNameList& names,
                         int32_t tool_calls_id, int32_t args_id, PieceFn&& piece_of) {
        for (int32_t j = 0; j < n_emit; ++j) {
            const std::string_view piece = piece_of(emitted[j]);
            if (j > 0 && active_ && !allows(emitted[j], piece, args_id)) return j;
            observe(emitted[j], piece, names, tool_calls_id, args_id);
        }
        return n_emit;
    }

    /* Non-mutating check of whether a speculative burst crosses a real [TOOL_CALLS] into an
     * invalid name token; returns the safe truncated length (< n_emit if cut needed). */
    template <class PieceFn>
    int32_t check_spec_trunc_len(const int32_t* emitted, int32_t n_emit, const ToolNameList& names,
                                 int32_t think_open_id, int32_t think_close_id,
                                 int32_t tool_calls_id, int32_t args_id,
                                 int32_t call_id_tok, int32_t eos_id,
                                 PieceFn&& piece_of) const {
        if (!names || names->empty() || n_emit <= 1) return n_emit;
        ToolNameGuard sim = *this;
        for (int32_t j = 0; j < n_emit; ++j) {
            const std::string_view piece = piece_of(emitted[j]);
            if (j > 0 && sim.active_ && !sim.allows(emitted[j], piece, args_id)) {
                return j;
            }
            sim.observe_lexical(emitted[j], piece, names, think_open_id, think_close_id,
                                tool_calls_id, args_id, call_id_tok, eos_id, true);
        }
        return n_emit;
    }

    bool active() const noexcept { return active_; }
    const std::string& prefix() const noexcept { return prefix_; }
    const ToolCallLexicalState& lexical_state() const noexcept { return lex_; }

    bool name_complete() const noexcept {
        if (!active_ || !names_) return false;
        return std::find(names_->begin(), names_->end(), prefix_) != names_->end();
    }

    /* True when prefix + piece is still a prefix of at least one declared name. */
    bool extends_name(std::string_view piece) const noexcept {
        if (!active_ || !names_ || piece.empty()) return false;
        for (const auto& n : *names_) {
            if (n.size() >= prefix_.size() + piece.size() &&
                n.compare(0u, prefix_.size(), prefix_) == 0 &&
                n.compare(prefix_.size(), piece.size(), piece.data(), piece.size()) == 0) {
                return true;
            }
        }
        return false;
    }

    /* [ARGS] may only follow a complete name; anything else has to extend one. */
    bool allows(int32_t tok, std::string_view piece, int32_t args_id) const noexcept {
        if (!active_) return true;
        if (args_id >= 0 && tok == args_id) return name_complete();
        return extends_name(piece);
    }

    /* Whether an off-name token may be constrained/redirected to a fitting one.
     * Never forces mid-name when multiple tools are declared (prevents completing a
     * drifting shared prefix into the wrong tool). */
    bool may_redirect() const noexcept {
        return active_ && names_ && (prefix_.empty() || names_->size() == 1u || name_complete());
    }

    /* Most likely candidate that keeps a declared name reachable, or -1. */
    template <class PieceFn>
    int32_t best(const int32_t* ids, const float* vals, int n, int32_t args_id, PieceFn&& piece_of) const {
        int k = -1;
        for (int i = 0; i < n; ++i) {
            if (ids[i] >= 0 && (k < 0 || vals[i] > vals[k]) &&
                allows(ids[i], piece_of(ids[i]), args_id)) {
                k = i;
            }
        }
        return (k < 0) ? -1 : ids[k];
    }

    /* Remaining bytes when exactly one declared name still matches (false when ambiguous). */
    bool unique_remainder(std::string& rest) const {
        if (!active_ || !names_) return false;
        const std::string* match = nullptr;
        for (const auto& n : *names_) {
            if (n.size() < prefix_.size() || n.compare(0u, prefix_.size(), prefix_) != 0) continue;
            if (match && *match != n) return false;
            match = &n;
        }
        if (!match) return false;
        rest = match->substr(prefix_.size());
        return true;
    }

    /* Populate a packed vocab bitmask of all allowed next tokens for the active name span.
     * Always zeroes `mask_words` first; returns true iff at least one bit was set (never
     * permits sampling from an all-zero mask!). Uses zero-alloc `piece_of(id)` + `is_special(id)`. */
    template <class PieceFn, class SpecialFn>
    bool fill_allowed_mask(uint32_t vocab_size, int32_t args_id,
                           PieceFn&& piece_of, SpecialFn&& is_special,
                           uint32_t* mask_words, uint32_t num_words) const noexcept {
        if (!mask_words || num_words == 0u || !active_ || !names_) return false;
        std::memset(mask_words, 0, static_cast<size_t>(num_words) * sizeof(uint32_t));

        uint32_t allowed_count = 0u;
        if (args_id >= 0 && static_cast<uint32_t>(args_id) < vocab_size && name_complete()) {
            const uint32_t w = static_cast<uint32_t>(args_id) >> 5;
            if (w < num_words) {
                mask_words[w] |= (1u << (static_cast<uint32_t>(args_id) & 31u));
                ++allowed_count;
            }
        }

        /* Collect unique valid next bytes to filter 99%+ of vocab in O(1) per token! */
        uint64_t first_byte_mask[4]{};
        bool any_ext = false;
        const size_t plen = prefix_.size();
        for (const auto& n : *names_) {
            if (n.size() > plen && n.compare(0u, plen, prefix_) == 0) {
                const uint8_t b = static_cast<uint8_t>(n[plen]);
                first_byte_mask[b >> 6] |= (1ull << (b & 63u));
                any_ext = true;
            }
        }

        if (any_ext) {
            for (uint32_t tid = 0u; tid < vocab_size; ++tid) {
                if (is_special(static_cast<int32_t>(tid))) continue;
                const std::string_view p = piece_of(static_cast<int32_t>(tid));
                if (p.empty()) continue;
                const uint8_t b0 = static_cast<uint8_t>(p[0]);
                if (((first_byte_mask[b0 >> 6] >> (b0 & 63u)) & 1ull) == 0ull) continue;
                if (extends_name(p)) {
                    const uint32_t w = tid >> 5;
                    if (w < num_words) {
                        mask_words[w] |= (1u << (tid & 31u));
                        ++allowed_count;
                    }
                }
            }
        }
        return allowed_count > 0u;
    }

private:
    ToolNameList         names_;
    std::string          prefix_;
    bool                 active_ = false;
    ToolCallLexicalState lex_{};
};

} /* namespace sparkles */
