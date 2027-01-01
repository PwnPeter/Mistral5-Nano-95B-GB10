#pragma once
/*
 * Per-Request Isolated Dual-View PromptViews & Tool-Listing Copy Sources
 * (Clean-room C++17, zero threads, zero locks, zero GPU syncs, < 5 us lookup)
 *
 * Generates virtual copy sources for numbered code listings ("12|", "12:", "12\t",
 * "12->", "L12:", "12 | ") and JSON-escaped tool-call arguments ("old_string"/"new_string")
 * strictly owned per serving slot inside M5ConsensusSuffix (wiped automatically on slot
 * reset/reuse -> zero cross-user leakage).
 *
 * Techniques & Attributions:
 *   - Line-number stripping, CRLF/LF normalization, JSON-string body view & resume window:
 *     adapted from gufo-org/gufo (#2664 & #2696, MIT License, Copyright (c) gufo contributors)
 *     and Strix Halo v1.7.0 prompt_views.h (Apache-2.0).
 *   - Plain tool-result JSON-string extraction & "L12:" / " | " delimiter recognition:
 *     adapted from eugene-kamenev/Infernix-dgx-spark-gb10 (commit b896a969, Apache-2.0).
 */

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <string_view>
#include <vector>

namespace sparkles {
namespace m5 {

namespace prompt_views_detail {

inline constexpr std::string_view kUtf8RightArrow = "\xE2\x86\x92"; /* U+2192 */
inline constexpr uint32_t kViewNone = std::numeric_limits<uint32_t>::max();

inline std::string_view line_at(std::string_view s, size_t at) noexcept {
    const size_t nl = s.find('\n', at);
    return s.substr(at, (nl == std::string_view::npos) ? std::string_view::npos : (nl + 1u - at));
}

inline std::string normalize_crlf(std::string_view src) {
    std::string out;
    out.reserve(src.size());
    for (size_t i = 0u; i < src.size(); ++i) {
        if (src[i] == '\r' && i + 1u < src.size() && src[i + 1u] == '\n') continue;
        out.push_back(src[i]);
    }
    return out;
}

inline uint64_t mix64(uint64_t x) noexcept {
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

inline uint32_t hash4(int32_t a, int32_t b, int32_t c, int32_t d) noexcept {
    uint64_t h = mix64(static_cast<uint32_t>(a));
    h = mix64(h ^ static_cast<uint32_t>(b));
    h = mix64(h ^ static_cast<uint32_t>(c));
    h = mix64(h ^ static_cast<uint32_t>(d));
    return static_cast<uint32_t>(h ^ (h >> 32));
}

} /* namespace prompt_views_detail */

/* Return prefix byte length of a line number + separator ("12|", "12:", "12\t", "12->", "L12:"),
 * plus parsed line number when out_num != nullptr. Returns 0 if not a numbered line. */
inline size_t prompt_view_line_number_len(std::string_view line, uint64_t* out_num = nullptr) noexcept {
    size_t p = 0u;
    while (p < line.size() && (line[p] == ' ' || line[p] == '\t')) ++p;
    if (p < line.size() && line[p] == 'L') ++p;
    const size_t d0 = p;
    uint64_t num = 0ull;
    while (p < line.size() && line[p] >= '0' && line[p] <= '9') {
        if (p - d0 >= 7u) return 0u;
        num = num * 10ull + static_cast<uint64_t>(line[p] - '0');
        ++p;
    }
    if (p == d0) return 0u;
    const size_t d_end = p;
    while (p < line.size() && line[p] == ' ') ++p;
    if (p >= line.size()) return 0u;

    size_t sep_end = 0u;
    if (line[p] == '|' || line[p] == '\t') {
        sep_end = p + 1u;
    } else if (line.substr(p).size() >= prompt_views_detail::kUtf8RightArrow.size() &&
               line.substr(p, prompt_views_detail::kUtf8RightArrow.size()) ==
                   prompt_views_detail::kUtf8RightArrow) {
        sep_end = p + prompt_views_detail::kUtf8RightArrow.size();
    } else if (line[p] == ':' && p == d_end) {
        sep_end = p + 1u;
    } else {
        return 0u;
    }
    if (out_num) *out_num = num;
    return sep_end;
}

/* JSON-string inner body escaping (without surrounding quotes) for matching tool-call arguments. */
inline std::string prompt_view_json_body(std::string_view s) {
    std::string out;
    out.reserve(s.size() + s.size() / 8u);
    for (const char c : s) {
        switch (c) {
            case '\\': out += "\\\\"; break;
            case '"':  out += "\\\""; break;
            case '\n': out += "\\n";  break;
            case '\r': out += "\\r";  break;
            case '\t': out += "\\t";  break;
            case '\b': out += "\\b";  break;
            case '\f': out += "\\f";  break;
            default: {
                const unsigned char uc = static_cast<unsigned char>(c);
                if (uc < 0x20u) {
                    static constexpr char kHex[] = "0123456789abcdef";
                    out += "\\u00";
                    out.push_back(kHex[(uc >> 4) & 0xFu]);
                    out.push_back(kHex[uc & 0xFu]);
                } else {
                    out.push_back(c);
                }
                break;
            }
        }
    }
    return out;
}

/* Extract plain line-number-stripped runs (>= 3 strictly ascending numbered lines) and optional
 * JSON-escaped copy sources from one message text, respecting a saturated byte budget.
 * Zero heap allocations on plain prose without numbered listings when !is_tool_role. */
inline void extract_prompt_view_texts_from_text(std::string_view raw_text,
                                                bool is_tool_role,
                                                bool emit_json_views,
                                                std::vector<std::string>& out,
                                                size_t& remaining_bytes) {
    if (raw_text.size() < 24u || remaining_bytes == 0u) return;

    /* Fast-path pre-scan: avoid copying or normalizing plain prose that has no newlines. */
    if (raw_text.find('\n') == std::string_view::npos) return;

    const bool has_crlf = (raw_text.find("\r\n") != std::string_view::npos);
    std::string norm_buf;
    std::string_view text = raw_text;
    if (has_crlf) {
        norm_buf = prompt_views_detail::normalize_crlf(raw_text);
        text = norm_buf;
    }

    auto push_view = [&](std::string&& s) {
        if (s.size() < 24u || remaining_bytes == 0u) return;
        if (s.size() > remaining_bytes) s.resize(remaining_bytes);
        remaining_bytes -= s.size();
        out.push_back(std::move(s));
    };

    auto strip_run = [](std::string_view run) -> std::string {
        bool all_spaced = true;
        for (size_t p = 0u; p < run.size() && all_spaced;) {
            const std::string_view l = prompt_views_detail::line_at(run, p);
            const size_t n = prompt_view_line_number_len(l);
            all_spaced = (n > 0u) && (l[n - 1u] == ':' || l[n - 1u] == '|') &&
                         (n == l.size() || l[n] == ' ' || l[n] == '\n' || l[n] == '\r');
            p += l.size();
        }
        std::string bare;
        bare.reserve(run.size());
        for (size_t p = 0u; p < run.size();) {
            const std::string_view l = prompt_views_detail::line_at(run, p);
            size_t n = prompt_view_line_number_len(l);
            if (all_spaced && n < l.size() && l[n] == ' ') ++n;
            bare.append(l.substr(n));
            p += l.size();
        }
        return bare;
    };

    std::string plain_tool;
    size_t at = 0u;
    while (at < text.size() && remaining_bytes > 0u) {
        /* Try to match a numbered run of >= 3 strictly ascending lines starting at `at`. */
        size_t end = at;
        size_t run_lines = 0u;
        uint64_t prev_num = 0ull;
        bool have_prev = false;
        while (end < text.size()) {
            const std::string_view l = prompt_views_detail::line_at(text, end);
            uint64_t num = 0ull;
            if (prompt_view_line_number_len(l, &num) == 0u) break;
            if (have_prev && num <= prev_num) break;
            prev_num = num;
            have_prev = true;
            ++run_lines;
            end += l.size();
        }

        if (run_lines >= 3u) {
            const std::string_view run = text.substr(at, end - at);
            std::string bare = strip_run(run);
            if (emit_json_views && remaining_bytes > 0u) {
                std::string jb = prompt_view_json_body(bare);
                push_view(std::move(bare));
                push_view(std::move(jb));
            } else {
                push_view(std::move(bare));
            }
            at = end;
        } else {
            const std::string_view l = prompt_views_detail::line_at(text, at);
            if (is_tool_role && emit_json_views && plain_tool.size() < remaining_bytes) {
                plain_tool.append(l);
            }
            at += l.size();
        }
    }

    /* Infernix b896a969: plain unnumbered tool output (cat, grep, diff) spelled as JSON string body. */
    constexpr size_t kMinPlainToolBytes = 64u;
    if (is_tool_role && emit_json_views && remaining_bytes > 0u &&
        plain_tool.size() >= kMinPlainToolBytes &&
        plain_tool.find_first_of("\n\"\\\t") != std::string::npos) {
        push_view(prompt_view_json_body(plain_tool));
    }
}

/* Extract virtual view texts across a vector of chat messages (templated to avoid header coupling). */
template <typename MessageList>
inline std::vector<std::string> extract_chat_prompt_view_texts(const MessageList& messages,
                                                               bool emit_json_views,
                                                               size_t max_bytes = 262144u) {
    std::vector<std::string> out;
    size_t rem = max_bytes;
    for (const auto& m : messages) {
        if (rem == 0u) break;
        const bool is_tool = (m.role == "tool");
        if (!m.parts.empty()) {
            for (const auto& part : m.parts) {
                if (rem == 0u) break;
                if (!part.text.empty()) {
                    extract_prompt_view_texts_from_text(part.text, is_tool, emit_json_views, out, rem);
                }
            }
        } else if (!m.content.empty()) {
            extract_prompt_view_texts_from_text(m.content, is_tool, emit_json_views, out, rem);
        }
    }
    return out;
}

struct M5PromptViewMatch {
    static constexpr int MAX_TOKENS = 16;
    int32_t  tokens[MAX_TOKENS]{};
    int      count      = 0;
    int      match_len  = 0;
    bool     resumed    = false;
    uint32_t start_pos  = 0u;
};

/* Strictly per-slot isolated 4-gram PromptViews index (owned by M5ConsensusSuffix, zero cross-user state). */
class M5PromptViewIndex {
public:
    static constexpr int      KEY_LEN         = 4;
    static constexpr int      MAX_MATCH       = 64;
    static constexpr int      BUCKETS         = 32768;
    static constexpr int      MAX_PROBE       = 128;
    static constexpr int      MAX_COMPARISONS = 4096;
    static constexpr size_t   MAX_VIEW_TOKENS = 65536u;
    static constexpr uint32_t RESUME_BACK     = 32u;
    static constexpr uint32_t RESUME_WINDOW   = 256u;
    static constexpr int      RESUME_MIN_MATCH = 4;
    static constexpr int32_t  SEP_TOKEN       = -1;

    static inline bool resumes_near(uint32_t from, uint32_t last) noexcept {
        return from + RESUME_BACK >= last && from <= last + RESUME_WINDOW;
    }

    void clear() noexcept {
        toks_.clear();
        prev_.clear();
        if (!head_.empty()) bump_gen();
    }

    bool empty() const noexcept { return toks_.empty(); }
    size_t token_count() const noexcept { return toks_.size(); }

    void set_views(const std::vector<std::vector<int32_t>>& views) {
        clear();
        if (views.empty()) return;
        size_t total = 0u;
        for (const auto& v : views) {
            if (v.size() <= static_cast<size_t>(KEY_LEN)) continue;
            const size_t avail = (total < MAX_VIEW_TOKENS) ? (MAX_VIEW_TOKENS - total) : 0u;
            if (avail <= static_cast<size_t>(KEY_LEN) + 1u) break;
            const size_t take = std::min(v.size(), avail - 1u);
            total += take + 1u;
        }
        if (total == 0u) return;

        ensure_tables();
        toks_.reserve(total);
        prev_.reserve(total);
        for (const auto& v : views) {
            if (v.size() <= static_cast<size_t>(KEY_LEN)) continue;
            const size_t avail = (toks_.size() < MAX_VIEW_TOKENS) ? (MAX_VIEW_TOKENS - toks_.size()) : 0u;
            if (avail <= static_cast<size_t>(KEY_LEN) + 1u) break;
            const size_t take = std::min(v.size(), avail - 1u);
            for (size_t i = 0u; i < take; ++i) {
                const uint32_t idx = static_cast<uint32_t>(toks_.size());
                toks_.push_back(v[i]);
                prev_.push_back(prompt_views_detail::kViewNone);
                if (i >= static_cast<size_t>(KEY_LEN - 1)) {
                    index_at(idx);
                }
            }
            toks_.push_back(SEP_TOKEN);
            prev_.push_back(prompt_views_detail::kViewNone);
        }
    }

    M5PromptViewMatch lookup(const int32_t* hist, int hlen,
                             const int32_t* extra, int elen,
                             int max_tokens,
                             int32_t min_normal_tok,
                             bool has_resume,
                             uint32_t resume_pos) const noexcept {
        M5PromptViewMatch out{};
        if (toks_.empty() || head_.empty() || max_tokens <= 0) return out;
        const int cap = std::min(max_tokens, M5PromptViewMatch::MAX_TOKENS);
        const int qlen = hlen + ((extra && elen > 0) ? elen : 0);
        if (qlen < KEY_LEN) return out;

        auto qget = [&](int i) noexcept -> int32_t {
            return (i < hlen) ? hist[i] : extra[i - hlen];
        };

        const int32_t t0 = qget(qlen - 1);
        const int32_t t1 = qget(qlen - 2);
        const int32_t t2 = qget(qlen - 3);
        const int32_t t3 = qget(qlen - 4);
        if (t0 < min_normal_tok || t1 < 0 || t2 < 0 || t3 < 0) return out;

        const uint32_t b = prompt_views_detail::hash4(t3, t2, t1, t0) & static_cast<uint32_t>(BUCKETS - 1);
        if (head_gen_[b] != gen_) return out;

        int probed = 0;
        int comparisons = 0;
        const size_t tsz = toks_.size();
        for (uint32_t e = head_[b];
             e != prompt_views_detail::kViewNone && probed < MAX_PROBE && comparisons < MAX_COMPARISONS;
             e = prev_[e], ++probed) {
            const uint32_t from = e + 1u;
            if (from >= tsz || toks_[from] == SEP_TOKEN || toks_[from] < min_normal_tok) continue;
            if (e < 3u || toks_[e] != t0 || toks_[e - 1u] != t1 ||
                toks_[e - 2u] != t2 || toks_[e - 3u] != t3) {
                comparisons += 4;
                continue;
            }
            const int max_back = std::min({MAX_MATCH, static_cast<int>(e) + 1, qlen});
            int ml = KEY_LEN;
            while (ml < max_back && toks_[e - static_cast<uint32_t>(ml)] != SEP_TOKEN &&
                   toks_[e - static_cast<uint32_t>(ml)] == qget(qlen - 1 - ml)) {
                ++ml;
            }
            comparisons += ml;

            int follow = 0;
            while (follow < cap && from + static_cast<uint32_t>(follow) < tsz) {
                const int32_t tok = toks_[from + static_cast<uint32_t>(follow)];
                if (tok == SEP_TOKEN || tok < min_normal_tok) break;
                ++follow;
            }
            if (follow <= 0) continue;

            const bool is_res = has_resume && resumes_near(from, resume_pos);
            const bool better =
                (ml > out.match_len) ||
                (ml == out.match_len && is_res && !out.resumed) ||
                (ml == out.match_len && is_res == out.resumed && follow > out.count);
            if (better) {
                out.match_len = ml;
                out.count     = follow;
                out.resumed   = is_res;
                out.start_pos = from;
                for (int i = 0; i < follow; ++i) {
                    out.tokens[i] = toks_[from + static_cast<uint32_t>(i)];
                }
                if (ml == MAX_MATCH && follow == cap) break;
            }
        }
        return out;
    }

private:
    void ensure_tables() {
        if (head_.empty()) {
            head_.assign(static_cast<size_t>(BUCKETS), prompt_views_detail::kViewNone);
            head_gen_.assign(static_cast<size_t>(BUCKETS), 0u);
            gen_ = 1u;
        }
    }

    void bump_gen() noexcept {
        ++gen_;
        if (gen_ == 0u) {
            std::fill(head_gen_.begin(), head_gen_.end(), 0u);
            gen_ = 1u;
        }
    }

    void index_at(uint32_t idx) noexcept {
        const uint32_t b = prompt_views_detail::hash4(
            toks_[idx - 3u], toks_[idx - 2u], toks_[idx - 1u], toks_[idx]) &
            static_cast<uint32_t>(BUCKETS - 1);
        prev_[idx] = (head_gen_[b] == gen_) ? head_[b] : prompt_views_detail::kViewNone;
        head_[b]     = idx;
        head_gen_[b] = gen_;
    }

    std::vector<int32_t>  toks_;
    std::vector<uint32_t> prev_;
    std::vector<uint32_t> head_;
    std::vector<uint32_t> head_gen_;
    uint32_t              gen_ = 1u;
};

} /* namespace m5 */
} /* namespace sparkles */
