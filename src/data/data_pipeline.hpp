#pragma once

#include "flint/types.hpp"

#include <string>
#include <vector>

namespace flint {

// ============================================================================
// 1. Multi-Threaded Cleaner Configuration & Funnel Telemetry
// ============================================================================
struct CleanConfig {
    std::string source_name = "unknown";
    std::string text_field  = "text";     // JSON/Parquet primary text column
    std::string lang_hint   = "auto";     // auto | en | zh | code
    u32 num_threads         = 0;          // 0 = auto
    u64 min_bytes           = 120;        // Drop ultra-short fragments
    u64 max_bytes           = 262144;     // Drop giant minified/dump blobs (>256 KiB)
    u32 min_chars           = 40;         // Minimum Unicode codepoints
    f64 max_symbol_ratio    = 0.35;       // Max non-alnum/non-CJK symbol fraction (relaxed for code)
    f64 max_digit_ratio     = 0.40;       // Max digit fraction (tables/IDs)
    f64 max_dup_line_ratio  = 0.35;       // Max duplicate line fraction
    f64 max_ngram_rep_ratio = 0.25;       // Max repeated 5-gram token/char ratio
    bool mask_pii           = true;       // Scrub emails, phone numbers, China ID numbers
    u64 max_output_bytes    = 0;          // 0 = unlimited; cap total kept bytes per run
    bool verbose            = true;
};

struct CleanStats {
    std::string source_name;
    u64 input_docs          = 0;
    u64 input_bytes         = 0;
    u64 kept_docs           = 0;
    u64 kept_bytes          = 0;
    u64 drop_empty_or_utf8  = 0;
    u64 drop_too_short      = 0;
    u64 drop_too_long       = 0;
    u64 drop_symbol_digit   = 0;
    u64 drop_boilerplate    = 0;
    u64 drop_repetition     = 0;
    u64 pii_redactions      = 0;
    u64 docs_en             = 0;
    u64 docs_zh             = 0;
    u64 docs_code           = 0;
    u64 docs_mixed          = 0;
    f64 elapsed_sec         = 0.0;
    f64 mb_per_sec          = 0.0;

    f64 doc_keep_ratio() const noexcept {
        return input_docs > 0 ? static_cast<f64>(kept_docs) / static_cast<f64>(input_docs) : 0.0;
    }
    f64 byte_keep_ratio() const noexcept {
        return input_bytes > 0 ? static_cast<f64>(kept_bytes) / static_cast<f64>(input_bytes) : 0.0;
    }
};

// Clean raw corpus files (.parquet, .jsonl, .json, .gz, .zst, .txt) into NUL-delimited .fdoc corpus
Status run_cleaner(const std::vector<std::string>& input_paths,
                   const std::string& output_fdoc,
                   const CleanConfig& cfg,
                   CleanStats* stats_out = nullptr);

// Clean a single document in-place (exposed for unit tests); returns empty string if rejected
// and sets reject_reason if non-null.
bool clean_single_document(const std::string& raw,
                           const CleanConfig& cfg,
                           std::string& cleaned_out,
                           u64& pii_count_out,
                           int& reject_bucket_out,
                           int& lang_bucket_out);

// ============================================================================
// 2. Two-Stage Deduplication (Exact 128-bit + SimHash 64-bit LSH) & Eval Decontamination
// ============================================================================
struct DedupConfig {
    u32 num_threads           = 0;
    bool enable_exact         = true;
    bool enable_near_simhash  = true;
    u32 simhash_max_hamming   = 3;       // Hamming distance <= 3 across 64-bit SimHash (4x16-bit bands)
    std::vector<std::string> eval_decontam_paths; // Files whose 13-grams must never appear in train
    bool verbose              = true;
};

struct DedupStats {
    u64 input_docs          = 0;
    u64 input_bytes         = 0;
    u64 kept_docs           = 0;
    u64 kept_bytes          = 0;
    u64 drop_exact_dup      = 0;
    u64 drop_near_simhash   = 0;
    u64 drop_decontaminated = 0;
    u64 eval_ngrams_indexed = 0;
    f64 elapsed_sec         = 0.0;
    f64 mb_per_sec          = 0.0;
};

Status run_dedup(const std::vector<std::string>& input_fdocs,
                 const std::string& output_fdoc,
                 const DedupConfig& cfg,
                 DedupStats* stats_out = nullptr);

// Exposed helpers for unit tests
u64 compute_simhash64(const std::string& text);
void compute_exact_hash128(const std::string& text, u64& hi, u64& lo);

// ============================================================================
// 3. Deterministic Corpus Mixer
// ============================================================================
struct MixSource {
    std::string name;
    std::string path;      // NUL-delimited .fdoc file
    f64         weight = 1.0; // Target byte share weight
    u64         max_bytes = 0; // Optional hard byte cap for this source (0 = derived from total)
};

struct MixConfig {
    u64 target_total_bytes = 0; // 0 = take all documents respecting proportional weights
    u64 seed               = 42;
    bool verbose           = true;
};

struct MixSourceStat {
    std::string name;
    u64 available_docs  = 0;
    u64 available_bytes = 0;
    u64 selected_docs   = 0;
    u64 selected_bytes  = 0;
};

struct MixStats {
    std::vector<MixSourceStat> sources;
    u64 total_docs  = 0;
    u64 total_bytes = 0;
    f64 elapsed_sec = 0.0;
};

Status run_mixer(const std::vector<MixSource>& sources,
                 const std::string& output_fdoc,
                 const MixConfig& cfg,
                 MixStats* stats_out = nullptr);

// ============================================================================
// 4. Standardized Bilingual SFT / DPO / Eval Generators (100% Pure C++20)
// ============================================================================
struct SftPrepStats {
    u64 input_records   = 0;
    u64 kept_records    = 0;
    u64 dropped_records = 0;
    u64 dedup_dropped   = 0;
    u64 total_turns     = 0;
    u64 total_bytes     = 0;
};

struct DpoPrepStats {
    u64 input_records   = 0;
    u64 kept_records    = 0;
    u64 dropped_records = 0;
    u64 dedup_dropped   = 0;
    u64 total_bytes     = 0;
};

struct EvalPrepStats {
    u64 wikitext2_bytes = 0;
    u64 hellaswag_items = 0;
    u64 piqa_items      = 0;
    u64 arc_easy_items  = 0;
    u64 arc_chal_items  = 0;
    u64 ceval_items     = 0;
};

// Normalize SlimOrca / COIG-CQIA / Hermes JSON-mode / ShareGPT files into standard ChatML JSONL:
// {"messages":[{"role":"system|user|assistant","content":"..."}]}
Status prepare_sft_dataset(const std::vector<std::string>& input_paths,
                           const std::string& output_jsonl,
                           u64 max_records = 0,
                           u64 seed = 42,
                           SftPrepStats* stats_out = nullptr);

// Normalize DPO-En-Zh-20k / Intel orca_rlhf into standard DPO JSONL:
// {"system":"...","prompt":"...","chosen":"...","rejected":"..."}
Status prepare_dpo_dataset(const std::vector<std::string>& input_paths,
                           const std::string& output_jsonl,
                           u64 max_records = 0,
                           u64 seed = 42,
                           DpoPrepStats* stats_out = nullptr);

// Balanced 1:1 ZH/EN DPO generator (prevents English drift on bilingual small models)
Status prepare_dpo_balanced_dataset(const std::vector<std::string>& zh_paths,
                                    const std::vector<std::string>& en_paths,
                                    const std::string& output_jsonl,
                                    u64 max_per_lang = 0,
                                    u64 seed = 42,
                                    DpoPrepStats* stats_out = nullptr);

// High-density bilingual SFT builder for Flint-320M:
// Strengthens Chinese QA, summarization/rewriting, and strict bilingual JSON Schema extraction.
struct SftHqConfig {
    std::vector<std::string> coig_paths;
    std::vector<std::string> firefly_paths;
    std::vector<std::string> hermes_json_paths;
    std::vector<std::string> json_training_paths;
    std::vector<std::string> instructie_zh_paths;
    std::vector<std::string> instructie_en_paths;
    std::vector<std::string> slimorca_paths;
    u64 max_coig              = 30000;
    u64 max_firefly_zh        = 18000;
    u64 max_firefly_json_sent = 3000;
    u64 max_hermes_json       = 3000;
    u64 max_json_training     = 6000;
    u64 max_instructie_zh     = 8000;
    u64 max_instructie_en     = 6000;
    u64 max_slimorca          = 18000;
    u64 max_record_bytes      = 4800;
    u64 seed                  = 42;
};

struct SftHqStats {
    u64 kept_coig_zh          = 0;
    u64 kept_firefly_zh       = 0;
    u64 kept_firefly_json     = 0;
    u64 kept_hermes_json      = 0;
    u64 kept_json_training    = 0;
    u64 kept_instructie_zh    = 0;
    u64 kept_instructie_en    = 0;
    u64 kept_slimorca_en      = 0;
    u64 dropped_quality       = 0;
    u64 dropped_invalid_json  = 0;
    u64 dropped_dedup         = 0;
    u64 total_kept            = 0;
    u64 total_json_strict     = 0;
    u64 total_turns           = 0;
    u64 total_bytes           = 0;
};

Status prepare_sft_hq_dataset(const SftHqConfig& cfg,
                              const std::string& output_jsonl,
                              SftHqStats* stats_out = nullptr);

// Phase 2 Balanced SFT-v2 Builder:
// - Strictly caps flat-KV JSON extraction at ~10-12% (bans nested array-of-objects JSON that caused loops)
// - Boosts Chinese QA, faithful summarization/rewriting, concise EN explanations, and clean Python/C++ code
// - Supports optional Qwen4 distilled JSONL fusion with upsampling
struct SftV2Config {
    std::vector<std::string> coig_paths;
    std::vector<std::string> firefly_paths;
    std::vector<std::string> code_alpaca_paths;    // JSON array: {"instruction","input","output"}
    std::vector<std::string> python_code_parquets; // Parquet: instruction, input, output
    std::vector<std::string> instructie_zh_paths;
    std::vector<std::string> instructie_en_paths;
    std::vector<std::string> slimorca_paths;
    std::vector<std::string> distilled_sft_paths;  // Optional Qwen4 distilled JSONL
    std::vector<std::string> eval_decontam_paths;  // Optional eval dirs for 13-gram check
    u64 max_coig              = 28000;
    u64 max_firefly_zh        = 20000;
    u64 max_firefly_json_sent = 2000;
    u64 max_code_sft          = 11000;
    u64 max_instructie_zh     = 4200;
    u64 max_instructie_en     = 3300;
    u64 max_slimorca          = 17000;
    u32 distilled_repeat      = 2;     // Upsample high-value teacher samples cleanly
    u64 max_record_bytes      = 3200;  // Strictly fits T=1024/2048 so <|im_end|> is never truncated
    u64 seed                  = 42;
};

struct SftV2Stats {
    u64 kept_coig_zh          = 0;
    u64 kept_firefly_zh       = 0;
    u64 kept_code_sft         = 0;
    u64 kept_slimorca_en      = 0;
    u64 kept_firefly_json     = 0;
    u64 kept_instructie_zh    = 0;
    u64 kept_instructie_en    = 0;
    u64 kept_distilled        = 0;
    u64 dropped_quality       = 0;
    u64 dropped_nested_json   = 0;
    u64 dropped_dedup         = 0;
    u64 total_kept            = 0;
    u64 total_json_strict     = 0;
    u64 total_turns           = 0;
    u64 total_bytes           = 0;
};

Status prepare_sft_v2_dataset(const SftV2Config& cfg,
                              const std::string& output_jsonl,
                              SftV2Stats* stats_out = nullptr);

// Convert Qwen4 distilled textbook responses JSONL ({"prompt","response"} or {"text"})
// into a clean NUL-delimited .fdoc corpus ready to mix into anneal_distilled.fbin.
// repeat (1..8) allows controlled multi-epoch upsampling (e.g., 4x for annealing textbooks).
Status distill_jsonl_to_fdoc(const std::vector<std::string>& input_jsonls,
                             const std::string& output_fdoc,
                             u64* kept_docs_out = nullptr,
                             u64* kept_bytes_out = nullptr,
                             u32 repeat = 1);

// Generate deterministic, diverse, zero-leakage prompt seeds from cleaned open corpora
// for off-peak Qwen4-35B textbook & golden SFT distillation.
struct DistillPromptGenConfig {
    std::string zh_wiki_fdoc;
    std::string en_wiki_fdoc;
    std::string zh_edu_fdoc;
    std::string en_edu_fdoc;
    std::string instructie_zh_path;
    std::string instructie_en_path;
    u64 num_textbook_prompts = 6000;
    u64 num_sft_prompts      = 6000;
    u64 seed                 = 42;
};

Status generate_distill_prompt_seeds(const DistillPromptGenConfig& cfg,
                                     const std::string& out_textbook_jsonl,
                                     const std::string& out_sft_jsonl,
                                     u64* textbook_count_out = nullptr,
                                     u64* sft_count_out = nullptr);

// Convert raw WikiText-2 zip, PIQA zip, HellaSwag parquet, ARC-Easy/Challenge parquet,
// and C-Eval parquets into clean pure-text/JSONL benchmark files in out_dir.
Status prepare_eval_suite(const std::string& raw_eval_dir,
                          const std::string& clean_eval_dir,
                          EvalPrepStats* stats_out = nullptr);

} // namespace flint
