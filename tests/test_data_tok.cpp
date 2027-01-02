#include "flint/format.hpp"
#include "flint/types.hpp"
#include "../src/data/data_pipeline.hpp"
#include "../src/data/format_readers.hpp"
#include "../src/tokenizer/bpe.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

namespace {

int g_failed = 0;
int g_passed = 0;

#define CHECK(cond, msg)                                                                  \
    do {                                                                                  \
        if (!(cond)) {                                                                    \
            std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, (msg));        \
            ++g_failed;                                                                   \
        } else {                                                                          \
            ++g_passed;                                                                   \
        }                                                                                 \
    } while (0)

std::string make_temp_dir() {
    namespace fs = std::filesystem;
    const std::string dir = (fs::temp_directory_path() / "flint_test_data_tok").string();
    std::error_code ec;
    fs::remove_all(dir, ec);
    fs::create_directories(dir, ec);
    return dir;
}

void test_pretokenizer_lossless() {
    const std::vector<std::string> samples = {
        "Hello, world! It's 2025, and GPT-4 has 1234567890 parameters.",
        "大模型预训练需要高质量的中英文语料与代码：例如 Transformer、SwiGLU、RoPE。",
        "    for (int i = 0; i <= 10; ++i) { out[i] = x[i] != 0 ? 1 : 0; }\n\n",
        "Emoji test: 🚀🔥🧠 & raw bytes \xFF\xFE\x80 end."
    };
    for (const auto& s : samples) {
        std::vector<std::string_view> chunks;
        flint::BPETokenizer::pretokenize_piece(s, chunks);
        std::string joined;
        for (auto sv : chunks) joined.append(sv.data(), sv.size());
        CHECK(joined == s, "Pre-tokenizer must partition input bytes losslessly");
    }

    // Verify digits are split in groups of at most 3
    std::vector<std::string_view> dchunks;
    flint::BPETokenizer::pretokenize_piece("1234567", dchunks);
    CHECK(dchunks.size() == 3 && dchunks[0] == "123" && dchunks[1] == "456" && dchunks[2] == "7",
          "Digits must be chunked in groups of <= 3");
}

void test_bpe_train_save_load_roundtrip(const std::string& tmpdir) {
    std::vector<std::string> docs;
    for (int i = 0; i < 40; ++i) {
        docs.push_back("FlintLM is a pure C++20 and CUDA language model framework with fast BPE tokenization and FlashAttention.");
        docs.push_back("人工智能与大语言模型正在推动科学研究与软件工程的快速发展，高质量中文语料至关重要。");
        docs.push_back("template <typename T> void rmsnorm(const T* x, T* out, int n) { for (int i = 0; i < n; ++i) out[i] = x[i]; }");
    }

    flint::BPETokenizer tok;
    flint::BpeTrainConfig cfg;
    cfg.vocab_size = 640;
    cfg.num_threads = 4;
    cfg.min_pair_freq = 2;
    cfg.min_chunk_freq = 1;
    cfg.verbose = false;

    flint::BpeTrainStats stats{};
    flint::Status st = tok.train_from_documents(docs, cfg, &stats);
    CHECK(st.ok(), "BPE training should succeed");
    CHECK(tok.vocab_size() > flint::BPETokenizer::MERGE_TOKEN_OFFSET && tok.vocab_size() <= 640,
          "Trained vocab size should reflect learned merges");

    // Verify immutable special token contract (IDs 0..7)
    for (flint::u32 i = 0; i < flint::special_tokens::NUM_SPECIAL; ++i) {
        CHECK(tok.token_bytes(static_cast<flint::u16>(i)) == flint::special_tokens::NAMES[i],
              "Special token ID contract must match format.hpp");
    }

    const std::string ftok_path = tmpdir + "/test.ftok";
    st = tok.save(ftok_path);
    CHECK(st.ok(), "Saving .ftok should succeed");

    flint::BPETokenizer loaded;
    st = loaded.load(ftok_path);
    CHECK(st.ok(), "Loading .ftok should succeed");
    CHECK(loaded.vocab_size() == tok.vocab_size(), "Loaded vocab size must match");
    CHECK(loaded.num_merges() == tok.num_merges(), "Loaded merge count must match");

    const std::vector<std::string> tests = {
        "FlintLM pure C++20 language model framework 2025!",
        "大语言模型在中文百科、科技文章与多轮对话上实现无损编解码。🚀",
        "void kernel() { int x = 42; return; }\n\t  indented line",
        std::string("arbitrary binary bytes: \x01\x7F\x80\xC0\xFE\xFF", 30)
    };
    for (const auto& t : tests) {
        const auto ids1 = tok.encode(t, false);
        const auto ids2 = loaded.encode(t, false);
        CHECK(ids1 == ids2, "Saved and reloaded tokenizer must produce identical IDs");
        CHECK(loaded.decode(ids2, false) == t, "Byte-level BPE must roundtrip 100% losslessly");
        CHECK(ids2.size() <= t.size(), "Token count should never exceed byte count");
    }

    // Special token encoding/decoding
    const std::string chat = "<|im_start|><|user|>你好 FlintLM<|im_end|>\n<|im_start|><|assistant|>Hello!<|im_end|><|endoftext|>";
    const auto chat_ids = loaded.encode(chat, true);
    CHECK(chat_ids.size() >= 6 &&
          chat_ids[0] == flint::special_tokens::IM_START &&
          chat_ids[1] == flint::special_tokens::USER &&
          chat_ids.back() == flint::special_tokens::EOT,
          "allow_special=true must emit exact fixed special IDs");
    CHECK(loaded.decode(chat_ids, false) == chat, "Special tokens must roundtrip cleanly");
    CHECK(loaded.decode(chat_ids, true) == "你好 FlintLM\nHello!",
          "skip_special=true must omit special tokens");

    // Verify compression actually reduces token count vs raw bytes on bilingual samples
    const std::string zh_sample = "人工智能与大语言模型正在推动科学研究与软件工程的快速发展，高质量中文语料至关重要。";
    const auto zh_ids = loaded.encode(zh_sample, false);
    CHECK(zh_ids.size() < zh_sample.size() / 2, "Trained BPE should meaningfully compress Chinese UTF-8");

    // Test streaming UTF-8 decoder split mid-codepoint (Chinese 3-byte char "中" = E4 B8 AD)
    flint::Utf8StreamDecoder sdec;
    CHECK(sdec.push("\xE4").empty(), "Incomplete UTF-8 byte 1 must buffer");
    CHECK(sdec.push("\xB8").empty(), "Incomplete UTF-8 byte 2 must buffer");
    CHECK(sdec.push("\xAD" "OK").compare("中OK") == 0, "Completing UTF-8 sequence must emit valid char");
    CHECK(sdec.flush().empty(), "No trailing bytes left to flush");

    // Test .fbin multi-threaded packing + mmap FbinReader verification
    const std::string corpus_path = tmpdir + "/mini.fdoc";
    {
        std::ofstream ofs(corpus_path, std::ios::binary);
        for (int i = 0; i < 20; ++i) {
            ofs.write(docs[static_cast<size_t>(i % 3)].data(),
                      static_cast<std::streamsize>(docs[static_cast<size_t>(i % 3)].size()));
            ofs.put('\0');
        }
    }
    const std::string fbin_path = tmpdir + "/mini.fbin";
    flint::TokenizeFileStats tstats{};
    st = loaded.encode_corpus_to_fbin({corpus_path}, fbin_path, 4, true, true, &tstats);
    CHECK(st.ok(), "Multi-threaded .fbin encoding should succeed");
    CHECK(tstats.input_docs == 20, "Should count 20 NUL-delimited docs");

    flint::FbinReader reader;
    st = reader.open(fbin_path);
    CHECK(st.ok(), "mmap FbinReader should open valid .fbin");
    flint::u16 max_id = 0;
    st = reader.verify(&max_id);
    CHECK(st.ok(), "FbinReader verify should pass");
    CHECK(reader.num_tokens() == tstats.output_tokens, "Header num_tokens must match stats");
    CHECK(max_id < loaded.vocab_size(), "Max token ID must be < vocab_size");

    // Exact bit-for-bit parity with sequential encoding
    std::vector<flint::u16> expected;
    for (int i = 0; i < 20; ++i) {
        loaded.encode_into(docs[static_cast<size_t>(i % 3)], expected, false);
        expected.push_back(flint::special_tokens::EOT);
    }
    CHECK(reader.num_tokens() == expected.size(), "Parallel and sequential token counts must match");
    if (reader.num_tokens() == expected.size()) {
        CHECK(std::memcmp(reader.data(), expected.data(), expected.size() * sizeof(flint::u16)) == 0,
              "Parallel .fbin output must be bit-for-bit identical to sequential encoding");
    }
}

void test_json_and_snappy() {
    flint::JsonValue val;
    const std::string js = R"({"msg":"Hello \u4e2d\u6587 \ud83d\ude80","arr":[1,true,null],"nested":{"k":"v\"\\"}})";
    flint::Status st = flint::parse_json(js, val);
    CHECK(st.ok() && val.is_object(), "RFC8259 JSON parser must parse valid object");
    CHECK(val.get_string("msg") == "Hello 中文 🚀", "JSON Unicode \\uXXXX + surrogate pair decode must work");
    CHECK(val.get("arr") && val.get("arr")->arr_val.size() == 3, "JSON array parsing must match");

    // Hand-crafted Snappy payload: uncompressed len = 10 ("abcabcabca")
    // literal "abc" (tag=(3-1)<<2=8, 'a','b','c'), copy1 len=7 offset=3 (tag=((7-4)<<2)|1=13, off=3)
    const std::vector<flint::u8> snappy_in = {10, 8, 'a', 'b', 'c', 13, 3};
    std::vector<flint::u8> snappy_out;
    st = flint::decompress_snappy(snappy_in.data(), snappy_in.size(), snappy_out);
    CHECK(st.ok(), "Snappy decompression should succeed");
    const std::string s(reinterpret_cast<const char*>(snappy_out.data()), snappy_out.size());
    CHECK(s == "abcabcabca", "Snappy overlapping copy must produce exact string");
}

void test_cleaner_dedup_mixer(const std::string& tmpdir) {
    flint::CleanConfig ccfg;
    ccfg.min_bytes = 60;
    ccfg.min_chars = 20;
    ccfg.mask_pii = true;

    std::string out;
    flint::u64 pii = 0;
    int rej = 0, lang = 0;

    // Good Chinese + PII redaction
    const std::string good_zh =
        "人工智能技术近年来在自然语言处理和计算机视觉领域取得了重大突破。"
        "如需进一步交流，请联系 alice.zhang@example.com 或致电 13812345678，身份证 11010119900101123X。";
    CHECK(flint::clean_single_document(good_zh, ccfg, out, pii, rej, lang),
          "High-quality Chinese doc should pass cleaner");
    CHECK(lang == 1, "Language detector should classify Chinese doc as zh");
    CHECK(pii == 3, "PII scrubber should mask email, phone, and ID");
    CHECK(out.find("<EMAIL>") != std::string::npos &&
          out.find("<PHONE>") != std::string::npos &&
          out.find("<ID_NUM>") != std::string::npos,
          "Scrubbed PII placeholders must be present");

    // Reject too short
    CHECK(!flint::clean_single_document("too short", ccfg, out, pii, rej, lang) && rej == 2,
          "Too-short doc must be dropped");

    // Reject boilerplate
    CHECK(!flint::clean_single_document("Please accept all cookies. We use cookies to improve your browsing experience. 404 Page Not Found.", ccfg, out, pii, rej, lang) && rej == 5,
          "Boilerplate cookie banner must be dropped");

    // Reject repetition spam
    std::string rep;
    for (int i = 0; i < 20; ++i) rep += "Buy cheap watches online best discount offer today!\n";
    CHECK(!flint::clean_single_document(rep, ccfg, out, pii, rej, lang) && rej == 6,
          "Repetitive spam doc must be dropped");

    // Dedup + SimHash near-dup + Eval 13-gram decontamination test
    const std::string in_fdoc = tmpdir + "/dedup_in.fdoc";
    const std::string eval_file = tmpdir + "/eval_probe.txt";
    {
        std::ofstream efs(eval_file, std::ios::binary);
        efs << "The quick brown fox jumps over the lazy dog while studying quantum mechanics in winter.\n";
    }
    const std::string d1 = "Deep learning models trained with rotary positional embeddings generalize well across long context windows in natural language understanding tasks.";
    const std::string d1_exact = "  deep learning models trained with rotary positional embeddings   generalize well across long context windows in natural language understanding tasks.  ";
    const std::string d1_near  = "Deep learning models trained with rotary positional embeddings generalize well across long context windows in natural language understanding tasks!";
    const std::string d_contam = "In our study, the quick brown fox jumps over the lazy dog while studying quantum mechanics in winter is a famous benchmark sentence.";
    const std::string d_unique = "现代操作系统通过虚拟内存分页机制实现进程地址空间隔离与按需调页，有效提升了物理内存利用率与系统稳定性。";
    {
        std::ofstream ofs(in_fdoc, std::ios::binary);
        for (const auto& d : {d1, d1_exact, d1_near, d_contam, d_unique}) {
            ofs.write(d.data(), static_cast<std::streamsize>(d.size()));
            ofs.put('\0');
        }
    }

    flint::DedupConfig dcfg;
    dcfg.num_threads = 2;
    dcfg.simhash_max_hamming = 3;
    dcfg.eval_decontam_paths = {eval_file};
    dcfg.verbose = false;

    const std::string out_fdoc = tmpdir + "/dedup_out.fdoc";
    flint::DedupStats dstats{};
    flint::Status st = flint::run_dedup({in_fdoc}, out_fdoc, dcfg, &dstats);
    CHECK(st.ok(), "Dedup should succeed");
    CHECK(dstats.input_docs == 5, "Dedup input_docs == 5");
    CHECK(dstats.drop_exact_dup == 1, "Exact canonical duplicate should be dropped");
    CHECK(dstats.drop_near_simhash == 1, "SimHash near-duplicate should be dropped");
    CHECK(dstats.drop_decontaminated == 1, "13-gram eval-contaminated doc should be dropped");
    CHECK(dstats.kept_docs == 2, "Only 2 unique clean docs should survive dedup");

    // Deterministic Mixer test (run twice with seed=42 -> byte-for-byte identical)
    const std::string mix1 = tmpdir + "/mix1.fdoc";
    const std::string mix2 = tmpdir + "/mix2.fdoc";
    flint::MixConfig mcfg;
    mcfg.seed = 42;
    mcfg.verbose = false;
    std::vector<flint::MixSource> msrcs = {{"s1", out_fdoc, 1.0, 0}};
    CHECK(flint::run_mixer(msrcs, mix1, mcfg).ok(), "Mixer run 1 should succeed");
    CHECK(flint::run_mixer(msrcs, mix2, mcfg).ok(), "Mixer run 2 should succeed");
    std::ifstream f1(mix1, std::ios::binary), f2(mix2, std::ios::binary);
    std::string b1((std::istreambuf_iterator<char>(f1)), {});
    std::string b2((std::istreambuf_iterator<char>(f2)), {});
    CHECK(!b1.empty() && b1 == b2, "Deterministic mixer with same seed must match byte-for-byte");
}

void test_sft_dpo_standardizers(const std::string& tmpdir) {
    const std::string sft_in = tmpdir + "/sft_raw.jsonl";
    {
        std::ofstream ofs(sft_in, std::ios::binary);
        ofs << "{\"instruction\":\"解释什么是注意力机制\",\"input\":\"\",\"output\":\"注意力机制允许模型在处理序列时动态分配不同位置的权重。\"}\n";
        ofs << "{\"conversations\":[{\"from\":\"system\",\"value\":\"You are Flint.\"},{\"from\":\"human\",\"value\":\"What is 2+2?\"},{\"from\":\"gpt\",\"value\":\"2+2 equals 4.\"}]}\n";
        ofs << "{\"instruction\":\"bad\",\"input\":\"\",\"output\":\"\"}\n"; // should drop
    }
    const std::string sft_out = tmpdir + "/sft_clean.jsonl";
    flint::SftPrepStats sstats{};
    CHECK(flint::prepare_sft_dataset({sft_in}, sft_out, 0, 42, &sstats).ok(), "SFT prep should succeed");
    CHECK(sstats.kept_records == 2 && sstats.dropped_records == 1, "SFT prep should keep 2 valid and drop 1 empty");

    const std::string dpo_in = tmpdir + "/dpo_raw.jsonl";
    {
        std::ofstream ofs(dpo_in, std::ios::binary);
        ofs << "{\"system\":\"\",\"question\":\"How to sort in C++?\",\"chosen\":\"Use std::sort from <algorithm> with O(N log N) complexity.\",\"rejected\":\"Just loop forever.\"}\n";
        ofs << "{\"system\":\"\",\"question\":\"Same answer\",\"chosen\":\"identical text here\",\"rejected\":\"identical text here\"}\n"; // drop
    }
    const std::string dpo_out = tmpdir + "/dpo_clean.jsonl";
    flint::DpoPrepStats pstats{};
    CHECK(flint::prepare_dpo_dataset({dpo_in}, dpo_out, 0, 42, &pstats).ok(), "DPO prep should succeed");
    CHECK(pstats.kept_records == 1 && pstats.dropped_records == 1, "DPO prep should keep 1 valid pair and drop identical pair");

    // Test SFT-HQ builder (strict JSON validation, InstructIE bilingual extraction, Firefly summary/sentiment)
    const std::string jt_in = tmpdir + "/jt.json";
    {
        std::ofstream ofs(jt_in, std::ios::binary);
        ofs << R"([{"query":"Give city info","schema":"{\"type\":\"object\"}","response":"```json\n{\"city\": \"Tokyo\", \"country\": \"Japan\"}\n```"},
                   {"query":"Bad json","schema":"{}","response":"not a json object"}])";
    }
    const std::string ie_zh_in = tmpdir + "/ie_zh.json";
    {
        std::ofstream ofs(ie_zh_in, std::ios::binary);
        ofs << R"({"input":"清华大学位于北京市海淀区，创建于1911年。","relation":[{"head":"清华大学","relation":"位于","tail":"北京市"},{"head":"清华大学","relation":"创建时间","tail":"1911年"}]})" << "\n";
    }
    const std::string ff_in = tmpdir + "/ff.jsonl";
    {
        std::ofstream ofs(ff_in, std::ios::binary);
        ofs << R"({"kind":"Summary","input":"请总结这段新闻：今天上海发布了新一代开源工业编译器，大幅提升研发效率。","target":"上海发布新一代开源工业编译器。"})" << "\n";
        ofs << R"({"kind":"SentimentAnalyze","input":"判断下面评论情感：\n这家餐厅服务热情，菜品新鲜美味，非常推荐！","target":"积极"})" << "\n";
        ofs << R"({"kind":"Couplet","input":"上联：春风吹绿柳","target":"下联：瑞雪兆丰年"})" << "\n";
    }
    flint::SftHqConfig hcfg;
    hcfg.json_training_paths = {jt_in};
    hcfg.instructie_zh_paths = {ie_zh_in};
    hcfg.firefly_paths       = {ff_in};
    flint::SftHqStats hstats{};
    const std::string hq_out = tmpdir + "/sft_hq.jsonl";
    CHECK(flint::prepare_sft_hq_dataset(hcfg, hq_out, &hstats).ok(), "SFT-HQ builder should succeed");
    CHECK(hstats.kept_json_training == 1 && hstats.dropped_invalid_json == 1, "SFT-HQ must keep valid JSON and drop broken JSON");
    CHECK(hstats.kept_instructie_zh == 1, "SFT-HQ must convert grounded InstructIE triple into flat JSON");
    CHECK(hstats.kept_firefly_zh == 1 && hstats.kept_firefly_json == 1, "SFT-HQ must keep Summary + Sentiment JSON and drop Couplet");
    CHECK(hstats.total_json_strict == 3 && hstats.total_kept == 4, "SFT-HQ total and strict JSON counts must match");

    // Test Phase 2 SFT-v2 builder: bans nested/pseudo JSON & BIO lists, strips <think>, accepts code + distilled
    const std::string coig_in = tmpdir + "/coig_v2.jsonl";
    {
        std::ofstream ofs(coig_in, std::ios::binary);
        // Valid clean Chinese explanation
        ofs << R"({"instruction":"简要说明什么是哈希表。","input":"","output":"哈希表通过哈希函数将键映射到数组槽位，实现平均常数时间复杂度的查找与插入。"})" << "\n";
        // Valid short math/code numeric list -> must be kept!
        ofs << R"({"instruction":"请写出斐波那契数列前十项的列表形式。","input":"","output":"[0, 1, 1, 2, 3, 5, 8, 13, 21, 34]"})" << "\n";
        // Pseudo-JSON / malformed brace from NLP tagging -> must be rejected!
        ofs << R"({"instruction":"判断事件类型","input":"","output":"{\"EVENT_TYPE\":亏损}"})" << "\n";
        // Array-of-objects / BIO list -> must be rejected!
        ofs << R"({"instruction":"抽取出实体列表","input":"","output":"[{\"text\": \"日本\", \"label\": \"GPE\"}]"})" << "\n";
        // Double-nested JSON object array [[{...}]] -> must be rejected!
        ofs << R"({"instruction":"抽取嵌套实体","input":"","output":"[[{\"type\": \"组织机构\", \"span\": \"中文期刊阅览室\", \"offset\": [27, 34]}]]"})" << "\n";
        // Integer-encoded BIO tag array -> must be rejected!
        ofs << R"({"instruction":"输出整数序列标注","input":"","output":"[0, 0, 0, 0, 0, 0, 5, 6, 6, 0, 0, 0, 0, 0]"})" << "\n";
        // Space-delimited BIO sequence labeling -> must be rejected!
        ofs << R"({"instruction":"给句子做命名实体序列标注","input":"","output":"O O O O B-PER.NOM I-PER.NOM O O B-ORG E-ORG O O"})" << "\n";
    }
    const std::string code_in = tmpdir + "/code_alpaca.json";
    {
        std::ofstream ofs(code_in, std::ios::binary);
        ofs << R"([{"instruction":"Write iterative Fibonacci in Python.","input":"","output":"def fib(n):\n    a, b = 0, 1\n    for _ in range(n):\n        a, b = b, a + b\n    return a"}])";
    }
    const std::string dist_in = tmpdir + "/distill_sft.jsonl";
    {
        std::ofstream ofs(dist_in, std::ios::binary);
        // Valid flat JSON with <think> block stripped
        ofs << R"({"id":"d1","task":"json_extract","prompt":"Extract name and city.","response":"<think>reasoning</think>{\"name\": \"Li\", \"city\": \"Shenzhen\"}"})" << "\n";
        // Invalid nested array JSON -> must be rejected!
        ofs << R"({"id":"d2","task":"json_extract","prompt":"Extract list.","response":"{\"items\": [{\"name\": \"London\"}]}"})" << "\n";
        // Non-JSON boundary emitting accidental JSON -> must be rejected!
        ofs << R"({"id":"d3","task":"non_json_boundary","prompt":"Summarize in prose.","response":"{\"bad\": \"json\"}"})" << "\n";
        // Valid non-JSON boundary prose
        ofs << R"({"id":"d4","task":"non_json_boundary","prompt":"Summarize attention in plain prose.","response":"Attention lets each token dynamically weight all previous tokens according to query-key similarity."})" << "\n";
    }
    flint::SftV2Config v2cfg;
    v2cfg.coig_paths          = {coig_in};
    v2cfg.code_alpaca_paths   = {code_in};
    v2cfg.instructie_zh_paths = {ie_zh_in};
    v2cfg.distilled_sft_paths = {dist_in};
    v2cfg.distilled_repeat    = 1;
    flint::SftV2Stats v2stats{};
    const std::string v2_out = tmpdir + "/sft_v2.jsonl";
    CHECK(flint::prepare_sft_v2_dataset(v2cfg, v2_out, &v2stats).ok(), "SFT-v2 builder should succeed");
    CHECK(v2stats.kept_coig_zh == 2 && v2stats.kept_code_sft == 1 && v2stats.kept_instructie_zh == 1, "SFT-v2 must keep clean COIG (incl. short math list), code & flat IE JSON");
    CHECK(v2stats.kept_distilled == 2 && v2stats.dropped_nested_json == 7, "SFT-v2 must strip <think> and reject pseudo/nested/double-array/int-BIO/space-BIO/boundary JSON");
    CHECK(v2stats.total_json_strict == 2 && v2stats.total_kept == 6, "SFT-v2 total & flat JSON counts must match");

    // Test distill_jsonl_to_fdoc
    const std::string dist_tb = tmpdir + "/distill_tb.jsonl";
    {
        std::ofstream ofs(dist_tb, std::ios::binary);
        ofs << R"({"id":"t1","response":"<think>plan</think>Rotary Position Embedding (RoPE) encodes relative token distances directly inside attention dot products by rotating query and key sub-vectors in two-dimensional planes, preserving length generalization cleanly."})" << "\n";
    }
    flint::u64 tb_docs = 0, tb_bytes = 0;
    CHECK(flint::distill_jsonl_to_fdoc({dist_tb}, tmpdir + "/tb.fdoc", &tb_docs, &tb_bytes, 3).ok(), "distill_jsonl_to_fdoc should succeed");
    CHECK(tb_docs == 3 && tb_bytes > 360, "distill_jsonl_to_fdoc should strip think tags and upsample 3x cleanly");
}

} // namespace

int main() {
    const std::string tmpdir = make_temp_dir();
    test_pretokenizer_lossless();
    test_bpe_train_save_load_roundtrip(tmpdir);
    test_json_and_snappy();
    test_cleaner_dedup_mixer(tmpdir);
    test_sft_dpo_standardizers(tmpdir);

    std::error_code ec;
    std::filesystem::remove_all(tmpdir, ec);

    std::printf("[test_data_tok] passed=%d failed=%d\n", g_passed, g_failed);
    return (g_failed == 0) ? 0 : 1;
}
