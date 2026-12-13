// test-moe-expert-index.cpp
//
// Unit tests for llama_moe_expert_index (find, ranges_for) and a facts cross-check
// that rebuilds the index from GGUF tensor info and compares it with
// facts/model_facts_gptoss_mxfp4.json (or $GPTOSS_FACTS). The facts case reads
// GGUF metadata only, no weights.
//
// Usage:
//   test-moe-expert-index --case=unit
//   test-moe-expert-index --case=facts --model=PATH [--facts=PATH] [--mutate=offset]
// Cases: unit | facts | all
// Mutations: offset | none

#include "../src/llama-moe-expert-index.h"
#include "../src/llama-moe-ssd-reader.h"

#include "gguf.h"
#include "ggml.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <string>
#include <vector>

#if defined(__linux__)
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

using json = nlohmann::json;

static int g_fail = 0;
static bool g_verbose_checks = true;
static int g_quiet_pass = 0;

static void check(bool ok, const char * what, const std::string & detail = "") {
    if (ok) {
        if (!g_verbose_checks) {
            g_quiet_pass++;
            return;
        }
        std::printf("PASS %s\n", what);
    } else {
        std::printf("FAIL %s%s%s\n", what, detail.empty() ? "" : ": ", detail.c_str());
        g_fail++;
    }
}

static void sort_index(llama_moe_expert_index & idx) {
    std::sort(idx.entries.begin(), idx.entries.end(),
            [](const llama_moe_expert_entry & a, const llama_moe_expert_entry & b) {
                if (a.layer  != b.layer)  { return a.layer  < b.layer; }
                if (a.kind   != b.kind)   { return a.kind   < b.kind; }
                return a.expert < b.expert;
            });
}

static void case_unit() {
    llama_moe_expert_index idx;
    idx.entries.push_back({0, 100, 50, 3, LLAMA_MOE_EXPERT_KIND_UP,   1});
    idx.entries.push_back({0, 300, 10, 3, LLAMA_MOE_EXPERT_KIND_UP,   2});
    idx.entries.push_back({0, 150, 50, 3, LLAMA_MOE_EXPERT_KIND_UP,   0});
    idx.entries.push_back({0, 290, 10, 3, LLAMA_MOE_EXPERT_KIND_UP,   3});
    idx.entries.push_back({1, 500, 20, 0, LLAMA_MOE_EXPERT_KIND_GATE, 0});
    idx.shards = {"/tmp/shard0"};
    idx.n_expert = 4;
    idx.n_layer = 2;
    for (const auto & e : idx.entries) {
        idx.total_bytes += e.nbytes;
    }
    sort_index(idx);

    check(idx.entries.size() == 5, "unit: entry count");

    const auto * e = idx.find(3, LLAMA_MOE_EXPERT_KIND_UP, 2);
    check(e != nullptr && e->offs == 300 && e->nbytes == 10 && e->shard == 0, "unit: find exact");
    check(idx.find(3, LLAMA_MOE_EXPERT_KIND_UP, 9) == nullptr, "unit: find missing expert");
    check(idx.find(2, LLAMA_MOE_EXPERT_KIND_UP, 0) == nullptr, "unit: find missing layer");
    check(idx.find(3, LLAMA_MOE_EXPERT_KIND_DOWN, 0) == nullptr, "unit: find missing kind");

    const auto ranges = idx.ranges_for(0);
    check(ranges.size() == 2, "unit: ranges_for merge count", std::to_string(ranges.size()));
    check(!ranges.empty() && ranges[0].first == 100 && ranges[0].second == 200, "unit: merge adjacent");
    check(ranges.size() > 1 && ranges[1].first == 290 && ranges[1].second == 310, "unit: merge overlap");

    const auto r1 = idx.ranges_for(1);
    check(r1.size() == 1 && r1[0].first == 500 && r1[0].second == 520, "unit: ranges_for other shard");
    check(idx.ranges_for(7).empty(), "unit: ranges_for unknown shard");

    llama_moe_expert_index empty;
    check(empty.empty() && empty.find(0, 0, 0) == nullptr && empty.ranges_for(0).empty(), "unit: empty index");
}

struct facts_tensor {
    std::string name;
    std::string kind;
    int32_t layer = -1;
    int32_t n_expert = 0;
    int64_t nbytes_per_expert = 0;
    std::vector<uint64_t> expert_abs;
};

static const char * kind_name(int32_t kind) {
    switch (kind) {
        case LLAMA_MOE_EXPERT_KIND_GATE:    return "gate";
        case LLAMA_MOE_EXPERT_KIND_UP:      return "up";
        case LLAMA_MOE_EXPERT_KIND_DOWN:    return "down";
        case LLAMA_MOE_EXPERT_KIND_GATE_UP: return "gate_up";
    }
    return "?";
}

static int32_t kind_from_name(const std::string & s) {
    if (s == "gate")    { return LLAMA_MOE_EXPERT_KIND_GATE; }
    if (s == "up")      { return LLAMA_MOE_EXPERT_KIND_UP; }
    if (s == "down")    { return LLAMA_MOE_EXPERT_KIND_DOWN; }
    if (s == "gate_up") { return LLAMA_MOE_EXPERT_KIND_GATE_UP; }
    return -1;
}

// same naming rule as the loader: blk.<layer>.ffn_<kind>_exps.weight
static bool parse_expert_name(const std::string & name, int32_t & layer, int32_t & kind) {
    unsigned l = 0;
    char buf[32] = {0};
    if (std::sscanf(name.c_str(), "blk.%u.%31s", &l, buf) != 2) {
        return false;
    }
    const std::string rest = buf;
    std::string k;
    if (rest == "ffn_gate_exps.weight")    { k = "gate"; }
    else if (rest == "ffn_up_exps.weight") { k = "up"; }
    else if (rest == "ffn_down_exps.weight") { k = "down"; }
    else if (rest == "ffn_gate_up_exps.weight") { k = "gate_up"; }
    else { return false; }
    layer = (int32_t) l;
    kind  = kind_from_name(k);
    return kind >= 0;
}

static int case_facts(const std::string & model_path, const std::string & facts_path, bool mutate_offset,
        const std::string & dump_path = "") {
    std::ifstream in(facts_path);
    if (!in) {
        std::printf("FAIL facts: cannot open %s\n", facts_path.c_str());
        return 1;
    }
    json facts;
    in >> facts;

    std::vector<facts_tensor> ft;
    const bool facts_have_experts = facts.contains("expert_tensors");
    const json & src = facts_have_experts ? facts.at("expert_tensors") : facts.at("tensors");
    for (const auto & t : src) {
        if (!facts_have_experts && t.value("class", "") != "expert") {
            continue;
        }
        facts_tensor f;
        f.name = t.at("name").get<std::string>();
        f.kind = t.at("expert_kind").get<std::string>();
        f.layer = t.at("layer").get<int32_t>();
        f.n_expert = t.at("n_expert").get<int32_t>();
        f.nbytes_per_expert = t.at("bytes_per_expert").get<int64_t>();
        for (const auto & v : t.at("expert_abs")) {
            f.expert_abs.push_back(v.get<uint64_t>());
        }
        ft.push_back(std::move(f));
    }
    check(!ft.empty(), "facts: expert tensors found", std::to_string(ft.size()));

    gguf_init_params gp;
    gp.no_alloc = true;
    gp.ctx = nullptr;
    gguf_context * gf = gguf_init_from_file(model_path.c_str(), gp);
    if (!gf) {
        std::printf("FAIL facts: cannot read GGUF metadata %s\n", model_path.c_str());
        return 1;
    }

    const int64_t data_offset = (int64_t) gguf_get_data_offset(gf);
    check(data_offset == facts.at("model").at("data_offset_bytes").get<int64_t>(), "facts: data offset");

    llama_moe_expert_index idx;
    idx.shards = {model_path};

    std::map<std::string, const facts_tensor *> by_name;
    for (const auto & f : ft) {
        by_name[f.name] = &f;
    }

    int n_seen = 0;
    g_verbose_checks = false;
    const int quiet_before = g_quiet_pass;
    for (int64_t i = 0; i < gguf_get_n_tensors(gf); ++i) {
        const std::string name = gguf_get_tensor_name(gf, i);
        int32_t layer = -1;
        int32_t kind = -1;
        if (!parse_expert_name(name, layer, kind)) {
            continue;
        }
        n_seen++;
        const auto it = by_name.find(name);
        check(it != by_name.end(), ("facts: tensor in facts: " + name).c_str());
        if (it == by_name.end()) {
            continue;
        }
        const facts_tensor & f = *it->second;
        check(f.layer == layer, ("facts: layer matches: " + name).c_str());
        check(f.kind == kind_name(kind), ("facts: kind matches: " + name).c_str());

        const uint64_t tensor_offs = (uint64_t) data_offset + gguf_get_tensor_offset(gf, i);
        const int64_t tensor_bytes = (int64_t) gguf_get_tensor_size(gf, i);
        check(tensor_bytes % f.n_expert == 0, ("facts: tensor tiles into experts: " + name).c_str());
        const int64_t per = tensor_bytes / f.n_expert;
        check(per == f.nbytes_per_expert, ("facts: bytes per expert matches: " + name).c_str());

        for (int32_t e = 0; e < f.n_expert; ++e) {
            uint64_t offs = tensor_offs + (uint64_t) e * (uint64_t) per;
            if (mutate_offset && e == f.n_expert / 2 && layer == 0) {
                offs += 1; // one byte off, must be caught below
            }
            idx.entries.push_back({0, offs, (uint32_t) per, layer, kind, e});
            idx.total_bytes += (uint32_t) per;
        }
    }
    gguf_free(gf);
    g_verbose_checks = true;
    check(g_quiet_pass > quiet_before, "facts: per-tensor assertions ran",
          std::to_string(g_quiet_pass - quiet_before));

    check(n_seen == (int) ft.size(), "facts: every facts expert tensor is in the GGUF",
          std::to_string(n_seen) + "/" + std::to_string(ft.size()));
    check(!idx.entries.empty() && idx.total_bytes > 0, "facts: index is not empty");

    sort_index(idx);

    int bad_offs = 0;
    int bad_bytes = 0;
    size_t checked = 0;
    for (const auto & f : ft) {
        for (int32_t e = 0; e < f.n_expert; ++e) {
            const auto * ent = idx.find(f.layer, kind_from_name(f.kind), e);
            if (ent == nullptr) {
                std::printf("FAIL facts: missing entry layer %d kind %s expert %d\n",
                        f.layer, f.kind.c_str(), e);
                g_fail++;
                continue;
            }
            checked++;
            if (ent->offs != f.expert_abs.at((size_t) e)) {
                if (bad_offs < 3) {
                    std::printf("FAIL facts: offset layer %d kind %s expert %d: %llu != %llu\n",
                            f.layer, f.kind.c_str(), e,
                            (unsigned long long) ent->offs,
                            (unsigned long long) f.expert_abs.at((size_t) e));
                }
                bad_offs++;
            }
            if (ent->nbytes != (uint32_t) f.nbytes_per_expert) {
                bad_bytes++;
            }
        }
    }
    check(bad_offs == 0, "facts: every entry offset equals the inspector",
          std::to_string(bad_offs) + " mismatches");
    check(bad_bytes == 0, "facts: every entry size equals the inspector",
          std::to_string(bad_bytes) + " mismatches");
    check(checked == idx.entries.size(), "facts: every entry was checked",
          std::to_string(checked) + "/" + std::to_string(idx.entries.size()));

    const auto ranges = idx.ranges_for(0);
    uint64_t covered = 0;
    bool overlap = false;
    for (size_t i = 0; i < ranges.size(); ++i) {
        if (i > 0 && ranges[i].first < ranges[i - 1].second) {
            overlap = true;
        }
        covered += ranges[i].second - ranges[i].first;
    }
    check(!overlap, "facts: ranges_for has no overlaps");
    check(covered == idx.total_bytes, "facts: ranges_for covers all expert bytes",
          std::to_string(covered) + "/" + std::to_string(idx.total_bytes));
    check((uint64_t) facts.at("summary").at("total_expert_bytes").get<uint64_t>() == idx.total_bytes,
          "facts: total expert bytes matches the facts summary");

    std::printf("facts: entries=%zu bytes=%llu ranges=%zu\n", idx.entries.size(),
            (unsigned long long) idx.total_bytes, ranges.size());

    if (!dump_path.empty()) {
        FILE * f = std::fopen(dump_path.c_str(), "wb");
        if (!f) {
            std::printf("FAIL facts: cannot write %s\n", dump_path.c_str());
            return 1;
        }
        std::fprintf(f, "# shards %zu entries %zu\n", idx.shards.size(), idx.entries.size());
        for (size_t s = 0; s < idx.shards.size(); ++s) {
            std::fprintf(f, "SHARD %zu %s\n", s, idx.shards[s].c_str());
        }
        for (const auto & e : idx.entries) {
            std::fprintf(f, "ENTRY %d %d %d %u %llu %u\n", e.layer, e.kind, e.expert,
                    (unsigned) e.shard, (unsigned long long) e.offs, (unsigned) e.nbytes);
        }
        std::fclose(f);
        std::printf("facts: index dump written to %s\n", dump_path.c_str());
    }

    return g_fail == 0 ? 0 : 1;
}

struct dump_entry {
    int32_t layer;
    int32_t kind;
    int32_t expert;
    uint16_t shard;
    uint64_t offs;
    uint32_t nbytes;
};

static const char * last_error_text() {
    const char * p = llama_moe_ssd::get_last_error();
    return p ? p : "(no error message)";
}

// compares the phase 04 reader's bytes with the mmap at every dumped index entry
static int case_bytes(const std::string & index_path, size_t limit, bool mutate_offset) {
#if !defined(__linux__)
    (void) index_path;
    (void) limit;
    std::printf("SKIP bytes: linux only\n");
    return 0;
#else
    std::ifstream in(index_path);
    if (!in) {
        std::printf("FAIL bytes: cannot open %s\n", index_path.c_str());
        return 1;
    }

    std::map<uint16_t, std::string> shards;
    std::vector<dump_entry> entries;
    std::string line;
    while (std::getline(in, line)) {
        if (line.rfind("SHARD ", 0) == 0) {
            unsigned s = 0;
            char path[4096] = {0};
            if (std::sscanf(line.c_str(), "SHARD %u %4095s", &s, path) == 2) {
                shards[(uint16_t) s] = path;
            }
        } else if (line.rfind("ENTRY ", 0) == 0) {
            dump_entry e{};
            unsigned s = 0, nb = 0;
            unsigned long long offs = 0;
            if (std::sscanf(line.c_str(), "ENTRY %d %d %d %u %llu %u",
                        &e.layer, &e.kind, &e.expert, &s, &offs, &nb) == 6) {
                e.shard = (uint16_t) s;
                e.offs = offs;
                e.nbytes = nb;
                entries.push_back(e);
            }
        }
    }

    check(!shards.empty(), "bytes: shards in index dump", std::to_string(shards.size()));
    check(!entries.empty(), "bytes: entries in index dump", std::to_string(entries.size()));
    if (entries.empty()) {
        return 1;
    }
    if (limit > 0 && entries.size() > limit) {
        entries.resize(limit);
    }

    std::map<uint16_t, std::pair<void *, size_t>> maps;
    for (const auto & s : shards) {
        const int fd = open(s.second.c_str(), O_RDONLY);
        if (fd < 0) {
            std::printf("FAIL bytes: open %s: %s\n", s.second.c_str(), std::strerror(errno));
            g_fail++;
            continue;
        }
        struct stat st;
        if (fstat(fd, &st) != 0) {
            close(fd);
            g_fail++;
            continue;
        }
        void * addr = mmap(nullptr, (size_t) st.st_size, PROT_READ, MAP_SHARED, fd, 0);
        close(fd);
        if (addr == MAP_FAILED) {
            std::printf("FAIL bytes: mmap %s: %s\n", s.second.c_str(), std::strerror(errno));
            g_fail++;
            continue;
        }
        maps[s.first] = std::make_pair(addr, (size_t) st.st_size);
    }

    llama_moe_ssd::config cfg;
    cfg.require_direct = false; // fall back to buffered where O_DIRECT is unsupported
    std::map<uint16_t, llama_moe_ssd::reader *> readers;
    for (const auto & s : shards) {
        llama_moe_ssd::reader * r = llama_moe_ssd::open(s.second.c_str(), cfg);
        check(r != nullptr, ("bytes: reader open shard " + std::to_string(s.first)).c_str(),
              last_error_text());
        readers[s.first] = r;
    }

    size_t compared = 0;
    size_t bad = 0;
    std::vector<uint8_t> buf;
    for (const auto & e : entries) {
        const auto m = maps.find(e.shard);
        const auto rr = readers.find(e.shard);
        if (m == maps.end() || rr == readers.end() || rr->second == nullptr) {
            bad++;
            continue;
        }
        if (e.offs + e.nbytes > m->second.second) {
            if (bad < 3) {
                std::printf("FAIL bytes: entry beyond shard: layer %d kind %d expert %d\n",
                        e.layer, e.kind, e.expert);
            }
            bad++;
            continue;
        }
        buf.resize(e.nbytes);
        // the mutation reads one byte past the dump's offset; the mmap side stays at the dump offset
        const uint64_t read_offs = (mutate_offset && compared == 0 && bad == 0) ? e.offs + 1 : e.offs;
        const auto st = llama_moe_ssd::read(rr->second, read_offs, e.nbytes, buf.data());
        if (st != llama_moe_ssd::status::ok) {
            if (bad < 3) {
                std::printf("FAIL bytes: read layer %d kind %d expert %d: %s\n",
                        e.layer, e.kind, e.expert, last_error_text());
            }
            bad++;
            continue;
        }
        if (std::memcmp((const char *) m->second.first + e.offs, buf.data(), e.nbytes) != 0) {
            if (bad < 3) {
                std::printf("FAIL bytes: mismatch layer %d kind %d expert %d\n",
                        e.layer, e.kind, e.expert);
            }
            bad++;
            continue;
        }
        compared++;
    }
    for (auto & rr : readers) {
        if (rr.second) {
            llama_moe_ssd::close(rr.second);
        }
    }
    for (auto & m : maps) {
        munmap(m.second.first, m.second.second);
    }

    check(bad == 0, "bytes: reader bytes equal mmap bytes for every entry",
          std::to_string(bad) + " bad of " + std::to_string(entries.size()));
    std::printf("bytes: compared=%zu entries=%zu\n", compared, entries.size());
    return g_fail == 0 ? 0 : 1;
#endif
}

int main(int argc, char ** argv) {
    std::string cs = "unit";
    std::string model;
    std::string index_path;
    std::string dump_path;
    size_t limit = 0;
    std::string facts_path = std::getenv("GPTOSS_FACTS") ? std::getenv("GPTOSS_FACTS")
        : "/home/kuchibachisa/moe-ssd-bench/facts/model_facts_gptoss_mxfp4.json";
    std::string mutate = "none";

    for (int i = 1; i < argc; ++i) {
        const std::string k = argv[i];
        auto need = [&](const char * what) -> std::string {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "missing value for %s\n", what);
                std::exit(2);
            }
            return argv[++i];
        };
        if      (k.rfind("--case=", 0) == 0)  { cs = k.substr(7); }
        else if (k.rfind("--model=", 0) == 0) { model = k.substr(8); }
        else if (k.rfind("--facts=", 0) == 0) { facts_path = k.substr(8); }
        else if (k.rfind("--index=", 0) == 0) { index_path = k.substr(8); }
        else if (k.rfind("--dump-index=", 0) == 0) { dump_path = k.substr(13); }
        else if (k.rfind("--limit=", 0) == 0) { limit = (size_t) std::strtoull(k.c_str() + 8, nullptr, 10); }
        else if (k.rfind("--mutate=", 0) == 0) { mutate = k.substr(9); }
        else if (k == "--case")  { cs = need("--case"); }
        else if (k == "--model") { model = need("--model"); }
        else if (k == "--facts") { facts_path = need("--facts"); }
        else if (k == "--index") { index_path = need("--index"); }
        else if (k == "--limit") { limit = (size_t) std::strtoull(need("--limit").c_str(), nullptr, 10); }
        else {
            std::fprintf(stderr, "unknown arg %s\n", k.c_str());
            return 2;
        }
    }

    if (cs == "unit" || cs == "all") {
        case_unit();
    }
    if (cs == "facts" || cs == "all") {
        if (model.empty()) {
            std::fprintf(stderr, "--model required for --case=%s\n", cs.c_str());
            return 2;
        }
        if (mutate != "none" && mutate != "offset") {
            std::fprintf(stderr, "unknown mutate mode %s\n", mutate.c_str());
            return 2;
        }
        const int rc = case_facts(model, facts_path, mutate == "offset", dump_path);
        if (rc != 0 && g_fail == 0) {
            g_fail = 1;
        }
    }
    if (cs == "bytes" || cs == "all") {
        if (index_path.empty()) {
            std::fprintf(stderr, "--index required for --case=bytes\n");
            return 2;
        }
        const int rc = case_bytes(index_path, limit, mutate == "offset");
        if (rc != 0 && g_fail == 0) {
            g_fail = 1;
        }
    }

    if (g_fail != 0) {
        std::printf("RESULT FAIL %d\n", g_fail);
        return 1;
    }
    std::printf("RESULT PASS\n");
    return 0;
}
