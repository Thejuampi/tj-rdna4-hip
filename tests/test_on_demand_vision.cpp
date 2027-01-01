// CPU only. Compare lazy image placement with the DLL's native mixed prompt.
#include "vision_session.h"
#include "tokenizer.h"
#include <windows.h>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <stdexcept>

using namespace rdna4;
#define CHECK(x) do { if (!(x)) throw std::runtime_error("line " + std::to_string(__LINE__) + ": " #x); } while (0)

int main(int argc, char** argv) {
  std::string error;
  try {
    CHECK(argc == 4);
    Tokenizer tok;
    CHECK(tok.load(argv[1], &error));
    ProjectorConfig cfg;
    cfg.path = argv[2];
    cfg.threads = 8;
    cfg.on_demand = true;
    cfg.image_max_tokens = 256;
    cfg.max_images = 2;
    std::ifstream f(argv[3], std::ios::binary);
    MultimodalImageInput input;
    input.bytes.assign(std::istreambuf_iterator<char>(f), {});
    CHECK(!input.bytes.empty());
    const auto req = json::parse(R"({"messages":[{"role":"user","content":[{"type":"text","text":"Inspect <__media__> "},{"type":"image"},{"type":"text","text":" and "},{"type":"image"},{"type":"text","text":" carefully."}]}]})");
    const auto prompt = render_plain_multimodal(req);
    CHECK(prompt.sites.size() == 2);
    constexpr int width = 6656;
    OnDemandVision encoder(cfg);
    bool client = false;
    int loads = 0;
    uint64_t admission_bytes = 0;
    bool permit = false;
    auto admit = [&](VisionMemoryEstimate peak, std::string&) {
      CHECK(peak.host_ram > 900ull * 1024 * 1024 && !peak.vram_local && !peak.vram_nonlocal);
      ++loads;
      admission_bytes = peak.host_ram;
      return permit;
    };
    EncodedPrompt output;
    auto run = [&](int context) {
      return encoder.prepare(tok, width, context, prompt, {input, input}, admit, output, error, client);
    };
    CHECK(!run(8192) && !client && loads == 1 && output.ids.empty());
    const auto one_cold = admission_bytes;
    CHECK(!GetModuleHandleW(L"rdna4_vision.dll"));
    permit = true;
    auto t0 = std::chrono::steady_clock::now();
    CHECK(run(8192) && loads == 2 && !client);
    auto t1 = std::chrono::steady_clock::now();
    CHECK(!GetModuleHandleW(L"rdna4_vision.dll"));
    CHECK(output.image_spans.size() == 2);
    auto image = output.image_spans.front().image;
    CHECK(image == output.image_spans.back().image);
    CHECK(image->width == width && image->rows > 0 && image->rows <= 256);
    CHECK(image->fp32.size() == size_t(width * image->rows));
    permit = false;
    auto ids = output.ids;
    CHECK(run(8192) && loads == 2 && output.ids == ids && output.image_spans[0].image == image);
    auto t2 = std::chrono::steady_clock::now();
    CHECK(!run(int(ids.size())) && client && output.ids.empty() && loads == 2);
    CHECK(!GetModuleHandleW(L"rdna4_vision.dll"));
    // Nine repeated sites must occupy nine prompt positions but use just
    // one set of FP32 rows. No cap on retained history propagates to the DLL.
    {
      constexpr size_t count = 9;
      std::string parts;
      for (size_t i = 0; i < count; ++i) {
        if (i) parts += ',';
        parts += R"({"type":"image"})";
      }
      const auto many = render_plain_multimodal(json::parse(
          R"({"messages":[{"role":"user","content":[)" + parts + "]}]}"));
      auto history_cfg = cfg;
      history_cfg.max_images = 8192;
      OnDemandVision history(history_cfg);
      std::vector<MultimodalImageInput> inputs(count, input);
      auto replay = [&](OnDemandVision& enc, EncodedPrompt& result, const VisionReporter& report = {}) {
        return enc.prepare(tok, width, 8192, many, inputs, admit, result, error, client, {}, {}, report);
      };
      EncodedPrompt live, next;
      CHECK(!replay(encoder, live) && client && loads == 2); // Explicit cap of two
      std::vector<VisionProgress> phases;
      auto report = [&](VisionProgress p) { phases.push_back(p); return true; };
      permit = true;
      CHECK(replay(history, live, report) && phases.size() == 2 && loads == 3);
      CHECK(phases.front().phase == VisionProgress::Load && phases.back().phase == VisionProgress::Encode &&
            phases.back().image == 1 && phases.back().total == count);
      CHECK(admission_bytes == one_cold && live.image_spans.size() == count);
      const auto& first = live.image_spans.front();
      CHECK(first.image->fp32 == image->fp32);
      for (size_t i = 1; i < count; ++i) {
        CHECK(live.image_spans[i].image == first.image);
        CHECK(live.image_spans[i].begin > live.image_spans[i - 1].begin);
      }
      permit = false;
      CHECK(replay(history, next) && live.ids == next.ids && loads == 3);
      inputs.back().bytes.push_back(0);
      CHECK(!replay(history, next) && !client && loads == 4);
      CHECK(admission_bytes == one_cold + 1); // eight hits and a single new image
    }
    // Only the prompt and KV own the projection. Dropping the last span must
    // release both images independently, even before a new request arrives.
    {
      OnDemandVision small(cfg);
      auto other = input;
      other.bytes.push_back(0); // Same pixels, distinct bytes after the image stream.
      std::vector<VisionProgress> phases;
      auto report = [&](VisionProgress p) { phases.push_back(p); return true; };
      auto replay = [&](EncodedPrompt& result) {
        return small.prepare(tok, width, 8192, prompt, {input, other}, admit, result, error, client, {}, {}, report);
      };
      EncodedPrompt live, next;
      permit = true;
      CHECK(replay(live) && live.ids == ids && phases.size() == 3 && loads == 5);
      CHECK(admission_bytes == one_cold + uint64_t(width) * cfg.image_max_tokens * sizeof(float) + other.bytes.size());
      CHECK(phases[0].phase == VisionProgress::Load && phases[1].phase == VisionProgress::Encode &&
            phases[1].image == 1 && phases[2].image == 2 && phases[2].total == 2);
      CHECK(live.image_spans[0].image != live.image_spans[1].image);
      std::weak_ptr<const ProjectedImage> first = live.image_spans[0].image;
      std::weak_ptr<const ProjectedImage> second = live.image_spans[1].image;
      phases.clear();
      permit = false;
      CHECK(replay(next) && next.ids == ids && phases.empty() && loads == 5);
      CHECK(next.image_spans.size() == live.image_spans.size());
      for (size_t i = 0; i < next.image_spans.size(); ++i) {
        const auto& a = next.image_spans[i];
        const auto& b = live.image_spans[i];
        CHECK(a.image == b.image && a.begin == b.begin && a.count == b.count && a.row0 == b.row0);
      }
      live = {};
      CHECK(!first.expired() && !second.expired());
      next.image_spans.pop_back();
      CHECK(!first.expired() && second.expired());
      next = {};
      CHECK(first.expired());
      CHECK(!replay(next) && !client && loads == 6);
      CHECK(!GetModuleHandleW(L"rdna4_vision.dll"));
    }
    // The eager path lets mtmd add delimiter tokens and tokenize the full text.
    VisionDecoder decoder;
    decoder.input_width = width;
    decoder.rope_type = RV_ROPE_NEOX;
    VisionSession vision;
    CHECK(vision.probe(cfg, decoder, tok, error) && vision.activate(error));
    std::vector<VisionInputPart> parts;
    std::string_view text = prompt.text;
    size_t cursor = 0;
    for (auto site : prompt.sites) {
      parts.push_back(VisionInputPart::text(text.substr(cursor, site.byte_begin - cursor)));
      parts.push_back(VisionInputPart::image(input.bytes));
      cursor = site.byte_end;
    }
    parts.push_back(VisionInputPart::text(text.substr(cursor)));
    VisionPreparedPrompt prepared;
    CHECK(vision.prepare(parts, prepared, error));
    std::vector<int> expected{tok.bos_id()};
    for (const auto& chunk : prepared.chunks) {
      if (chunk.kind == VisionChunk::Kind::Image) expected.insert(expected.end(), chunk.rows, kImageRow);
      else expected.insert(expected.end(), chunk.token_ids.begin(), chunk.token_ids.end());
    }
    CHECK(expected == ids);
    using Ms = std::chrono::duration<double,std::milli>;
    std::printf("PASS CPU vision: %d rows, cold %.1f ms, repeated %.1f ms, exact prompt, 9 sites, unique cold RAM, lifetime, unload, context cap\n",
                image->rows, Ms(t1-t0).count(), Ms(t2-t1).count());
  } catch (const std::exception& e) {
    std::fprintf(stderr, "FAIL %s %s\n", e.what(), error.c_str());
    return 1;
  }
}
