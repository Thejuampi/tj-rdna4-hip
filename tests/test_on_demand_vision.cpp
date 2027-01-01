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
    bool permit = false;
    auto admit = [&](VisionMemoryEstimate peak, std::string&) {
      CHECK(peak.host_ram > 900ull * 1024 * 1024 && !peak.vram_local && !peak.vram_nonlocal);
      ++loads;
      return permit;
    };
    EncodedPrompt output;
    auto run = [&](int context) {
      return encoder.prepare(tok, width, context, prompt, {input, input}, admit, output, error, client);
    };
    CHECK(!run(8192) && !client && loads == 1 && output.ids.empty());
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
    std::printf("PASS CPU vision: %d rows, cold %.1f ms, repeated %.1f ms, exact prompt, RAM refusal, unload, context cap\n",
                image->rows, Ms(t1-t0).count(), Ms(t2-t1).count());
  } catch (const std::exception& e) {
    std::fprintf(stderr, "FAIL %s %s\n", e.what(), error.c_str());
    return 1;
  }
}
