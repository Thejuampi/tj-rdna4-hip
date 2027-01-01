#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

enum { RV_ABI_VERSION = 1, RV_DEVICE_CPU = 1, RV_DEVICE_GPU = 2 };
enum { RV_PART_TEXT = 1, RV_PART_IMAGE = 2, RV_CHUNK_TEXT = 1, RV_CHUNK_IMAGE = 2 };
enum { RV_CAP_MROPE = 1u << 0, RV_CAP_NON_CAUSAL = 1u << 1, RV_CAP_VK_ALLOW_F16 = 1u << 16 };
enum { RV_ROPE_NORM = 0, RV_ROPE_NEOX = 2, RV_ROPE_MROPE = 8, RV_ROPE_IMROPE = 40 };
enum { RV_PARSE_SPECIAL = 1u << 0 };
enum {
    RV_OK = 0, RV_ERR_ARGUMENT = 1, RV_ERR_STATE = 2, RV_ERR_MODEL = 3,
    RV_ERR_DEVICE = 4, RV_ERR_ALLOCATION = 5, RV_ERR_INVALID_IMAGE = 6,
    RV_ERR_TOKENIZER = 7, RV_ERR_INCOMPATIBLE = 8, RV_ERR_ENCODE = 9,
    RV_ERR_MEMORY_BOUND = 10, RV_ERR_INTERNAL = 11
};
enum { RV_PHASE_PROBE = 1, RV_PHASE_ACTIVATE = 2, RV_PHASE_PREPARE = 3, RV_PHASE_ENCODE = 4 };

typedef struct rv_context rv_context;
typedef struct rv_bytes {
    const uint8_t *data;
    uint64_t size;
} rv_bytes;

typedef struct rv_error {
    int32_t code;
    uint32_t phase;
    uint64_t required_bytes;
    uint64_t available_bytes;
    char message[512];
} rv_error;

// Callbacks must not throw. Tokenize returns RV_OK and the required count on
// a null destination, then fills exactly that many IDs. No implicit BOS/EOS.
// Lookup returns the exact piece's ID, -1 if absent, or < -1 on failure.
typedef int32_t (__cdecl *rv_tokenize_fn)(void *user, rv_bytes text, uint32_t flags,
                                        int32_t *dst, uint32_t capacity, uint32_t *count);
typedef int32_t (__cdecl *rv_lookup_fn)(void *user, rv_bytes piece);

typedef struct rv_config {
    uint32_t struct_size;
    uint32_t device;
    const char *path_utf8;
    int32_t image_min_tokens; // -1 uses the model default
    int32_t image_max_tokens;
    uint32_t threads;
    uint32_t max_images;
    uint64_t max_image_pixels;
    uint64_t max_image_bytes;
    uint32_t input_width;
    uint32_t vocabulary_size;
    uint32_t rope_type;
    uint32_t decoder_caps;
    uint8_t adapter_luid[8];
    uint32_t has_adapter_luid;
    uint32_t node_mask;
    void *user; // borrowed through destroy()
    rv_tokenize_fn tokenize_cb;
    rv_lookup_fn lookup_cb;
} rv_config;

typedef struct rv_memory {
    uint64_t vram_local;
    uint64_t vram_nonlocal;
    uint64_t host_ram;
} rv_memory;

typedef struct rv_info {
    uint32_t output_width;
    uint32_t required_caps;
    uint32_t actual_device;
    char projector_name[64];
    char default_marker[32];
    rv_memory weights;
    rv_memory compute_peak;
    rv_memory total_peak;
} rv_info;

typedef struct rv_part {
    uint32_t kind;
    rv_bytes bytes; // UTF-8 text or one encoded image, borrowed during prepare()
} rv_part;

typedef struct rv_chunk {
    uint32_t kind;
    uint32_t flags; // required decoder capabilities for this chunk
    uint32_t rows;
    uint32_t position_advance;
    uint32_t image_index; // zero-based input image, UINT32_MAX for text
    const int32_t *token_ids;
    uint32_t token_count;
} rv_chunk;

// Serialize calls on each context. All status functions return RV_OK on success.
// Chunks and IDs live until prepare/clear_request/destroy. The FP32 output also
// expires at the next encode. The DLL owns all three buffers.
typedef struct rv_api_v1 {
    uint32_t abi_version;
    uint32_t struct_size;
    int32_t (__cdecl *probe)(const rv_config *, rv_context **, rv_info *, rv_error *);
    int32_t (__cdecl *activate)(rv_context *, rv_error *);
    int32_t (__cdecl *prepare)(rv_context *, const rv_part *, uint32_t,
                               const rv_chunk **, uint32_t *, rv_error *);
    int32_t (__cdecl *encode)(rv_context *, uint32_t, const float **, uint64_t *, rv_error *);
    void (__cdecl *clear_request)(rv_context *);
    void (__cdecl *destroy)(rv_context *);
} rv_api_v1;

typedef const rv_api_v1 *(__cdecl *rv_get_api_fn)(uint32_t abi_version, uint32_t expected_size);
#ifdef RV_BUILD_DLL
__declspec(dllexport)
#endif
const rv_api_v1 *__cdecl rdna4_vision_get_api(uint32_t abi_version, uint32_t expected_size);

#ifdef __cplusplus
}
#define RV_ASSERT static_assert
#else
#define RV_ASSERT _Static_assert
#endif
RV_ASSERT(sizeof(void *) == 8 && sizeof(float) == 4, "vision ABI requires x64 and FP32");
RV_ASSERT(sizeof(rv_bytes) == 16 && sizeof(rv_error) == 536, "vision ABI bytes/error");
RV_ASSERT(sizeof(rv_config) == 104 && offsetof(rv_config, adapter_luid) == 64 &&
          offsetof(rv_config, user) == 80 && offsetof(rv_config, lookup_cb) == 96, "vision ABI config");
RV_ASSERT(sizeof(rv_memory) == 24 && sizeof(rv_info) == 184 &&
          offsetof(rv_info, weights) == 112 && offsetof(rv_info, total_peak) == 160, "vision ABI info");
RV_ASSERT(sizeof(rv_part) == 24 && offsetof(rv_part, bytes) == 8, "vision ABI part");
RV_ASSERT(sizeof(rv_chunk) == 40 && offsetof(rv_chunk, token_ids) == 24 &&
          offsetof(rv_chunk, token_count) == 32, "vision ABI chunk");
RV_ASSERT(sizeof(rv_api_v1) == 56 && offsetof(rv_api_v1, probe) == 8, "vision ABI table");
#undef RV_ASSERT
