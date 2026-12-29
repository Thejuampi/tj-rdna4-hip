#include "bridge.h"

#include <climits>
#include <cstdlib>
#include <cstring>

namespace {
struct alignas(std::max_align_t) allocation { size_t size; };
struct decode_budget {
    size_t left;
    decode_budget *previous;
    static thread_local decode_budget *current;

    explicit decode_budget(size_t limit) : left(limit), previous(current) { current = this; }
    ~decode_budget() { current = previous; }
};
thread_local decode_budget *decode_budget::current = nullptr;

void *resize_block(void *p, size_t n) {
    auto *budget = decode_budget::current;
    auto *old = p ? static_cast<allocation *>(p) - 1 : nullptr;
    const size_t available = budget->left + (old ? old->size : 0);
    if (n > available || n > SIZE_MAX - sizeof(allocation)) return nullptr;
    auto *result = static_cast<allocation *>(std::realloc(old, sizeof(allocation) + n));
    if (!result) return nullptr;
    result->size = n;
    budget->left = available - n;
    return result + 1;
}

void free_block(void *p) {
    if (!p) return;
    auto *block = static_cast<allocation *>(p) - 1;
    if (auto *b = decode_budget::current) b->left += block->size;
    std::free(block);
}

// stb deliberately skips PNG checksums, including a truncated IEND checksum.
// Check chunk extents and CRCs without copying the compressed data.
void check_png(rv_bytes b) {
    static constexpr auto table = [] {
        std::array<uint32_t, 256> entries{};
        for (uint32_t i = 0; i < entries.size(); ++i) {
            uint32_t c = i;
            for (int j = 0; j < 8; ++j) c = (c >> 1) ^ ((c & 1) ? 0xedb88320u : 0u);
            entries[i] = c;
        }
        return entries;
    }();
    auto be32 = [](const uint8_t *p) {
        return uint32_t(p[0]) << 24 | uint32_t(p[1]) << 16 | uint32_t(p[2]) << 8 | p[3];
    };
    for (size_t pos = 8; pos + 12 <= b.size;) {
        const auto n = be32(b.data + pos);
        if (n > b.size - pos - 12) break;
        const auto *tag = b.data + pos + 4;
        uint32_t crc = UINT32_MAX;
        for (size_t i = 0; i < n + 4; ++i) crc = table[(crc ^ tag[i]) & 255] ^ (crc >> 8);
        rv::require(~crc == be32(tag + 4 + n), RV_ERR_INVALID_IMAGE, "Invalid PNG checksum");
        if (!std::memcmp(tag, "IEND", 4) && !n) return;
        pos += n + 12;
    }
    throw rv::failure(RV_ERR_INVALID_IMAGE, "Truncated or invalid PNG image");
}
} // namespace

#define STBI_MALLOC(n) resize_block(nullptr, n)
#define STBI_REALLOC(p,n) resize_block(p, n)
#define STBI_FREE(p) free_block(p)
#define STBI_MAX_DIMENSIONS 8192
#define STBI_NO_STDIO
#define STBI_NO_LINEAR
#define STBI_NO_HDR
#define STB_IMAGE_STATIC
#define STB_IMAGE_IMPLEMENTATION
#include "stb/stb_image.h"

namespace rv {
static_assert(max_side == STBI_MAX_DIMENSIONS);

void rgb_image::deleter::operator()(uint8_t *data) const noexcept { stbi_image_free(data); }

uint64_t decode_limit(uint64_t pixels, uint64_t bytes) {
    // Includes component planes, conversion, zlib input and padded JPEG blocks.
    return add(1u << 20, add(mul(20, pixels), mul(2, std::min<uint64_t>(bytes, INT_MAX))));
}

rgb_image inspect_image(const rv_config &c, rv_bytes bytes) {
    require(bytes.data && bytes.size && bytes.size <= INT_MAX && bytes.size <= c.max_image_bytes,
            RV_ERR_INVALID_IMAGE, "Image is empty or exceeds max_image_bytes");
    decode_budget budget(decode_limit(std::min<uint64_t>(c.max_image_pixels, max_side * max_side), bytes.size));
    rgb_image image{};
    int channels = 0;
    require(stbi_info_from_memory(bytes.data, static_cast<int>(bytes.size), &image.width, &image.height, &channels),
            RV_ERR_INVALID_IMAGE, "Corrupt or unsupported image header");
    require(image.width > 0 && image.height > 0 && image.width <= max_side && image.height <= max_side &&
            uint64_t(image.width) * image.height <= c.max_image_pixels,
            RV_ERR_INVALID_IMAGE, "Image exceeds max_image_pixels or the 8192-pixel side limit");

    if (bytes.size >= 8 && !std::memcmp(bytes.data, "\x89PNG\r\n\x1a\n", 8)) check_png(bytes);
    // stb accepts some truncated JPEGs by synthesizing the missing scan data.
    if (bytes.size >= 2 && bytes.data[0] == 0xff && bytes.data[1] == 0xd8) {
        bool complete = false;
        for (uint64_t i = bytes.size - 1; i > 0; --i) {
            if (bytes.data[i-1] == 0xff && bytes.data[i] == 0xd9) { complete = true; break; }
        }
        require(complete, RV_ERR_INVALID_IMAGE, "Truncated JPEG image");
    }
    return image;
}

void decode_image(rgb_image &image, rv_bytes bytes) {
    decode_budget budget(decode_limit(uint64_t(image.width) * image.height, bytes.size));
    int width = 0, height = 0, channels = 0;
    image.data.reset(stbi_load_from_memory(bytes.data, static_cast<int>(bytes.size), &width, &height,
                                           &channels, STBI_rgb));
    require(image.data && width == image.width && height == image.height,
            RV_ERR_INVALID_IMAGE, "Corrupt, unsupported or oversized decoded image");
}
} // namespace rv
