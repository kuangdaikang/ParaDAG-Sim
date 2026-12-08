/* Qwen2.5-0.5B CPU Stage 4: detokenize + report/teardown. */

#include <cstdint>
#include <cstdlib>
#include <cstring>

static volatile uint64_t g_sink = 0;

int main()
{
    const int out_tokens = 1;
    const int rounds = 1;

    int* token_ids = static_cast<int*>(std::malloc(static_cast<size_t>(out_tokens) * sizeof(int)));
    char* text = static_cast<char*>(std::malloc(static_cast<size_t>(out_tokens) * 12ULL));
    uint8_t* shadow = static_cast<uint8_t*>(std::malloc(64ULL * 1024ULL));
    if (!token_ids || !text || !shadow) {
        std::free(token_ids);
        std::free(text);
        std::free(shadow);
        return 0;
    }

    for (int i = 0; i < out_tokens; ++i) {
        token_ids[i] = 1000 + (i * 37) % 5000;
    }

    const size_t text_cap = static_cast<size_t>(out_tokens) * 12ULL;
    std::memset(text, 0, text_cap);
    std::memset(shadow, 0, 64ULL * 1024ULL);

    uint64_t sum = 0;
    for (int r = 0; r < rounds; ++r) {
        for (int i = 0; i < out_tokens; ++i) {
            const int t = token_ids[i] + r;
            const size_t off = (static_cast<size_t>(i) * 11ULL) % (text_cap - 4);
            text[off + 0] = static_cast<char>('a' + (t % 26));
            text[off + 1] = static_cast<char>('a' + ((t / 3) % 26));
            text[off + 2] = static_cast<char>('a' + ((t / 7) % 26));
            text[off + 3] = ' ';
            sum += static_cast<uint8_t>(text[off + 0]);
            sum += static_cast<uint8_t>(text[off + 1]);
            sum += static_cast<uint8_t>(text[off + 2]);
        }
    }

    for (size_t i = 0; i < text_cap; ++i) {
        const size_t dst = (i * 17ULL) % (64ULL * 1024ULL);
        shadow[dst] ^= static_cast<uint8_t>(text[i]);
        sum += shadow[dst];
    }

    g_sink += sum;

    std::free(token_ids);
    std::free(text);
    std::free(shadow);
    return 0;
}
