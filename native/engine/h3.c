#include "h3_internal.h"
#include "h3_audio_vae.h"
#include "h3_host.h"
#include "h3_dit.h"
#include "h3_ffmpeg.h"
#include "h3_hash.h"
#include "h3_device.h"
#include "h3_multimodal.h"
#include "h3_safetensors.h"
#include "h3_text_encoder.h"
#include "h3_tokenizer.h"
#include "h3_video_encoder.h"
#include "h3_video_vae.h"
#include "h3_vision_encoder.h"

#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

/* The PDD 8-step adaptor ships with the Wan2GP checkpoints rather than inside
 * the model pack; H3_LORA overrides this default.  The fallback below is a path
 * on the machine this was developed on, so it only applies to packs that predate
 * the pack-local link; every pack built by scripts/pack_pdd8.sh or
 * scripts/pack_win.ps1 carries FL2VA/pdd_lora.safetensors and is found first. */
#if defined(_WIN32)
#define H3_PDD_LORA_PATH \
    "D:/AI/convert/minimax/Wan2GP/loras/minimax_h3/" \
    "minimax_h3_fl2va_pdd_8step_lora_bf16.safetensors"
#else
#define H3_PDD_LORA_PATH \
    "/mnt/d/AI/convert/minimax/Wan2GP/loras/minimax_h3/" \
    "minimax_h3_fl2va_pdd_8step_lora_bf16.safetensors"
#endif

static __thread char h3_global_error[512];

static int h3_env_on(const char *name) {
    const char *value = getenv(name);
    return value && *value && strcmp(value, "0") != 0;
}

/* Defined next to the model-path helpers below; the cache-key builders need
 * it earlier. */
static char *h3_path(const char *root, const char *relative);

static double h3_monotonic_seconds(void) {
    struct timespec now;
    clock_gettime(CLOCK_MONOTONIC, &now);
    return (double)now.tv_sec + (double)now.tv_nsec * 1e-9;
}

static void *h3_prefetch_safetensors_thread(void *argument) {
    const char *directory = (const char *)argument;
    if (!directory || !*directory) return NULL;
    double started = h3_monotonic_seconds();
    DIR *stream = opendir(directory);
    if (!stream) return NULL;
    unsigned char *buffer = malloc(8u << 20);
    if (!buffer) {
        closedir(stream);
        return NULL;
    }
    struct dirent *entry;
    unsigned long long bytes = 0;
    while ((entry = readdir(stream))) {
        size_t name_length = strlen(entry->d_name);
        if (name_length < 12 ||
            strcmp(entry->d_name + name_length - 12, ".safetensors") != 0)
            continue;
        char path[4096];
        snprintf(path, sizeof(path), "%s/%s", directory, entry->d_name);
        int fd = open(path, O_RDONLY);
        if (fd < 0) continue;
#ifdef POSIX_FADV_SEQUENTIAL
        (void)posix_fadvise(fd, 0, 0, POSIX_FADV_SEQUENTIAL);
#endif
        /* readahead(2) returns immediately on this kernel and does not
         * populate ~10 GiB; a real read loop is what fills page cache. */
        ssize_t got;
        while ((got = read(fd, buffer, 8u << 20)) > 0)
            bytes += (unsigned long long)got;
        close(fd);
    }
    free(buffer);
    closedir(stream);
    fprintf(stderr, "h3: video VAE prefetch finished in %.3fs (%llu MiB)\n",
            h3_monotonic_seconds() - started, bytes / (1024ull * 1024ull));
    return NULL;
}

static int h3_prefetch_start(pthread_t *thread, const char *directory) {
    if (!thread || !directory || h3_env_on("H3_VAE_NO_PREFETCH")) return 0;
    if (pthread_create(thread, NULL, h3_prefetch_safetensors_thread,
                       (void *)directory) != 0)
        return 0;
    fprintf(stderr, "h3: prefetching video VAE weights in background\n");
    return 1;
}

static void h3_prefetch_join(pthread_t thread, int started) {
    if (!started) return;
    pthread_join(thread, NULL);
    fprintf(stderr, "h3: video VAE prefetch joined\n");
}

typedef struct {
    char *text;
    size_t length;
    size_t capacity;
} h3_key;

static void h3_conditioning_cache_clear(h3_ctx *ctx) {
    if (!ctx) return;
    free(ctx->conditioning_key);
    free(ctx->conditioning_values);
    free(ctx->conditioning_tags);
    free(ctx->conditioning_video_rows);
    free(ctx->conditioning_audio_rows);
    free(ctx->conditioning_references);
    ctx->conditioning_key = NULL;
    ctx->conditioning_values = NULL;
    ctx->conditioning_tags = NULL;
    ctx->conditioning_video_rows = NULL;
    ctx->conditioning_audio_rows = NULL;
    ctx->conditioning_references = NULL;
    ctx->conditioning_tokens = 0;
    ctx->conditioning_width = 0;
    ctx->conditioning_video_elements = 0;
    ctx->conditioning_audio_elements = 0;
    ctx->conditioning_reference_count = 0;
    ctx->conditioning_present = 0;
}

void h3_cache_clear_transient(h3_ctx *ctx) {
    if (!ctx) return;
    h3_conditioning_cache_clear(ctx);
    h3_video_vae_decoder_free(ctx->video_decoder);
    ctx->video_decoder = NULL;
    free(ctx->video_decoder_key);
    ctx->video_decoder_key = NULL;
    h3_gpu_pool_trim(0);
}

void h3_cache_clear(h3_ctx *ctx) {
    if (!ctx) return;
    h3_conditioning_cache_clear(ctx);
    h3_dit_free(ctx->dit);
    ctx->dit = NULL;
    free(ctx->dit_key);
    ctx->dit_key = NULL;
    free(ctx->dit_weight_key);
    ctx->dit_weight_key = NULL;
    h3_video_vae_decoder_free(ctx->video_decoder);
    ctx->video_decoder = NULL;
    free(ctx->video_decoder_key);
    ctx->video_decoder_key = NULL;
    h3_gpu_pool_trim(0);
}

void h3_cache_set_enabled(h3_ctx *ctx, int enabled) {
    if (!ctx) return;
    if (!enabled) h3_cache_clear(ctx);
    ctx->cache_enabled = enabled != 0;
}

void h3_cache_get_info(const h3_ctx *ctx, h3_cache_info *info) {
    if (!info) return;
    memset(info, 0, sizeof(*info));
    if (!ctx) return;
    if (ctx->conditioning_key) {
        info->embedding_entries = 1;
        info->embedding_bytes =
            ctx->conditioning_tokens * ctx->conditioning_width *
                sizeof(*ctx->conditioning_values) +
            ctx->conditioning_tokens * sizeof(*ctx->conditioning_tags) +
            ctx->conditioning_video_elements *
                sizeof(*ctx->conditioning_video_rows) +
            ctx->conditioning_audio_elements *
                sizeof(*ctx->conditioning_audio_rows);
    }
    info->prepared_dit = ctx->dit != NULL;
    info->video_decoder = ctx->video_decoder != NULL;
    info->dit_loads = ctx->dit_loads;
}

static int h3_key_append(h3_key *key, const char *format, ...) {
    va_list arguments;
    va_start(arguments, format);
    va_list copy;
    va_copy(copy, arguments);
    int needed = vsnprintf(NULL, 0, format, copy);
    va_end(copy);
    if (needed < 0) {
        va_end(arguments);
        return 0;
    }
    size_t wanted = key->length + (size_t)needed + 1;
    if (wanted > key->capacity) {
        size_t capacity = key->capacity ? key->capacity : 256;
        while (capacity < wanted) {
            if (capacity > SIZE_MAX / 2) {
                va_end(arguments);
                return 0;
            }
            capacity *= 2;
        }
        char *grown = realloc(key->text, capacity);
        if (!grown) {
            va_end(arguments);
            return 0;
        }
        key->text = grown;
        key->capacity = capacity;
    }
    vsnprintf(key->text + key->length, key->capacity - key->length,
              format, arguments);
    va_end(arguments);
    key->length += (size_t)needed;
    return 1;
}

static int h3_key_file(h3_key *key, const char *role, const char *path) {
    if (!path) return h3_key_append(key, "|%s=none", role);
    struct stat status;
    if (stat(path, &status) != 0)
        return h3_key_append(key, "|%s=%zu:%s:missing", role,
                             strlen(path), path);
    return h3_key_append(key, "|%s=%zu:%s:%lld:%lld:%ld", role, strlen(path),
                         path, (long long)status.st_size,
#if defined(__APPLE__)
                         (long long)status.st_mtimespec.tv_sec,
                         status.st_mtimespec.tv_nsec);
#elif defined(_WIN32)
                         /* UCRT's _stat64 has one-second resolution and no
                          * nanoseconds; a same-second rewrite of a checkpoint
                          * is not a case the cache has to survive. */
                         (long long)status.st_mtime, 0L);
#else
                         (long long)status.st_mtim.tv_sec,
                         status.st_mtim.tv_nsec);
#endif
}

/* ------------------------------------------------------------ text cache
 * The encoder streams 26.7 GB of INT8 weights per request (658 s on this
 * card), so a resident server replays the BF16 [tokens,5120] rows from disk
 * whenever the prompt, the tokenizer, and the anchor images are unchanged.
 * The key hashes anchor file *contents*, not mtimes: a rewritten PNG must
 * invalidate the entry even inside the same second, and the anchors change
 * the vision spans the decoder actually attends to. Ref2VA reference sets
 * stay uncached until their media is hashed the same way. */
#define H3_TEXT_CACHE_MAGIC "H3TC0001"
#define H3_TEXT_CACHE_MAX_TOKENS (1u << 20)

static int h3_mkdir_p(const char *path) {
    char copy[4096];
    size_t length = strlen(path);
    if (!length || length >= sizeof(copy)) return 0;
    memcpy(copy, path, length + 1);
    for (char *cursor = copy + 1; *cursor; cursor++) {
        if (*cursor != '/') continue;
        *cursor = 0;
        if (mkdir(copy, 0755) != 0 && errno != EEXIST) return 0;
        *cursor = '/';
    }
    return mkdir(copy, 0755) == 0 || errno == EEXIST;
}

int h3_set_text_cache_dir(h3_ctx *ctx, const char *dir) {
    if (!ctx) return 0;
    free(ctx->text_cache_dir);
    ctx->text_cache_dir = NULL;
    if (!dir || !*dir) return 1;
    if (!h3_mkdir_p(dir)) {
        fprintf(stderr, "h3: warning: cannot create the text cache directory "
                        "%s: %s\n", dir, strerror(errno));
        return 0;
    }
    ctx->text_cache_dir = strdup(dir);
    return ctx->text_cache_dir != NULL;
}

static int h3_text_cache_enabled(const h3_ctx *ctx) {
    return ctx->text_cache_dir && *ctx->text_cache_dir;
}

static int h3_key_file_hash(h3_key *key, const char *role, const char *path) {
    if (!path) return h3_key_append(key, "|%s=none", role);
    struct stat status;
    if (stat(path, &status) != 0)
        return h3_key_append(key, "|%s=%zu:%s:missing", role,
                             strlen(path), path);
    char hex[H3_SHA256_HEX_SIZE];
    if (!h3_sha256_file(path, hex))
        return h3_key_append(key, "|%s=%zu:%s:unreadable", role,
                             strlen(path), path);
    return h3_key_append(key, "|%s=%lld:%s", role, (long long)status.st_size,
                         hex);
}

static char *h3_text_cache_key(const h3_ctx *ctx, const char *prompt,
                               const char *tokenizer_path, int ref2va,
                               int render_width, int render_height,
                               const char *first_frame,
                               const char *last_frame,
                               const h3_reference *references,
                               size_t reference_count,
                               h3_reference_image_size reference_image_size) {
    if (!h3_text_cache_enabled(ctx)) return NULL;
    h3_key key = {0};
    if (!h3_key_append(&key, "h3-text-cache-1|mode=%s|prompt=%zu:%s",
                       ref2va ? "ref2va" :
                       (first_frame || last_frame ? "fl2va" : "t2va"),
                       strlen(prompt), prompt) ||
        !h3_key_file(&key, "tokenizer", tokenizer_path)) goto failed;
    if (ref2va) {
        /* Ref2VA text embeddings include the Qwen vision tokens of every
         * reference, so the cache key has to cover the ordered references and
         * their canvas policy. */
        if (!h3_key_append(&key, "|render=%dx%d|ref_size=%d|refs=%zu",
                           render_width, render_height,
                           (int)reference_image_size, reference_count))
            goto failed;
        for (size_t index = 0; index < reference_count; index++) {
            const h3_reference *reference = &references[index];
            if (!h3_key_append(&key, "|ref%zu.kind=%d", index,
                               (int)reference->kind) ||
                !h3_key_file_hash(&key, "path", reference->path)) goto failed;
            if (reference->audio_path &&
                !h3_key_file_hash(&key, "audio", reference->audio_path))
                goto failed;
            if (!h3_key_append(&key, "|ref%zu.embedded=%d", index,
                               reference->include_embedded_audio ? 1 : 0))
                goto failed;
        }
    } else if (first_frame || last_frame) {
        if (!h3_key_append(&key, "|render=%dx%d", render_width,
                           render_height) ||
            !h3_key_file_hash(&key, "first", first_frame) ||
            !h3_key_file_hash(&key, "last", last_frame)) goto failed;
    }
    char hex[H3_SHA256_HEX_SIZE];
    h3_sha256_hex(key.text, key.length, hex);
    free(key.text);
    return strdup(hex);
failed:
    free(key.text);
    return NULL;
}

static int h3_text_cache_path(const h3_ctx *ctx, const char *key, char *path,
                              size_t capacity) {
    if (!h3_text_cache_enabled(ctx)) return 0;
    int written = snprintf(path, capacity, "%s/%s.bin", ctx->text_cache_dir,
                           key);
    return written > 0 && (size_t)written < capacity;
}

static int h3_text_cache_load(const h3_ctx *ctx, const char *key,
                              h3_text_embedding *output) {
    char path[4096];
    if (!h3_text_cache_path(ctx, key, path, sizeof(path))) return 0;
    FILE *file = fopen(path, "rb");
    if (!file) return 0;
    memset(output, 0, sizeof(*output));
    char magic[8];
    uint64_t tokens = 0, width = 0, tagged = 0;
    int ok = fread(magic, 1, sizeof(magic), file) == sizeof(magic) &&
        memcmp(magic, H3_TEXT_CACHE_MAGIC, sizeof(magic)) == 0 &&
        fread(&tokens, sizeof(tokens), 1, file) == 1 &&
        fread(&width, sizeof(width), 1, file) == 1 &&
        fread(&tagged, sizeof(tagged), 1, file) == 1 &&
        width == H3_TEXT_HIDDEN_SIZE && tokens > 0 &&
        tokens <= H3_TEXT_CACHE_MAX_TOKENS && tagged <= 1;
    if (ok) {
        output->values = malloc(tokens * width * sizeof(*output->values));
        if (tagged)
            output->tags = malloc(tokens * sizeof(*output->tags));
        ok = output->values && (!tagged || output->tags) &&
            fread(output->values, sizeof(*output->values),
                  tokens * width, file) == tokens * width &&
            (!tagged || fread(output->tags, 1, tokens, file) == tokens);
        if (ok) {
            output->tokens = (size_t)tokens;
            output->width = (size_t)width;
        }
    }
    fclose(file);
    if (!ok) {
        h3_text_embedding_free(output);
        memset(output, 0, sizeof(*output));
    }
    return ok;
}

/* Atomic publish: write a sibling temporary file, then rename over the final
 * name, so a crash mid-write can never leave a half entry behind. */
static int h3_text_cache_store(const h3_ctx *ctx, const char *key,
                               const h3_text_embedding *text) {
    if (!h3_text_cache_enabled(ctx) || !text || !text->tokens ||
        !text->values || text->width != H3_TEXT_HIDDEN_SIZE) return 0;
    char final_path[4096], temp_path[4200];
    if (!h3_text_cache_path(ctx, key, final_path, sizeof(final_path))) return 0;
    int written = snprintf(temp_path, sizeof(temp_path), "%s.tmp-%ld",
                           final_path, (long)getpid());
    if (written < 0 || (size_t)written >= sizeof(temp_path)) return 0;
    FILE *file = fopen(temp_path, "wb");
    if (!file) return 0;
    uint64_t tokens = text->tokens, width = text->width,
             tagged = text->tags ? 1u : 0u;
    int ok = fwrite(H3_TEXT_CACHE_MAGIC, 1, 8, file) == 8 &&
        fwrite(&tokens, sizeof(tokens), 1, file) == 1 &&
        fwrite(&width, sizeof(width), 1, file) == 1 &&
        fwrite(&tagged, sizeof(tagged), 1, file) == 1 &&
        fwrite(text->values, sizeof(*text->values), tokens * width,
               file) == tokens * width &&
        (!tagged || fwrite(text->tags, 1, tokens, file) == tokens);
    if (fclose(file) != 0) ok = 0;
    if (!ok || rename(temp_path, final_path) != 0) {
        unlink(temp_path);
        return 0;
    }
    char manifest_path[4096], manifest_temp[4200];
    if (snprintf(manifest_path, sizeof(manifest_path), "%s/%s.json",
                 ctx->text_cache_dir, key) < (int)sizeof(manifest_path) &&
        snprintf(manifest_temp, sizeof(manifest_temp), "%s.tmp-%ld",
                 manifest_path, (long)getpid()) <
            (int)sizeof(manifest_temp)) {
        FILE *manifest = fopen(manifest_temp, "w");
        if (manifest) {
            fprintf(manifest,
                    "{\"key\":\"%s\",\"tokens\":%llu,\"width\":%llu,"
                    "\"tagged\":%d}\n",
                    key, (unsigned long long)tokens,
                    (unsigned long long)width, text->tags ? 1 : 0);
            if (fclose(manifest) == 0) (void)rename(manifest_temp,
                                                    manifest_path);
            else unlink(manifest_temp);
        }
    }
    return 1;
}

/* One entry per regular file in a weight directory, sorted by name so the
 * key never depends on readdir order. stat() follows the pack's symlinks, so
 * the entry describes the checkpoint the loader actually reads. */
static int h3_key_compare_names(const void *left, const void *right) {
    return strcmp(*(char *const *)left, *(char *const *)right);
}

static int h3_key_dir(h3_key *key, const char *role, const char *dir) {
    DIR *stream = opendir(dir);
    if (!stream) return h3_key_append(key, "|%s=%s:missing", role, dir);
    size_t count = 0, capacity = 16;
    char **names = malloc(capacity * sizeof(*names));
    if (!names) { closedir(stream); return 0; }
    struct dirent *entry;
    while ((entry = readdir(stream))) {
        size_t length = strlen(entry->d_name);
        if (length < 5 || strcmp(entry->d_name + length - 5, ".json") != 0) {
            if (length < 12 ||
                strcmp(entry->d_name + length - 12, ".safetensors") != 0)
                continue;
        }
        if (count == capacity) {
            size_t grown = capacity * 2;
            char **bigger = realloc(names, grown * sizeof(*names));
            if (!bigger) break;
            names = bigger;
            capacity = grown;
        }
        names[count] = strdup(entry->d_name);
        if (!names[count]) break;
        count++;
    }
    closedir(stream);
    qsort(names, count, sizeof(*names), h3_key_compare_names);
    int ok = h3_key_append(key, "|%s=%s:%zu", role, dir, count);
    for (size_t index = 0; ok && index < count; index++) {
        char path[4096];
        struct stat status;
        int written = snprintf(path, sizeof(path), "%s/%s", dir, names[index]);
        if (written < 0 || (size_t)written >= sizeof(path)) ok = 0;
        else if (stat(path, &status) != 0)
            ok = h3_key_append(key, ",%s:gone", names[index]);
        else ok = h3_key_append(key, ",%s:%lld:%ld", names[index],
                                (long long)status.st_size,
                                (long)status.st_mtime);
        free(names[index]);
        names[index] = NULL;
    }
    /* Only entries skipped by an early break are still owned here. */
    for (size_t index = 0; index < count; index++)
        free(names[index]);
    free(names);
    return ok;
}

/* Weight-structural identity of the denoiser: everything the mapped weights
 * depend on, and nothing a request's prompt or layout can change. Two
 * requests with the same key share the INT8 checkpoint, the merged LoRA, the
 * sigma grid, the block count, the kernel class, and the RoPE scale, so the
 * second one rebinds the layout-derived state instead of re-reading 19 GiB.
 * The layout itself (canvas, frames, anchors, token count) is deliberately
 * absent: h3_dit_rebind() rebuilds it. */
static char *h3_dit_weight_key(const h3_ctx *ctx, const h3_params *params,
                               int ref2va, int render_width,
                               int render_height) {
    static const char *structural_env[] = {
        "H3_BF16_MLP", "H3_DISABLE_FUSED_MLP", "H3_DIT_F32_FINAL",
        "H3_INT8_GROUP_FC2", "H3_TOKEN_REDUCTION",
        "H3_TOKEN_REDUCTION_BLOCKS", "H3_TOKEN_REDUCTION_EARLY",
        "H3_SSD_STREAM", "H3_LORA_SKIP", NULL
    };
    char *dit_dir = h3_path(ctx->model_dir,
                            ref2va ? "Ref2VA/transformer" : "FL2VA/transformer");
    if (!dit_dir) return NULL;
    const char *fbc_env = getenv("H3_FBC");
    int fbc_key = params->fbc ||
        (fbc_env && *fbc_env && strcmp(fbc_env, "0") != 0);
    float rope_scale = !params->use_reference_rope &&
        render_width == 256 && render_height == 256 ? 0.5f : 1.0f;
    const char *lora = getenv("H3_LORA");
    h3_key key = {0};
    int ok = h3_key_append(&key, "dit-weights-2|mode=%d", ref2va) &&
        h3_key_dir(&key, "weights", dit_dir) &&
        h3_key_file(&key, "lora", lora && *lora ? lora : NULL) &&
        h3_key_append(&key,
            "|steps=%d|pdd8=%d|layers=%d|core-reuse=%d|reduce=%d|sol=%d|fbc=%d"
            "|row-fc2=%d|ref-rope=%d|ssd=%d|rope=%.6g",
            params->pdd8 ? H3_PDD_NUM_STEPS / H3_PDD_BLOCK_SIZE : params->steps,
            params->pdd8, params->dit_layers, params->core_reuse,
            params->token_reduction, params->sol_attn, fbc_key,
            params->use_int8_row_fc2, params->use_reference_rope,
            params->ssd_streaming, rope_scale) &&
        h3_key_append(&key, "|slow=%d%d%d%d%d%d%d%d%d%d",
            params->use_slower_bf16_mlp, params->use_slower_bf16_qkv,
            params->use_slower_bf16_attention_output,
            params->use_slower_row_major_attention_output,
            params->use_slower_unfused_int8_inputs,
            params->use_slower_unfused_qkv_rope,
            params->use_slower_scalar_qkv_rms,
            params->use_slower_uncached_int8_scales,
            params->use_slower_dynamic_fc1_k,
            params->use_slower_grouped_quantizer);
    for (int index = 0; ok && structural_env[index]; index++) {
        const char *value = getenv(structural_env[index]);
        ok = h3_key_append(&key, "|%s=%s", structural_env[index],
                           value && *value ? value : "-");
    }
    free(dit_dir);
    if (!ok) {
        free(key.text);
        return NULL;
    }
    return key.text;
}

static char *h3_conditioning_key(const char *prompt, const h3_params *params,
                                 int render_width, int render_height,
                                 int ref2va) {
    h3_key key = {0};
    if (!h3_key_append(&key, "mode=%d|prompt=%zu:%s", ref2va,
                       strlen(prompt), prompt)) goto failed;
    if (!ref2va && !params->first_frame && !params->last_frame) return key.text;
    if (!h3_key_append(&key, "|render=%dx%d|frames=%d|image-size=%d",
                       render_width, render_height, params->frames,
                       params->reference_image_size) ||
        !h3_key_file(&key, "first", params->first_frame) ||
        !h3_key_file(&key, "last", params->last_frame)) goto failed;
    for (size_t index = 0; index < params->reference_count; index++) {
        const h3_reference *reference = &params->references[index];
        if (!h3_key_append(&key, "|ref=%d:%d", reference->kind,
                           reference->include_embedded_audio) ||
            !h3_key_file(&key, "media", reference->path) ||
            !h3_key_file(&key, "audio", reference->audio_path)) goto failed;
    }
    return key.text;
failed:
    free(key.text);
    return NULL;
}

static char *h3_prepared_key(const char *conditioning,
                             const h3_params *params,
                             int render_width, int render_height) {
    const char *fbc_env = getenv("H3_FBC");
    int fbc_key = params->fbc ||
        (fbc_env && *fbc_env && strcmp(fbc_env, "0") != 0);
    h3_key key = {0};
    if (!h3_key_append(
            &key,
            "%s|shape=%dx%dx%d|steps=%d|layers=%d|reuse-core=%d|reduce=%d"
            "|sol-attn=%d|fbc=%d|row-fc2=%d|reference-rope=%d|ssd-streaming=%d"
            "|slow=%d%d%d%d%d%d%d%d%d%d",
            conditioning, render_width, render_height, params->frames,
            params->steps, params->dit_layers, params->core_reuse,
            params->token_reduction, params->sol_attn, fbc_key,
            params->use_int8_row_fc2,
            params->use_reference_rope,
            params->ssd_streaming,
            params->use_slower_bf16_mlp,
            params->use_slower_bf16_qkv,
            params->use_slower_bf16_attention_output,
            params->use_slower_row_major_attention_output,
            params->use_slower_unfused_int8_inputs,
            params->use_slower_unfused_qkv_rope,
            params->use_slower_scalar_qkv_rms,
            params->use_slower_uncached_int8_scales,
            params->use_slower_dynamic_fc1_k,
            params->use_slower_grouped_quantizer)) {
        free(key.text);
        return NULL;
    }
    return key.text;
}

static int h3_text_embedding_copy(h3_text_embedding *destination,
                                  const h3_text_embedding *source) {
    memset(destination, 0, sizeof(*destination));
    if (!source || !source->tokens || !source->width || !source->values ||
        source->tokens > SIZE_MAX / source->width) return 0;
    size_t elements = source->tokens * source->width;
    if (elements > SIZE_MAX / sizeof(*destination->values)) return 0;
    destination->values = malloc(elements * sizeof(*destination->values));
    if (source->tags)
        destination->tags = malloc(source->tokens * sizeof(*destination->tags));
    if (!destination->values || (source->tags && !destination->tags)) {
        h3_text_embedding_free(destination);
        return 0;
    }
    memcpy(destination->values, source->values,
           elements * sizeof(*destination->values));
    if (source->tags)
        memcpy(destination->tags, source->tags,
               source->tokens * sizeof(*destination->tags));
    destination->tokens = source->tokens;
    destination->width = source->width;
    destination->gpu_stats = source->gpu_stats;
    return 1;
}

static int h3_conditioning_cache_store(
        h3_ctx *ctx, const char *key, const h3_text_embedding *text,
        const float *video, size_t video_elements,
        const float *audio, size_t audio_elements,
        const h3_layout_ref *references, size_t reference_count,
        int conditioned) {
    h3_text_embedding copy;
    if (!h3_text_embedding_copy(&copy, text)) return 0;
    float *video_copy = NULL;
    float *audio_copy = NULL;
    h3_layout_ref *reference_copy = NULL;
    char *key_copy = strdup(key);
    if (video_elements) {
        video_copy = malloc(video_elements * sizeof(*video_copy));
        if (video_copy) memcpy(video_copy, video,
                               video_elements * sizeof(*video_copy));
    }
    if (audio_elements) {
        audio_copy = malloc(audio_elements * sizeof(*audio_copy));
        if (audio_copy) memcpy(audio_copy, audio,
                               audio_elements * sizeof(*audio_copy));
    }
    if (reference_count) {
        reference_copy = malloc(reference_count * sizeof(*reference_copy));
        if (reference_copy) memcpy(reference_copy, references,
                                   reference_count * sizeof(*reference_copy));
    }
    if (!key_copy || (video_elements && !video_copy) ||
        (audio_elements && !audio_copy) ||
        (reference_count && !reference_copy)) {
        free(key_copy); free(video_copy); free(audio_copy); free(reference_copy);
        h3_text_embedding_free(&copy);
        return 0;
    }
    h3_conditioning_cache_clear(ctx);
    ctx->conditioning_key = key_copy;
    ctx->conditioning_tokens = copy.tokens;
    ctx->conditioning_width = copy.width;
    ctx->conditioning_values = copy.values;
    ctx->conditioning_tags = copy.tags;
    ctx->conditioning_video_rows = video_copy;
    ctx->conditioning_video_elements = video_elements;
    ctx->conditioning_audio_rows = audio_copy;
    ctx->conditioning_audio_elements = audio_elements;
    ctx->conditioning_references = reference_copy;
    ctx->conditioning_reference_count = reference_count;
    ctx->conditioning_present = conditioned;
    return 1;
}

static int h3_conditioning_cache_load(
        const h3_ctx *ctx, h3_text_embedding *text,
        float **video, size_t *video_elements,
        float **audio, size_t *audio_elements,
        h3_layout_ref **references, size_t *reference_count,
        int *conditioned) {
    h3_text_embedding source = {
        ctx->conditioning_tokens, ctx->conditioning_width,
        ctx->conditioning_values, {0}, ctx->conditioning_tags};
    if (!h3_text_embedding_copy(text, &source)) return 0;
    *video = NULL;
    *audio = NULL;
    *references = NULL;
    *video_elements = ctx->conditioning_video_elements;
    *audio_elements = ctx->conditioning_audio_elements;
    *reference_count = ctx->conditioning_reference_count;
    *conditioned = ctx->conditioning_present;
    if (*video_elements) {
        *video = malloc(*video_elements * sizeof(**video));
        if (*video) memcpy(*video, ctx->conditioning_video_rows,
                           *video_elements * sizeof(**video));
    }
    if (*audio_elements) {
        *audio = malloc(*audio_elements * sizeof(**audio));
        if (*audio) memcpy(*audio, ctx->conditioning_audio_rows,
                           *audio_elements * sizeof(**audio));
    }
    if (*reference_count) {
        *references = malloc(*reference_count * sizeof(**references));
        if (*references) memcpy(*references, ctx->conditioning_references,
                                *reference_count * sizeof(**references));
    }
    if ((*video_elements && !*video) || (*audio_elements && !*audio) ||
        (*reference_count && !*references)) {
        h3_text_embedding_free(text);
        free(*video); free(*audio); free(*references);
        *video = NULL; *audio = NULL; *references = NULL;
        return 0;
    }
    return 1;
}

static void h3_augment_span(float *values, size_t count, uint64_t seed) {
    /* MiniMaxH3DiT._cond_video_rows() restarts one CPU generator per visual
     * condition and mixes aug * z + (1 - aug) * randn(z.shape). */
    static const float visual_cond_aug = 0.999f;
    h3_rng rng;
    h3_rng_seed(&rng, seed);
    h3_rng_fill_normal_blend(&rng, values, count,
                             visual_cond_aug, 1.0f - visual_cond_aug);
}

static int h3_augment_conditions(const h3_params *params, int ref2va,
                                 int render_width, int render_height,
                                 const h3_layout_ref *references,
                                 float *video, size_t video_elements,
                                 float *audio, size_t audio_elements) {
    size_t video_offset = 0;
    size_t audio_offset = 0;
    if (!ref2va) {
        int latent_w, latent_h;
        h3_latent_canvas(render_width, render_height, &latent_w, &latent_h);
        size_t span = (size_t)h3_video_encoder_latent_t(1) *
                      (size_t)latent_h * (size_t)latent_w / 4 * 96;
        size_t count = (size_t)(params->first_frame != NULL) +
                       (size_t)(params->last_frame != NULL);
        if (count && (span > SIZE_MAX / count || span * count != video_elements))
            return 0;
        for (size_t index = 0; index < count; index++) {
            h3_augment_span(video + video_offset, span, params->seed);
            video_offset += span;
        }
        return video_offset == video_elements && audio_elements == 0;
    }
    for (size_t index = 0; index < params->reference_count; index++) {
        const h3_layout_ref *reference = &references[index];
        if (reference->kind != H3_LAYOUT_REF_AUDIO) {
            size_t span = (size_t)reference->latent_t *
                (size_t)reference->latent_h * (size_t)reference->latent_w /
                4 * 96;
            if (span > video_elements - video_offset) return 0;
            h3_augment_span(video + video_offset, span, params->seed);
            video_offset += span;
        }
        if (reference->audio_t) {
            size_t span = (size_t)reference->audio_t * 2 * 32;
            if (span > audio_elements - audio_offset) return 0;
            h3_augment_span(audio + audio_offset, span, params->seed + 1);
            audio_offset += span;
        }
    }
    return video_offset == video_elements && audio_offset == audio_elements;
}

void h3_set_error(h3_ctx *ctx, const char *format, ...) {
    char *destination = ctx ? ctx->error : h3_global_error;
    va_list arguments;
    va_start(arguments, format);
    vsnprintf(destination, 512, format, arguments);
    va_end(arguments);
}

static int h3_is_file(const char *path) {
    struct stat status;
    return stat(path, &status) == 0 && S_ISREG(status.st_mode);
}

static char *h3_path(const char *root, const char *relative) {
    size_t size = strlen(root) + strlen(relative) + 2;
    char *result = malloc(size);
    if (result) snprintf(result, size, "%s/%s", root, relative);
    return result;
}

static int h3_path_exists(const char *path) {
    struct stat status;
    return path && stat(path, &status) == 0;
}

/* Ref2VA releases only the transformer.  The text encoder, the tokenizer and
 * both VAEs are shared with FL2VA, and a ComfyUI pack links just the two DiT
 * checkpoints, so each component resolves against Ref2VA first and falls back
 * to the FL2VA link when the Ref2VA one is absent. */
static char *h3_component_path(const h3_ctx *ctx, int ref2va,
                               const char *ref2va_relative,
                               const char *fl2va_relative) {
    char *candidate = h3_path(ctx->model_dir,
                              ref2va ? ref2va_relative : fl2va_relative);
    if (!candidate || !ref2va || h3_path_exists(candidate)) return candidate;
    char *shared = h3_path(ctx->model_dir, fl2va_relative);
    if (!shared) {
        free(candidate);
        return NULL;
    }
    free(candidate);
    return shared;
}

/* Where the PDD adaptor lives for this pack: the pack-local link when it
 * exists (portable, and what the pack scripts create), else the historical
 * absolute path.  Resolved per pack rather than compiled in, because the
 * fallback is only correct on the machine it was written for. */
static const char *h3_pdd_lora_default(const h3_ctx *ctx) {
    static char resolved[1024];
    if (ctx && ctx->model_dir) {
        char *local = h3_path(ctx->model_dir, "FL2VA/pdd_lora.safetensors");
        if (local) {
            struct stat status;
            int found = stat(local, &status) == 0 && S_ISREG(status.st_mode);
            if (found && snprintf(resolved, sizeof(resolved), "%s", local) > 0) {
                free(local);
                return resolved;
            }
            free(local);
        }
    }
    return H3_PDD_LORA_PATH;
}

static int h3_require_file(h3_ctx *ctx, const char *relative) {
    char *path = h3_path(ctx->model_dir, relative);
    if (!path) {
        h3_set_error(ctx, "out of memory resolving model path");
        return 0;
    }
    int exists = h3_is_file(path);
    if (!exists) h3_set_error(ctx, "missing required model file: %s", path);
    free(path);
    return exists;
}

static int h3_inventory(h3_ctx *ctx, const char *relative,
                        h3_component_info *info) {
    char *path = h3_path(ctx->model_dir, relative);
    if (!path) {
        h3_set_error(ctx, "out of memory resolving component path");
        return 0;
    }
    char detail[384];
    int ok = h3_st_inventory_dir(path, info, detail, sizeof(detail));
    if (!ok) h3_set_error(ctx, "%s", detail);
    free(path);
    return ok;
}

h3_ctx *h3_load_dir(const char *model_dir) {
    h3_global_error[0] = '\0';
    if (!model_dir || !*model_dir) {
        h3_set_error(NULL, "model directory is required");
        return NULL;
    }
    h3_ctx *ctx = calloc(1, sizeof(*ctx));
    if (!ctx) {
        h3_set_error(NULL, "out of memory creating H3 context");
        return NULL;
    }
    ctx->model_dir = strdup(model_dir);
    if (!ctx->model_dir) {
        h3_set_error(NULL, "out of memory copying model path");
        free(ctx);
        return NULL;
    }
    if (!h3_require_file(ctx, "FL2VA/transformer/config.json") ||
        !h3_require_file(ctx, "FL2VA/tokenizer/tokenizer.json") ||
        !h3_inventory(ctx, "FL2VA/text_encoder", &ctx->model.text_encoder) ||
        !h3_inventory(ctx, "FL2VA/transformer", &ctx->model.fl2va_transformer) ||
        !h3_inventory(ctx, "FL2VA/video_vae/source", &ctx->model.video_vae) ||
        !h3_inventory(ctx, "FL2VA/audio_vae", &ctx->model.audio_vae)) {
        snprintf(h3_global_error, sizeof(h3_global_error), "%s", ctx->error);
        h3_free(ctx);
        return NULL;
    }
    /* Ref2VA is selected only by ordered-reference requests. Keep prompt-only
     * FL2VA usable while that optional 62 GiB checkpoint is not installed.
     * Availability is "the directory holds weights", not "it has an index":
     * a single-file checkpoint (the released int8_convrot safetensors) has no
     * model.safetensors.index.json. */
    char *ref_index = h3_path(
        ctx->model_dir, "Ref2VA/transformer/model.safetensors.index.json");
    char *ref_single = h3_path(ctx->model_dir,
                               "Ref2VA/transformer/model.safetensors");
    if (!ref_index || !ref_single) {
        free(ref_index);
        free(ref_single);
        h3_set_error(ctx, "out of memory resolving optional Ref2VA path");
        snprintf(h3_global_error, sizeof(h3_global_error), "%s", ctx->error);
        h3_free(ctx);
        return NULL;
    }
    int has_ref2va = h3_is_file(ref_index) || h3_is_file(ref_single);
    free(ref_index);
    free(ref_single);
    if (has_ref2va && !h3_inventory(
            ctx, "Ref2VA/transformer", &ctx->model.ref2va_transformer)) {
        snprintf(h3_global_error, sizeof(h3_global_error), "%s", ctx->error);
        h3_free(ctx);
        return NULL;
    }
    char device_error[256];
    if (!h3_device_probe(&ctx->device, device_error, sizeof(device_error))) {
        h3_set_error(ctx, "%s", device_error);
        snprintf(h3_global_error, sizeof(h3_global_error), "%s", ctx->error);
        h3_free(ctx);
        return NULL;
    }
    return ctx;
}

void h3_free(h3_ctx *ctx) {
    if (!ctx) return;
    h3_cache_clear(ctx);
    free(ctx->model_dir);
    free(ctx->text_cache_dir);
    free(ctx->dit_weight_key);
    free(ctx);
}

const char *h3_last_error(const h3_ctx *ctx) {
    return ctx ? ctx->error : h3_global_error;
}

const h3_device_info *h3_device(const h3_ctx *ctx) {
    return ctx ? &ctx->device : NULL;
}

const h3_model_info *h3_model(const h3_ctx *ctx) {
    return ctx ? &ctx->model : NULL;
}

static int h3_valid_params(h3_ctx *ctx, const h3_params *params) {
    if (!params) {
        h3_set_error(ctx, "generation parameters are required");
        return 0;
    }
    if (params->width < 32 || params->height < 32 ||
        params->width % H3_CANVAS_MULTIPLE ||
        params->height % H3_CANVAS_MULTIPLE) {
        h3_set_error(ctx, "width and height must be multiples of 32 and at least 32");
        return 0;
    }
    if ((int64_t)params->width * params->height > H3_MAX_PIXELS) {
        h3_set_error(ctx, "canvas exceeds the released 768*1344 pixel limit");
        return 0;
    }
    if ((params->render_width == 0) != (params->render_height == 0)) {
        h3_set_error(ctx, "render width and height must be set together");
        return 0;
    }
    if (params->render_width) {
        if (params->render_width < 32 || params->render_height < 32 ||
            params->render_width % H3_CANVAS_MULTIPLE ||
            params->render_height % H3_CANVAS_MULTIPLE ||
            params->render_width > params->width ||
            params->render_height > params->height ||
            (int64_t)params->render_width * params->height !=
                (int64_t)params->render_height * params->width) {
            h3_set_error(ctx,
                "internal render canvas must be same-aspect multiples of 32 "
                "no larger than the output canvas");
            return 0;
        }
    }
    if (params->frames < 5 || h3_align_frame_count(params->frames) > 362) {
        h3_set_error(ctx, "frames must align within the released 5..362 range");
        return 0;
    }
    if (params->steps < 2 || params->steps > H3_MAX_STEPS) {
        h3_set_error(ctx, "denoising steps must be in [2, 1000]");
        return 0;
    }
    if (params->denoise_reuse < 1 || params->denoise_reuse > 3) {
        h3_set_error(ctx, "denoise reuse must be in [1, 3]");
        return 0;
    }
    if (params->pdd8 != 0 && params->pdd8 != 1) {
        h3_set_error(ctx, "pdd8 must be zero or one");
        return 0;
    }
    if (params->pdd8 && params->steps != H3_PDD_NUM_STEPS / H3_PDD_BLOCK_SIZE) {
        h3_set_error(ctx,
                     "PDD 8-step needs exactly 8 denoising steps");
        return 0;
    }
    if (params->pdd8 && params->denoise_reuse != 1) {
        h3_set_error(ctx,
                     "PDD 8-step evaluates every step; reuse must be 1");
        return 0;
    }
    if (params->dit_layers < H3_MIN_DIT_LAYERS ||
        params->dit_layers > H3_DEFAULT_DIT_LAYERS) {
        h3_set_error(ctx, "DiT layers must be in [35, 50]");
        return 0;
    }
    if (params->core_reuse < 1 || params->core_reuse > 6) {
        h3_set_error(ctx, "core reuse must be in [1, 6]");
        return 0;
    }
    if (params->token_reduction != 0 && params->token_reduction != 1) {
        h3_set_error(ctx, "token reduction must be zero or one");
        return 0;
    }
    if (params->sol_attn != 0 && params->sol_attn != 1) {
        h3_set_error(ctx, "sol-attn must be zero or one");
        return 0;
    }
    if (params->fbc != 0 && params->fbc != 1) {
        h3_set_error(ctx, "first-block cache must be zero or one");
        return 0;
    }
    if (params->use_int8_row_fc2 != 0 &&
        params->use_int8_row_fc2 != 1) {
        h3_set_error(ctx, "int8 row FC2 must be zero or one");
        return 0;
    }
    if (params->use_reference_rope != 0 &&
        params->use_reference_rope != 1) {
        h3_set_error(ctx, "reference RoPE must be zero or one");
        return 0;
    }
    if (params->ssd_streaming != 0 && params->ssd_streaming != 1) {
        h3_set_error(ctx, "SSD streaming must be zero or one");
        return 0;
    }
    if (params->ssd_streaming && params->use_int8_row_fc2) {
        h3_set_error(ctx, "SSD streaming uses original BF16 weights and cannot "
                         "be combined with int8 row FC2");
        return 0;
    }
    if (params->use_int8_row_fc2 && params->use_slower_bf16_mlp) {
        h3_set_error(ctx, "int8 row FC2 cannot be combined with the BF16 MLP");
        return 0;
    }
    if (params->use_int8_row_fc2 && !h3_device(ctx)->metal4) {
#ifdef __APPLE__
        h3_set_error(ctx, "int8 row FC2 requires an M5-class Metal 4 GPU");
#else
        /* metal4 is "major >= 12" on CUDA, i.e. Blackwell.  The row FC2
         * kernel in h3_gpu.cu carries no arch guard, so this may be stricter
         * than the kernel really is -- nobody has measured row FC2 on sm_89,
         * and until someone does the message should at least name the
         * requirement this build actually enforces, not the Metal one it
         * inherited from the commit that introduced the flag. */
        h3_set_error(ctx, "int8 row FC2 requires an sm_120 (Blackwell) GPU");
#endif
        return 0;
    }
    if (params->preview_denoise != 0 && params->preview_denoise != 1) {
        h3_set_error(ctx, "denoising preview must be zero or one");
        return 0;
    }
    if (params->preview_denoise && !params->on_frame) {
        h3_set_error(ctx, "denoising preview requires a frame callback");
        return 0;
    }
    if (params->core_reuse > 1 && params->denoise_reuse > 1) {
        h3_set_error(ctx, "core reuse and denoiser reuse cannot be combined");
        return 0;
    }
    if (params->reference_count && !params->references) {
        h3_set_error(ctx, "reference_count is nonzero but references is NULL");
        return 0;
    }
    if (params->reference_count > 12) {
        h3_set_error(ctx, "Ref2VA supports at most 12 references");
        return 0;
    }
    if (params->reference_image_size != H3_REFERENCE_IMAGE_MATCH &&
        params->reference_image_size != H3_REFERENCE_IMAGE_MAX) {
        h3_set_error(ctx, "unknown reference image sizing policy");
        return 0;
    }
    if (params->reference_count && (params->first_frame || params->last_frame)) {
        h3_set_error(ctx, "full references cannot be combined with frame anchors");
        return 0;
    }
    size_t images = 0, videos = 0, audio_inputs = 0, visual = 0;
    for (size_t index = 0; index < params->reference_count; index++) {
        const h3_reference *reference = &params->references[index];
        if (!reference->path || !*reference->path) {
            h3_set_error(ctx, "reference %zu has no input path", index + 1);
            return 0;
        }
        switch (reference->kind) {
        case H3_REFERENCE_IMAGE:
            images++; visual++;
            break;
        case H3_REFERENCE_VIDEO:
            videos++; visual++;
            if (reference->include_embedded_audio) audio_inputs++;
            break;
        case H3_REFERENCE_AUDIO:
            audio_inputs++;
            break;
        case H3_REFERENCE_VIDEO_AUDIO:
            videos++; visual++; audio_inputs++;
            if (!reference->audio_path || !*reference->audio_path) {
                h3_set_error(ctx,
                    "video+audio reference %zu has no soundtrack path",
                    index + 1);
                return 0;
            }
            break;
        default:
            h3_set_error(ctx, "reference %zu has an unknown type", index + 1);
            return 0;
        }
    }
    if (images > 9 || videos > 3 || audio_inputs > 3) {
        h3_set_error(ctx,
            "Ref2VA limits are 9 images, 3 videos, and 3 audio inputs");
        return 0;
    }
    if (params->reference_count && !visual) {
        h3_set_error(ctx, "reference audio requires an image or video reference");
        return 0;
    }
    return 1;
}

typedef struct {
    h3_ctx *ctx;
    const h3_params *params;
    int cancelled;
} h3_generation_progress;

static void h3_progress_emit(h3_generation_progress *state, const char *phase,
                             int completed, int total) {
    if (!state || state->cancelled || !state->params->on_progress) return;
    if (state->params->on_progress(phase, completed, total,
                                   state->params->callback_opaque)) {
        state->cancelled = 1;
        h3_set_error(state->ctx, "generation cancelled during %s", phase);
    }
}

static void h3_text_progress_bridge(int completed, int total, void *opaque) {
    h3_progress_emit(opaque, "text encoder", completed, total);
}

static void h3_dit_progress_bridge(const char *phase, int completed, int total,
                                   void *opaque) {
    h3_progress_emit(opaque, phase, completed, total);
}

static void h3_vae_progress_bridge(int completed, int total, void *opaque) {
    h3_progress_emit(opaque, "video VAE load", completed, total);
}

/* Loading the decoder is 24 blocks; decoding the video is a different number
 * of tiles, and on a 56-frame run it is the single most expensive stage. It
 * reports under its own name so the bar keeps moving through it instead of
 * sitting on a finished "load". */
static void h3_vae_decode_progress_bridge(int completed, int total, void *opaque) {
    h3_progress_emit(opaque, "video VAE decode", completed, total);
}

static void h3_preview_vae_progress_bridge(int completed, int total,
                                           void *opaque) {
    h3_progress_emit(opaque, "preview VAE load", completed, total);
}

static void h3_audio_vae_progress_bridge(int completed, int total,
                                         void *opaque) {
    h3_progress_emit(opaque, "audio VAE", completed, total);
}

static void h3_audio_encoder_progress_bridge(int completed, int total,
                                             void *opaque) {
    h3_progress_emit(opaque, "audio VAE encoder", completed, total);
}

static void h3_video_encoder_progress_bridge(int completed, int total,
                                             void *opaque) {
    h3_progress_emit(opaque, "video VAE encoder", completed, total);
}

static h3_video_vae_decoder *h3_acquire_video_decoder(
        h3_ctx *ctx, const char *key, const char *weight_directory,
        int latent_height, int latent_width, h3_video_vae_progress progress,
        void *progress_opaque, int *cached, char *error, size_t error_size) {
    *cached = 0;
    if (ctx->cache_enabled && ctx->video_decoder &&
        ctx->video_decoder_key && !strcmp(ctx->video_decoder_key, key)) {
        *cached = 1;
        fprintf(stderr, "h3: video VAE cache hit\n");
        return ctx->video_decoder;
    }
    if (ctx->cache_enabled) {
        h3_video_vae_decoder_free(ctx->video_decoder);
        ctx->video_decoder = NULL;
        free(ctx->video_decoder_key);
        ctx->video_decoder_key = NULL;
    }
    h3_video_vae_decoder *decoder = h3_video_vae_decoder_load(
        weight_directory, "h3_shaders.metal", latent_height, latent_width,
        progress, progress_opaque, error, error_size);
    if (!decoder || !ctx->cache_enabled) return decoder;
    char *key_copy = strdup(key);
    if (!key_copy) {
        fprintf(stderr, "h3: warning: could not retain video VAE cache key\n");
        return decoder;
    }
    ctx->video_decoder = decoder;
    ctx->video_decoder_key = key_copy;
    *cached = 1;
    fprintf(stderr, "h3: video VAE cache miss; decoder retained\n");
    return decoder;
}

static void h3_vision_progress_bridge(int completed, int total, void *opaque) {
    h3_progress_emit(opaque, "Qwen vision", completed, total);
}

static uint8_t *h3_rgb_f32_to_u8(const float *rgb, size_t count) {
    uint8_t *output = malloc(count);
    if (!output) return NULL;
    for (size_t index = 0; index < count; index++) {
        float scaled = rgb[index] * 255.0f;
        if (scaled < 0.0f) scaled = 0.0f;
        if (scaled > 255.0f) scaled = 255.0f;
        output[index] = (uint8_t)lrintf(scaled);
    }
    return output;
}

typedef struct {
    h3_generation_progress *progress;
    h3_video_vae_decoder *decoder;
    int latent_t;
    int latent_h;
    int latent_w;
    int output_frames;
    int output_width;
    int output_height;
    int failed;
} h3_live_preview;

static int h3_deliver_denoise_preview(int completed_steps, int total_steps,
                                      const float *video_latent,
                                      size_t video_elements, void *opaque) {
    h3_live_preview *preview = opaque;
    if (!preview || !preview->progress || !preview->decoder || !video_latent) {
        if (preview && preview->progress)
            h3_set_error(preview->progress->ctx,
                         "invalid denoising preview latent");
        if (preview) preview->failed = 1;
        return 1;
    }
    size_t expected = (size_t)24 * (size_t)preview->latent_t *
                      (size_t)preview->latent_h * (size_t)preview->latent_w;
    if (video_elements != expected) {
        h3_set_error(preview->progress->ctx,
                     "invalid denoising preview latent size");
        preview->failed = 1;
        return 1;
    }
    char detail[512];
    h3_video_frames decoded;
    memset(&decoded, 0, sizeof(decoded));
    int frame_index = 0;
    if (!h3_video_vae_decoder_preview(
            preview->decoder, video_latent, preview->latent_t,
            &decoded, &frame_index, detail, sizeof(detail))) {
        h3_set_error(preview->progress->ctx,
                     "cannot decode denoising preview: %s", detail);
        preview->failed = 1;
        return 1;
    }
    size_t count = (size_t)decoded.width * (size_t)decoded.height * 3;
    uint8_t *rgb = h3_rgb_f32_to_u8(decoded.rgb, count);
    h3_video_frames_free(&decoded);
    if (!rgb) {
        h3_set_error(preview->progress->ctx,
                     "out of memory converting denoising preview");
        preview->failed = 1;
        return 1;
    }
    int source_width = preview->latent_w * H3_VAE_SPATIAL_RATIO;
    int source_height = preview->latent_h * H3_VAE_SPATIAL_RATIO;
    if (source_width != preview->output_width ||
        source_height != preview->output_height) {
        uint8_t *resized = NULL;
        if (!h3_resize_rgb24_high_quality(
                rgb, 1, source_width, source_height,
                preview->output_width, preview->output_height, &resized)) {
            free(rgb);
            h3_set_error(preview->progress->ctx,
                         "cannot resize denoising preview");
            preview->failed = 1;
            return 1;
        }
        free(rgb);
        rgb = resized;
    }
    h3_frame frame = {
        preview->output_width, preview->output_height,
        preview->output_width * 3, rgb, frame_index,
        preview->output_frames, completed_steps - 1, total_steps
    };
    int cancelled = preview->progress->params->on_frame(
        &frame, preview->progress->params->callback_opaque);
    free(rgb);
    if (cancelled) {
        h3_set_error(preview->progress->ctx,
                     "generation cancelled during denoising preview %d",
                     completed_steps);
        preview->failed = 1;
        return 1;
    }
    return 0;
}

/* Qwen consumes reference video as time-major two-frame blocks, while the
 * visual VAE and media boundary retain channel-major [3,T,H,W]. */
static float *h3_extract_vision_pair(const float *pixels, int frames,
                                     int height, int width,
                                     int first, int second) {
    if (!pixels || frames < 1 || height < 1 || width < 1 || first < 0 ||
        second < 0 || first >= frames || second >= frames) return NULL;
    size_t area = (size_t)height * (size_t)width;
    if (area > SIZE_MAX / 6 || 6 * area > SIZE_MAX / sizeof(float)) return NULL;
    float *pair = malloc(6 * area * sizeof(*pair));
    if (!pair) return NULL;
    const int times[2] = {first, second};
    for (int time = 0; time < 2; time++)
        for (int channel = 0; channel < 3; channel++) {
            size_t source = ((size_t)channel * (size_t)frames +
                             (size_t)times[time]) * area;
            size_t destination = ((size_t)time * 3 +
                                  (size_t)channel) * area;
            memcpy(pair + destination, pixels + source,
                   area * sizeof(*pair));
        }
    return pair;
}

/* Device VRAM, for peaks that have to be compared with the card rather than
 * with one context's tensor counters: h3_gpu's own peak only sees the tensors
 * that context allocated, so it cannot show whether the DiT and the VAE
 * overlapped. cudaMemGetInfo counts blocks another process -- or the
 * allocator's pool -- still holds as used, which is the number that decides
 * whether a request fits. */
typedef struct {
    uint64_t total;
    uint64_t peak_used;
    int known;
} h3_vram_watch;

/* The INT8 DiT maps about 19.7 GiB. Below this much free memory the load dies
 * inside cudaMalloc only after the whole checkpoint has been read. */
#define H3_DIT_VRAM_FLOOR_GIB 20.5

static double h3_mib(uint64_t bytes) {
    return (double)bytes / (1024.0 * 1024.0);
}

static void h3_vram_mark(h3_vram_watch *watch, const char *phase) {
    uint64_t free_bytes = 0, total_bytes = 0;
    if (!h3_gpu_device_memory(&free_bytes, &total_bytes) || !total_bytes)
        return;
    uint64_t used = total_bytes > free_bytes ? total_bytes - free_bytes : 0;
    watch->total = total_bytes;
    watch->known = 1;
    if (used > watch->peak_used) watch->peak_used = used;
    if (!h3_env_on("H3_PROFILE")) return;
    fprintf(stderr,
            "h3 vram: %-26s used=%7.0f MiB free=%7.0f MiB peak=%7.0f MiB "
            "of %.0f MiB\n", phase, h3_mib(used), h3_mib(free_bytes),
            h3_mib(watch->peak_used), h3_mib(total_bytes));
}

/* Warn before the weight read instead of failing inside the load. */
static void h3_vram_preflight(h3_vram_watch *watch) {
    uint64_t free_bytes = 0, total_bytes = 0;
    if (!h3_gpu_device_memory(&free_bytes, &total_bytes) || !total_bytes)
        return;
    watch->total = total_bytes;
    watch->known = 1;
    double free_gib = (double)free_bytes / (1024.0 * 1024.0 * 1024.0);
    double total_gib = (double)total_bytes / (1024.0 * 1024.0 * 1024.0);
    if (free_gib >= H3_DIT_VRAM_FLOOR_GIB) return;
    fprintf(stderr,
            "h3: warning: only %.1f GiB of %.1f GiB VRAM is free; the INT8 "
            "DiT maps about 19.7 GiB and wants %.1f GiB of headroom.\n"
            "h3: warning: stop whatever is holding it (nvidia-smi "
            "--query-compute-apps=pid,process_name,used_memory --format=csv), "
            "or shrink the model: --layers 40 drops whole DiT blocks, while "
            "--frames and --width/--height only trim the activation end. "
            "Generation continues, but an allocation failure mid-load is "
            "likely.\n", free_gib, total_gib, H3_DIT_VRAM_FLOOR_GIB);
}

/* Startup warm-up for the resident service: map the denoiser's weights with
 * a minimal text-only layout so the first request only has to rebind the
 * layout-derived state. The layout is deliberately not the one any real
 * request will use, so the first request always takes the rebind path; what
 * is being paid for here is the 19 GiB weight read and the merged LoRA, both
 * of which are prompt-independent. */
#define H3_PRELOAD_TEXT_TOKENS 32

/* HyperFlow checkpoints carry their sampling knots as a small F32 tensor in
 * the DiT shard. Probing used to be a boolean (`hyperflow_sigmas` present);
 * read the values too so the released 6-step grid is taken from the
 * checkpoint rather than duplicated in C. Other step counts keep the
 * canonical 4/8-step grids from HyperFlow's schedule.py. */
#define H3_HYPERFLOW_SIGMAS_MAX 8
typedef struct {
    int hyperflow;
    size_t count;
    float video[H3_HYPERFLOW_SIGMAS_MAX];
} h3_hyperflow_probe_result;

static h3_hyperflow_probe_result h3_hyperflow_probe(const h3_ctx *ctx) {
    h3_hyperflow_probe_result result;
    memset(&result, 0, sizeof(result));
    char *transformer = h3_path(ctx->model_dir, "FL2VA/transformer");
    if (!transformer) return result;
    if (h3_st_dir_has_tensor(transformer, "hyperflow_sigmas")) {
        result.hyperflow = 1;
        result.count = h3_st_dir_read_f32(transformer, "hyperflow_sigmas",
                                         result.video, H3_HYPERFLOW_SIGMAS_MAX);
    }
    free(transformer);
    return result;
}

static int h3_hyperflow_schedule(const h3_hyperflow_probe_result *probe,
                                 int steps, h3_sigma_schedule *sigmas) {
    if (probe->count == (size_t)steps + 1 &&
        h3_hyperflow_schedule_from_stored(probe->video, steps, sigmas))
        return 1;
    return h3_hyperflow_schedule_build(steps, sigmas);
}

typedef struct {
    const char *name;
    int had_value;
    char previous[512];
} h3_env_guard;

static void h3_env_guard_set(h3_env_guard *guard, const char *name,
                             const char *value) {
    guard->name = name;
    const char *existing = getenv(name);
    if (existing) {
        guard->had_value = 1;
        snprintf(guard->previous, sizeof(guard->previous), "%s", existing);
    } else {
        guard->had_value = 0;
        guard->previous[0] = '\0';
    }
    if (value) setenv(name, value, 1);
    else unsetenv(name);
}

static void h3_env_guard_restore(const h3_env_guard *guard) {
    if (!guard || !guard->name) return;
    if (guard->had_value) setenv(guard->name, guard->previous, 1);
    else unsetenv(guard->name);
}

int h3_dit_preload(h3_ctx *ctx, const h3_params *params,
                   char *error, size_t error_size) {
    h3_env_guard lora_guard = {NULL, 0, ""};
    char detail[512];
    detail[0] = '\0';
    if (!ctx || !params) {
        if (error && error_size) snprintf(error, error_size,
                                          "preload requires a context and parameters");
        return 0;
    }
    /* Same detection as h3_generate: a HyperFlow checkpoint owns its sampling
     * grid, so warming the PDD shape here would miss the first request. */
    h3_params local = *params;
    h3_hyperflow_probe_result probe = h3_hyperflow_probe(ctx);
    int hyperflow = probe.hyperflow;
    if (hyperflow) {
        local.pdd8 = 0;
        if (local.steps != 4 && local.steps != 6 && local.steps != 8)
            local.steps = 6;
        params = &local;
    }
    /* The LoRA path is part of the weight identity, so it is resolved
     * before the key is built. */
    if (params->pdd8 && !h3_env_on("H3_LORA"))
        h3_env_guard_set(&lora_guard, "H3_LORA", h3_pdd_lora_default(ctx));
    char *weight_key = h3_dit_weight_key(ctx, params, 0, params->width,
                                         params->height);
    if (!weight_key) {
        h3_env_guard_restore(&lora_guard);
        if (error && error_size) snprintf(error, error_size,
                                          "cannot build the DiT weight key");
        return 0;
    }
    if (ctx->dit && ctx->dit_weight_key &&
        !strcmp(ctx->dit_weight_key, weight_key)) {
        free(weight_key);
        h3_env_guard_restore(&lora_guard);
        return 1;
    }
    if (ctx->dit) {
        h3_dit_free(ctx->dit);
        ctx->dit = NULL;
        free(ctx->dit_key);
        ctx->dit_key = NULL;
        free(ctx->dit_weight_key);
        ctx->dit_weight_key = NULL;
    }
    char *dit_path = h3_path(ctx->model_dir, "FL2VA/transformer");
    h3_temporal_shape temporal = h3_temporal(params->frames);
    int latent_w, latent_h;
    h3_latent_canvas(params->width, params->height, &latent_w, &latent_h);
    h3_text_embedding text;
    memset(&text, 0, sizeof(text));
    text.tokens = H3_PRELOAD_TEXT_TOKENS;
    text.width = H3_TEXT_HIDDEN_SIZE;
    text.values = calloc(text.tokens * text.width, sizeof(*text.values));
    h3_layout layout;
    memset(&layout, 0, sizeof(layout));
    h3_sigma_schedule sigmas;
    memset(&sigmas, 0, sizeof(sigmas));
    int scheduled = params->pdd8 ? h3_pdd_schedule_build(&sigmas) :
        hyperflow ? h3_hyperflow_schedule(&probe, params->steps, &sigmas) :
                    h3_serving_schedule_build(params->steps, &sigmas);
    h3_layout_spec spec = {(int)text.tokens, temporal.video_t, latent_h,
                           latent_w, temporal.audio_t, temporal.frame_count,
                           NULL, 0, NULL, 0};
    h3_dit *dit = NULL;
    if (dit_path && text.values && scheduled &&
        h3_layout_build(&spec, &layout, detail, sizeof(detail))) {
        float rope_scale = !params->use_reference_rope &&
            params->width == 256 && params->height == 256 ? 0.5f : 1.0f;
        dit = h3_dit_load_t2va(
            dit_path, "h3_shaders.metal", &text, &layout, &sigmas,
            (unsigned)params->dit_layers, (unsigned)params->core_reuse,
            params->token_reduction, params->ssd_streaming, rope_scale,
            params->use_slower_bf16_mlp, params->use_slower_bf16_qkv,
            params->use_slower_bf16_attention_output,
            params->use_slower_row_major_attention_output,
            params->use_slower_unfused_int8_inputs,
            params->use_slower_unfused_qkv_rope,
            params->use_slower_scalar_qkv_rms,
            params->use_slower_uncached_int8_scales,
            params->use_slower_dynamic_fc1_k,
            params->use_slower_grouped_quantizer,
            params->use_int8_row_fc2,
            NULL, NULL, detail, sizeof(detail));
        if (dit && params->pdd8 &&
            !h3_dit_enable_pdd_heads(dit, detail, sizeof(detail))) {
            h3_dit_free(dit);
            dit = NULL;
        }
    }
    free(text.values);
    h3_layout_free(&layout);
    free(dit_path);
    h3_env_guard_restore(&lora_guard);
    if (!dit) {
        free(weight_key);
        if (error && error_size)
            snprintf(error, error_size, "%s",
                     *detail ? detail : "the DiT preload failed");
        return 0;
    }
    char *key_copy = strdup("preload");
    if (!key_copy) {
        h3_dit_free(dit);
        free(weight_key);
        if (error && error_size) snprintf(error, error_size,
                                          "out of memory retaining the preloaded DiT");
        return 0;
    }
    ctx->dit = dit;
    ctx->dit_key = key_copy;
    ctx->dit_weight_key = weight_key;
    ctx->dit_loads++;
    return 1;
}

h3_result *h3_generate(h3_ctx *ctx, const char *prompt,
                       const h3_params *params) {
    h3_env_guard sol_attn_guard = {NULL, 0, ""};
    h3_env_guard fbc_guard = {NULL, 0, ""};
    h3_env_guard lora_guard = {NULL, 0, ""};
    if (!ctx) return NULL;
    ctx->error[0] = '\0';
    if (!prompt || !*prompt) {
        h3_set_error(ctx, "prompt must not be empty");
        return NULL;
    }
    /* A distilled HyperFlow checkpoint defines its own sampling grid and has no
     * per-step PDD heads, so the PDD path cannot run it. Detect it from the
     * checkpoint itself instead of asking the caller to know. */
    h3_params local = *params;
    h3_hyperflow_probe_result probe = h3_hyperflow_probe(ctx);
    int hyperflow = probe.hyperflow;
    if (hyperflow) {
        if (local.pdd8 && !getenv("H3_QUIET"))
            fprintf(stderr, "h3: HyperFlow checkpoint: sampling its own grid "
                    "instead of the PDD 8-step one\n");
        local.pdd8 = 0;
        if (local.steps != 4 && local.steps != 6 && local.steps != 8)
            local.steps = 6;
    }
    params = &local;
    if (!h3_valid_params(ctx, params)) return NULL;
    if (params->token_reduction)
        fprintf(stderr,
            "h3: --token-reduction is on: speed comes with visible quality "
            "loss (not bit-identical). Middle DiT blocks pool adjacent "
            "horizontal video tokens; fox-fast vs off is ~17.8 dB PSNR / "
            "0.72 SSIM (luma ~16 dB). See README.\n");
    if (params->sol_attn) {
        h3_env_guard_set(&sol_attn_guard, "H3_SOL_ATTN", "1");
        fprintf(stderr,
            "h3: --sol-attn is on: long-sequence SDPA keeps important KV "
            "tiles and approximates the rest (not bit-identical). fox-fast "
            "vs off is ~17.6 dB PSNR / 0.71 SSIM — same class as "
            "--token-reduction, not KEEP. Tune H3_SOL_ATTN_TAU (default 0.5).\n");
    }
    if (params->fbc) h3_env_guard_set(&fbc_guard, "H3_FBC", "1");
    /* Lifecycle ownership: a resident service keeps the denoiser and pays for
     * the VAEs on top; everything else releases the DiT before decoding. */
    int keep_dit = params->keep_dit || h3_env_on("H3_KEEP_DIT");
    h3_vram_watch vram = {0, 0, 0};
    /* A retained denoiser is already paid for; only a cold start can trip
     * the residency preflight. */
    if (!ctx->dit) h3_vram_preflight(&vram);
    h3_vram_mark(&vram, "start");
    int render_width = params->render_width ? params->render_width :
                                               params->width;
    int render_height = params->render_height ? params->render_height :
                                                 params->height;
    if (h3_align_frame_count(params->frames) < 22) {
        h3_set_error(ctx,
            "generation requires at least one trained 22-frame decoder chunk");
        return NULL;
    }
    int ref2va = params->reference_count != 0;
    if (ref2va && !ctx->model.ref2va_transformer.files) {
        h3_set_error(ctx, "ordered references require the Ref2VA checkpoint");
        return NULL;
    }
    h3_generation_progress progress = {ctx, params, 0};
    h3_temporal_shape temporal = h3_temporal(params->frames);
    int latent_w, latent_h;
    h3_latent_canvas(render_width, render_height, &latent_w, &latent_h);
    h3_tokenizer *tokenizer = NULL;
    uint32_t *ids = NULL;
    size_t token_count = 0;
    size_t visual_capacity = ref2va ? params->reference_count :
        (size_t)(params->first_frame != NULL) +
        (size_t)(params->last_frame != NULL);
    size_t visual_count = 0;
    float **condition_pixels = NULL;
    int *condition_widths = NULL;
    int *condition_heights = NULL;
    int *condition_frames = NULL;
    size_t *visual_reference_indices = NULL;
    size_t *reference_visual_indices = NULL;
    h3_vision_output *vision_outputs = NULL;
    size_t vision_output_count = 0;
    h3_reference_presentation *presentations = NULL;
    double **presentation_timestamps = NULL;
    h3_layout_ref *layout_references = NULL;
    int keyframes[2] = {0, 0};
    size_t keyframe_count = 0;
    float *condition_video_rows = NULL;
    size_t condition_video_elements = 0;
    float *condition_audio_rows = NULL;
    size_t condition_audio_elements = 0;
    h3_text_embedding text;
    memset(&text, 0, sizeof(text));
    h3_layout layout;
    memset(&layout, 0, sizeof(layout));
    h3_dit *dit = NULL;
    h3_video_vae_decoder *preview_decoder = NULL;
    pthread_t vae_prefetch = 0;
    int vae_prefetch_started = 0;
    h3_live_preview live_preview;
    memset(&live_preview, 0, sizeof(live_preview));
    float *video = NULL, *audio = NULL;
    h3_video_frames frames;
    memset(&frames, 0, sizeof(frames));
    h3_audio_waveform waveform;
    memset(&waveform, 0, sizeof(waveform));
    uint8_t *rgb8 = NULL;
    h3_result *result = NULL;
    char *conditioning_key = NULL;
    char *prepared_key = NULL;
    char *decoder_key = NULL;
    int conditioning_hit = 0;
    int conditioned = 0;
    int dit_is_cached = 0;
    int decoder_is_cached = 0;
    char *tokenizer_path = h3_component_path(ctx, ref2va,
        "Ref2VA/tokenizer/tokenizer.json", "FL2VA/tokenizer/tokenizer.json");
    char *text_path = h3_component_path(ctx, ref2va,
        "Ref2VA/text_encoder", "FL2VA/text_encoder");
    char *dit_path = h3_component_path(ctx, ref2va,
        "Ref2VA/transformer", "FL2VA/transformer");
    char *vae_path = h3_component_path(ctx, ref2va,
        "Ref2VA/video_vae/source", "FL2VA/video_vae/source");
    char *audio_vae_path = h3_component_path(ctx, ref2va,
        "Ref2VA/audio_vae", "FL2VA/audio_vae");
    if (!tokenizer_path || !text_path || !dit_path || !vae_path ||
        !audio_vae_path) {
        h3_set_error(ctx, "out of memory resolving generation model paths");
        goto cleanup;
    }
    conditioning_key = h3_conditioning_key(
        prompt, params, render_width, render_height, ref2va);
    if (!conditioning_key) {
        h3_set_error(ctx, "out of memory constructing conditioning cache key");
        goto cleanup;
    }
    prepared_key = h3_prepared_key(
        conditioning_key, params, render_width, render_height);
    if (!prepared_key) {
        h3_set_error(ctx, "out of memory constructing prepared-model cache key");
        goto cleanup;
    }
    h3_key decoder_cache_key = {0};
    if (!h3_key_append(&decoder_cache_key, "%s|%dx%d", vae_path,
                       latent_h, latent_w)) {
        h3_set_error(ctx, "out of memory constructing decoder cache key");
        goto cleanup;
    }
    decoder_key = decoder_cache_key.text;
    if (ctx->cache_enabled && ctx->video_decoder &&
        (!ctx->video_decoder_key || strcmp(ctx->video_decoder_key, decoder_key))) {
        h3_video_vae_decoder_free(ctx->video_decoder);
        ctx->video_decoder = NULL;
        free(ctx->video_decoder_key);
        ctx->video_decoder_key = NULL;
    }
    /* A retained DiT survives every request that reuses its weights: the
     * prompt and the layout are rebound, not reloaded. Only a different
     * weight structure (checkpoint, LoRA, sigma grid, block count, kernel
     * class) drops it, and it drops here -- before the text encoder runs --
     * so the reload never stacks on top of the old weights. The LoRA path is
     * resolved first because it is part of the weight identity. */
    if (params->pdd8 && !h3_env_on("H3_LORA"))
        h3_env_guard_set(&lora_guard, "H3_LORA", h3_pdd_lora_default(ctx));
    char *dit_weight_key = h3_dit_weight_key(ctx, params, ref2va,
                                             render_width, render_height);
    if (ctx->dit && ctx->dit_weight_key &&
        (!dit_weight_key || strcmp(ctx->dit_weight_key, dit_weight_key))) {
        h3_dit_free(ctx->dit);
        ctx->dit = NULL;
        free(ctx->dit_key);
        ctx->dit_key = NULL;
        free(ctx->dit_weight_key);
        ctx->dit_weight_key = NULL;
        fprintf(stderr,
                "h3: dropping the retained DiT: the weight structure changed\n");
    }
    conditioning_hit = ctx->cache_enabled && ctx->conditioning_key &&
        !strcmp(ctx->conditioning_key, conditioning_key);
    char detail[512];
    if (conditioning_hit) {
        size_t cached_reference_count = 0;
        if (!h3_conditioning_cache_load(
                ctx, &text, &condition_video_rows, &condition_video_elements,
                &condition_audio_rows, &condition_audio_elements,
                &layout_references, &cached_reference_count, &conditioned) ||
            cached_reference_count != (ref2va ? params->reference_count : 0)) {
            h3_set_error(ctx, "cannot restore cached conditioning");
            goto cleanup;
        }
        if (!ref2va) {
            if (params->first_frame) keyframes[keyframe_count++] = 0;
            if (params->last_frame)
                keyframes[keyframe_count++] = temporal.frame_count - 1;
        }
        fprintf(stderr, "h3: conditioning cache hit\n");
    } else {
    if (visual_capacity) {
        condition_pixels = calloc(visual_capacity, sizeof(*condition_pixels));
        condition_widths = calloc(visual_capacity, sizeof(*condition_widths));
        condition_heights = calloc(visual_capacity, sizeof(*condition_heights));
        condition_frames = calloc(visual_capacity, sizeof(*condition_frames));
        visual_reference_indices = calloc(
            visual_capacity, sizeof(*visual_reference_indices));
        reference_visual_indices = malloc(
            params->reference_count * sizeof(*reference_visual_indices));
        if (reference_visual_indices)
            for (size_t index = 0; index < params->reference_count; index++)
                reference_visual_indices[index] = SIZE_MAX;
        if (ref2va) {
            layout_references = calloc(visual_capacity,
                                       sizeof(*layout_references));
            presentations = calloc(params->reference_count,
                                   sizeof(*presentations));
            presentation_timestamps = calloc(
                params->reference_count, sizeof(*presentation_timestamps));
        }
        if (!condition_pixels || !condition_widths || !condition_heights ||
            !condition_frames || !visual_reference_indices ||
            !reference_visual_indices ||
            (ref2va && (!layout_references || !presentations ||
                        !presentation_timestamps))) {
            h3_set_error(ctx, "out of memory preparing visual references");
            goto cleanup;
        }
    }
    h3_progress_emit(&progress, "tokenizer", 0, 1);
    tokenizer = h3_tokenizer_load(tokenizer_path, detail, sizeof(detail));
    if (!tokenizer) {
        h3_set_error(ctx, "%s", detail);
        goto cleanup;
    }
    h3_progress_emit(&progress, "tokenizer", 1, 1);
    if (progress.cancelled) goto cleanup;
    if (ref2va) {
        for (size_t index = 0; index < params->reference_count; index++) {
            const h3_reference *reference = &params->references[index];
            if (reference->kind == H3_REFERENCE_AUDIO) {
                presentations[index].kind = H3_PRESENTATION_AUDIO;
                layout_references[index] = (h3_layout_ref){
                    H3_LAYOUT_REF_AUDIO, 0, 0, 0, 0};
                continue;
            }
            int source_width, source_height, media_width, media_height;
            if (!h3_ffprobe_visual_size(reference->path,
                                        &source_width, &source_height,
                                        detail, sizeof(detail))) {
                h3_set_error(ctx, "%s", detail);
                goto cleanup;
            }
            if (reference->kind == H3_REFERENCE_IMAGE) {
                if (!h3_reference_image_canvas(
                        source_width, source_height,
                        render_width, render_height,
                        params->reference_image_size == H3_REFERENCE_IMAGE_MAX ?
                        2048 : 0, &media_width, &media_height)) {
                    h3_set_error(ctx,
                        "cannot resolve reference image %zu canvas", index + 1);
                    goto cleanup;
                }
                if (!h3_ffmpeg_read_image_f32(
                        reference->path, media_width, media_height,
                        H3_IMAGE_FIT_STRETCH, &condition_pixels[visual_count],
                        detail, sizeof(detail))) {
                    h3_set_error(ctx, "%s", detail);
                    goto cleanup;
                }
                condition_frames[visual_count] = 1;
                presentations[index].kind = H3_PRESENTATION_IMAGE;
                presentations[index].vision_count = 1;
                vision_output_count++;
            } else {
                if (!h3_reference_video_canvas(
                        source_width, source_height,
                        &media_width, &media_height)) {
                    h3_set_error(ctx,
                        "cannot resolve reference video %zu canvas", index + 1);
                    goto cleanup;
                }
                if (!h3_ffmpeg_read_video_f32(
                        reference->path, media_width, media_height,
                        temporal.frame_count, &condition_pixels[visual_count],
                        &condition_frames[visual_count],
                        detail, sizeof(detail))) {
                    h3_set_error(ctx, "%s", detail);
                    goto cleanup;
                }
                size_t samples = ((size_t)condition_frames[visual_count] + 11) / 12;
                size_t blocks = (samples + 1) / 2;
                if (vision_output_count > SIZE_MAX - blocks) {
                    h3_set_error(ctx, "reference video vision count overflows");
                    goto cleanup;
                }
                presentation_timestamps[index] = malloc(
                    blocks * sizeof(*presentation_timestamps[index]));
                if (!presentation_timestamps[index]) {
                    h3_set_error(ctx,
                        "out of memory allocating reference video timestamps");
                    goto cleanup;
                }
                for (size_t block = 0; block < blocks; block++) {
                    size_t first = 2 * block;
                    size_t second = first + 1 < samples ? first + 1 : first;
                    presentation_timestamps[index][block] =
                        ((double)first + (double)second) / 4.0;
                }
                presentations[index].kind = H3_PRESENTATION_VIDEO;
                presentations[index].vision_count = blocks;
                presentations[index].timestamps = presentation_timestamps[index];
                vision_output_count += blocks;
            }
            condition_widths[visual_count] = media_width;
            condition_heights[visual_count] = media_height;
            visual_reference_indices[visual_count] = index;
            reference_visual_indices[index] = visual_count;
            int ref_latent_w, ref_latent_h;
            h3_latent_canvas(media_width, media_height,
                             &ref_latent_w, &ref_latent_h);
            layout_references[index] = (h3_layout_ref){
                reference->kind == H3_REFERENCE_IMAGE ?
                    H3_LAYOUT_REF_IMAGE : H3_LAYOUT_REF_VIDEO,
                h3_video_encoder_latent_t(condition_frames[visual_count]),
                ref_latent_h, ref_latent_w, 0};
            visual_count++;
        }

        size_t total_audio_samples = 0;
        for (size_t index = 0; index < params->reference_count; index++) {
            const h3_reference *reference = &params->references[index];
            const char *audio_path = NULL;
            int truncate = 0;
            int max_samples = 32000 * 15;
            if (reference->kind == H3_REFERENCE_AUDIO) {
                audio_path = reference->path;
            } else if (reference->kind == H3_REFERENCE_VIDEO_AUDIO) {
                audio_path = reference->audio_path;
                truncate = 1;
            } else if (reference->kind == H3_REFERENCE_VIDEO &&
                       reference->include_embedded_audio) {
                audio_path = reference->path;
                truncate = 1;
            }
            if (!audio_path) continue;
            if (truncate) {
                size_t visual = reference_visual_indices[index];
                if (visual == SIZE_MAX) {
                    h3_set_error(ctx,
                        "video soundtrack %zu has no decoded video", index + 1);
                    goto cleanup;
                }
                max_samples = (int)llround(
                    (double)condition_frames[visual] * 32000.0 / H3_FPS);
                if (max_samples < 64000) {
                    h3_set_error(ctx,
                        "video soundtrack %zu requires at least 2 seconds; "
                        "request at least 56 output frames", index + 1);
                    goto cleanup;
                }
            }
            float *pcm = NULL;
            int samples = 0;
            if (!h3_ffmpeg_read_audio_f32(
                    audio_path, max_samples, truncate, &pcm, &samples,
                    detail, sizeof(detail))) {
                free(pcm);
                h3_set_error(ctx, "%s", detail);
                goto cleanup;
            }
            if ((size_t)samples > (size_t)32000 * 15 - total_audio_samples) {
                free(pcm);
                h3_set_error(ctx,
                    "ordered reference audio exceeds 15 seconds in total");
                goto cleanup;
            }
            h3_audio_latent latent;
            memset(&latent, 0, sizeof(latent));
            if (!h3_audio_vae_encode(
                    audio_vae_path, "h3_shaders.metal", pcm, samples,
                    h3_audio_encoder_progress_bridge, &progress, &latent,
                    detail, sizeof(detail))) {
                free(pcm);
                h3_audio_latent_free(&latent);
                h3_set_error(ctx, "%s", detail);
                goto cleanup;
            }
            free(pcm);
            if (latent.channels != 32 || latent.stereo != 2 ||
                latent.length < 1 ||
                (size_t)latent.length > SIZE_MAX / 2 / 32) {
                h3_audio_latent_free(&latent);
                h3_set_error(ctx,
                    "reference audio encoder produced invalid geometry");
                goto cleanup;
            }
            size_t elements = (size_t)latent.length * 2 * 32;
            if (condition_audio_elements > SIZE_MAX - elements ||
                condition_audio_elements + elements >
                    SIZE_MAX / sizeof(*condition_audio_rows)) {
                h3_audio_latent_free(&latent);
                h3_set_error(ctx, "reference audio row count overflows");
                goto cleanup;
            }
            float *grown = realloc(
                condition_audio_rows,
                (condition_audio_elements + elements) * sizeof(*grown));
            if (!grown) {
                h3_audio_latent_free(&latent);
                h3_set_error(ctx,
                    "out of memory packing reference audio conditions");
                goto cleanup;
            }
            condition_audio_rows = grown;
            float *rows = condition_audio_rows + condition_audio_elements;
            for (int stereo = 0; stereo < 2; stereo++)
                for (int time = 0; time < latent.length; time++)
                    for (int channel = 0; channel < 32; channel++) {
                        size_t source = ((size_t)channel * 2 +
                                         (size_t)stereo) * latent.length +
                                        (size_t)time;
                        size_t destination = ((size_t)stereo * latent.length +
                                              (size_t)time) * 32 +
                                             (size_t)channel;
                        rows[destination] = latent.values[source];
                    }
            condition_audio_elements += elements;
            total_audio_samples += (size_t)samples;
            layout_references[index].audio_t = latent.length;
            presentations[index].has_audio = 1;
            h3_audio_latent_free(&latent);
            if (progress.cancelled) goto cleanup;
        }
    } else {
        if (params->first_frame) {
            keyframes[keyframe_count++] = 0;
            /* MiniMaxH3ImageToVideo resizes the first frame with crop="disabled",
             * i.e. a plain Lanczos stretch to the generation canvas. Only the
             * last frame uses aspect-preserving cover crop. */
            if (!h3_ffmpeg_read_image_f32(
                    params->first_frame, render_width, render_height,
                    H3_IMAGE_FIT_STRETCH, &condition_pixels[visual_count],
                    detail, sizeof(detail))) {
                h3_set_error(ctx, "%s", detail);
                goto cleanup;
            }
            condition_widths[visual_count] = render_width;
            condition_heights[visual_count] = render_height;
            condition_frames[visual_count] = 1;
            visual_count++;
        }
        if (params->last_frame) {
            keyframes[keyframe_count++] = temporal.frame_count - 1;
            if (!h3_ffmpeg_read_image_f32(
                    params->last_frame, render_width, render_height,
                    H3_IMAGE_FIT_COVER, &condition_pixels[visual_count],
                    detail, sizeof(detail))) {
                h3_set_error(ctx, "%s", detail);
                goto cleanup;
            }
            condition_widths[visual_count] = render_width;
            condition_heights[visual_count] = render_height;
            condition_frames[visual_count] = 1;
            visual_count++;
        }
        vision_output_count = visual_count;
    }
    if (vision_output_count) {
        vision_outputs = calloc(vision_output_count, sizeof(*vision_outputs));
        if (!vision_outputs) {
            h3_set_error(ctx, "out of memory allocating Qwen vision outputs");
            goto cleanup;
        }
    }

    /* Disk cache for the text embedding: a hit replays the BF16 rows and
     * skips tokenization, the Qwen vision pass, and the 50-layer decoder.
     * The conditioning rows below are still rebuilt every request: they feed
     * the DiT directly and are seeded per request. */
    char *text_cache_key = h3_text_cache_key(
        ctx, prompt, tokenizer_path, ref2va, render_width, render_height,
        params->first_frame, params->last_frame, params->references,
        params->reference_count, params->reference_image_size);
    int text_cached = text_cache_key &&
        h3_text_cache_load(ctx, text_cache_key, &text);
    if (text_cached)
        fprintf(stderr, "h3: text embedding cache hit (%zu tokens, key %.*s)\n",
                text.tokens, 8, text_cache_key);

    if (visual_count) {
        for (size_t image = 0; image < visual_count; image++) {
            int image_latent_w, image_latent_h;
            h3_latent_canvas(condition_widths[image], condition_heights[image],
                             &image_latent_w, &image_latent_h);
            int image_latent_t = h3_video_encoder_latent_t(
                condition_frames[image]);
            size_t rows = (size_t)image_latent_t *
                          (size_t)image_latent_h * (size_t)image_latent_w / 4;
            if (rows > SIZE_MAX / 96 ||
                condition_video_elements > SIZE_MAX - rows * 96) {
                h3_set_error(ctx, "condition row count overflows");
                goto cleanup;
            }
            condition_video_elements += rows * 96;
        }
        if (condition_video_elements > SIZE_MAX /
                                       sizeof(*condition_video_rows)) {
            h3_set_error(ctx, "condition storage size overflows");
            goto cleanup;
        }
        condition_video_rows = malloc(condition_video_elements *
                                      sizeof(*condition_video_rows));
        if (!condition_video_rows) {
            h3_set_error(ctx, "out of memory allocating visual condition rows");
            goto cleanup;
        }
        size_t condition_offset = 0;
        for (size_t image = 0; image < visual_count; image++) {
            int image_latent_w, image_latent_h;
            h3_latent_canvas(condition_widths[image], condition_heights[image],
                             &image_latent_w, &image_latent_h);
            int image_latent_t = h3_video_encoder_latent_t(
                condition_frames[image]);
            size_t row_elements = (size_t)image_latent_t *
                                  (size_t)image_latent_h *
                                  (size_t)image_latent_w / 4 * 96;
            h3_video_latent latent;
            memset(&latent, 0, sizeof(latent));
            if (!h3_video_vae_encode(
                    vae_path, "h3_shaders.metal", condition_pixels[image],
                    condition_frames[image], condition_heights[image],
                    condition_widths[image],
                    h3_video_encoder_progress_bridge, &progress,
                    &latent, detail, sizeof(detail))) {
                h3_video_latent_free(&latent);
                h3_set_error(ctx, "%s", detail);
                goto cleanup;
            }
            if (latent.time != image_latent_t ||
                latent.height != image_latent_h ||
                latent.width != image_latent_w) {
                h3_video_latent_free(&latent);
                h3_set_error(ctx,
                    "visual condition VAE produced unexpected latent geometry");
                goto cleanup;
            }
            float *rows = condition_video_rows + condition_offset;
            if (!h3_dit_patchify_video(
                    latent.values, 24, image_latent_t,
                    image_latent_h, image_latent_w,
                    rows, row_elements)) {
                h3_video_latent_free(&latent);
                h3_set_error(ctx, "cannot patchify visual condition latent");
                goto cleanup;
            }
            h3_video_latent_free(&latent);
            condition_offset += row_elements;
            if (progress.cancelled) goto cleanup;
        }
        if (condition_offset != condition_video_elements) {
            h3_set_error(ctx, "visual condition packing size mismatch");
            goto cleanup;
        }
        if (text_cached) goto text_encode_done;
        size_t vision_cursor = 0;
        for (size_t image = 0; image < visual_count; image++) {
            size_t reference_index = visual_reference_indices[image];
            if (!ref2va ||
                params->references[reference_index].kind == H3_REFERENCE_IMAGE) {
                if (!h3_vision_encode_bf16(
                        text_path, "h3_shaders.metal", condition_pixels[image],
                        1, condition_heights[image], condition_widths[image],
                        h3_vision_progress_bridge, &progress,
                        &vision_outputs[vision_cursor], detail, sizeof(detail))) {
                    h3_set_error(ctx, "%s", detail);
                    goto cleanup;
                }
                if (ref2va)
                    presentations[reference_index].vision =
                        &vision_outputs[vision_cursor];
                vision_cursor++;
            } else {
                size_t blocks = presentations[reference_index].vision_count;
                presentations[reference_index].vision =
                    &vision_outputs[vision_cursor];
                size_t samples = ((size_t)condition_frames[image] + 11) / 12;
                for (size_t block = 0; block < blocks; block++) {
                    size_t first_sample = 2 * block;
                    size_t second_sample = first_sample + 1 < samples ?
                                           first_sample + 1 : first_sample;
                    int first = (int)(first_sample * 12);
                    int second = (int)(second_sample * 12);
                    float *pair = h3_extract_vision_pair(
                        condition_pixels[image], condition_frames[image],
                        condition_heights[image], condition_widths[image],
                        first, second);
                    if (!pair) {
                        h3_set_error(ctx,
                            "out of memory extracting Qwen video pair");
                        goto cleanup;
                    }
                    int ok = h3_vision_encode_bf16(
                        text_path, "h3_shaders.metal", pair, 2,
                        condition_heights[image], condition_widths[image],
                        h3_vision_progress_bridge, &progress,
                        &vision_outputs[vision_cursor], detail, sizeof(detail));
                    free(pair);
                    if (!ok) {
                        h3_set_error(ctx, "%s", detail);
                        goto cleanup;
                    }
                    vision_cursor++;
                    if (progress.cancelled) goto cleanup;
                }
            }
            free(condition_pixels[image]);
            condition_pixels[image] = NULL;
            if (progress.cancelled) goto cleanup;
        }
        if (vision_cursor != vision_output_count) {
            h3_set_error(ctx, "Qwen reference vision count mismatch");
            goto cleanup;
        }
        h3_progress_emit(&progress, "text encoder", 0, 50);
        int text_ok = ref2va ? h3_multimodal_encode_ref2va_bf16(
                tokenizer, text_path, "h3_shaders.metal", prompt,
                presentations, params->reference_count,
                h3_text_progress_bridge, &progress, &text,
                detail, sizeof(detail)) :
            h3_multimodal_encode_fl2va_bf16(
                tokenizer, text_path, "h3_shaders.metal", prompt,
                vision_outputs, visual_count,
                h3_text_progress_bridge, &progress, &text,
                detail, sizeof(detail));
        if (!text_ok) {
            h3_set_error(ctx, "%s", detail);
            goto cleanup;
        }
        for (size_t image = 0; image < vision_output_count; image++)
            h3_vision_output_free(&vision_outputs[image]);
        if (text_cache_key &&
            !h3_text_cache_store(ctx, text_cache_key, &text))
            fprintf(stderr, "h3: warning: could not store the text cache "
                            "entry\n");
        else if (text_cache_key)
            fprintf(stderr, "h3: text embedding cached (%zu tokens)\n",
                    text.tokens);
    } else {
        if (text_cached) goto text_encode_done;
        if (!h3_tokenizer_encode(tokenizer, prompt, 1, &ids, &token_count,
                                 detail, sizeof(detail))) {
            h3_set_error(ctx, "%s", detail);
            goto cleanup;
        }
        h3_progress_emit(&progress, "text encoder", 0, 50);
        if (!h3_text_encode_bf16(
                text_path, "h3_shaders.metal", ids, token_count,
                h3_text_progress_bridge, &progress, &text,
                detail, sizeof(detail))) {
            h3_set_error(ctx, "%s", detail);
            goto cleanup;
        }
        if (text_cache_key &&
            !h3_text_cache_store(ctx, text_cache_key, &text))
            fprintf(stderr, "h3: warning: could not store the text cache "
                            "entry\n");
        else if (text_cache_key)
            fprintf(stderr, "h3: text embedding cached (%zu tokens)\n",
                    text.tokens);
    }
text_encode_done:
    free(text_cache_key);
    conditioned = visual_count != 0 || condition_audio_elements != 0;
    if (ctx->cache_enabled) {
        if (!h3_conditioning_cache_store(
                ctx, conditioning_key, &text,
                condition_video_rows, condition_video_elements,
                condition_audio_rows, condition_audio_elements,
                layout_references, ref2va ? params->reference_count : 0,
                conditioned))
            fprintf(stderr, "h3: warning: could not retain conditioning cache\n");
        else
            fprintf(stderr, "h3: conditioning cache miss; stored exact BF16\n");
    }
    }
    h3_vram_mark(&vram, "text encoder");
    if (conditioned && !h3_augment_conditions(
            params, ref2va, render_width, render_height, layout_references,
            condition_video_rows, condition_video_elements,
            condition_audio_rows, condition_audio_elements)) {
        h3_set_error(ctx, "cannot apply seeded condition augmentation");
        goto cleanup;
    }
    if (progress.cancelled) goto cleanup;

    h3_layout_spec spec = {(int)text.tokens, temporal.video_t, latent_h,
                           latent_w, temporal.audio_t, temporal.frame_count,
                           keyframes, keyframe_count,
                           layout_references,
                           ref2va ? params->reference_count : 0};
    if (!h3_layout_build(&spec, &layout, detail, sizeof(detail))) {
        h3_set_error(ctx, "%s", detail);
        goto cleanup;
    }
    h3_sigma_schedule sigmas;
    if (params->pdd8) {
        /* The distilled release defines its own fixed 8-step grid. */
        if (!h3_pdd_schedule_build(&sigmas)) {
            h3_set_error(ctx, "cannot construct the PDD 8-step sigma schedule");
            goto cleanup;
        }
    } else if (hyperflow) {
        if (!h3_hyperflow_schedule(&probe, params->steps, &sigmas)) {
            h3_set_error(ctx, "cannot construct the HyperFlow %d-step sigma "
                         "schedule", params->steps);
            goto cleanup;
        }
    } else if (!h3_serving_schedule_build(params->steps, &sigmas)) {
        h3_set_error(ctx, "cannot construct the requested sigma schedule");
        goto cleanup;
    }
    float spatial_rope_scale = !params->use_reference_rope &&
        render_width == 256 && render_height == 256 ? 0.5f : 1.0f;
    /* Weight-structural reuse. The same checkpoint, LoRA, sigma grid, block
     * count, and kernel class mean the mapped weights serve this request: an
     * identical request only resets the sampler, and anything else rebinds
     * the layout-derived state in place -- the text refinement instead of a
     * 19 GiB weight reload. The prompt and the layout are deliberately not
     * part of this decision. */
    if (ctx->dit && ctx->dit_weight_key && dit_weight_key &&
        !strcmp(ctx->dit_weight_key, dit_weight_key)) {
        if (ctx->dit_key && !strcmp(ctx->dit_key, prepared_key)) {
            dit = ctx->dit;
            dit_is_cached = 1;
            if (!h3_dit_reset_run(
                    dit, condition_video_rows, condition_video_elements,
                    condition_audio_rows, condition_audio_elements,
                    detail, sizeof(detail))) {
                h3_set_error(ctx, "%s", detail);
                goto cleanup;
            }
            fprintf(stderr, "h3: prepared DiT cache hit (identical request)\n");
        } else {
            int rebound = h3_dit_rebind(
                ctx->dit, &text, &layout, &sigmas,
                condition_video_rows, condition_video_elements,
                condition_audio_rows, condition_audio_elements,
                (unsigned)params->dit_layers, (unsigned)params->core_reuse,
                params->token_reduction, spatial_rope_scale,
                h3_dit_progress_bridge, &progress, detail, sizeof(detail));
            if (rebound) {
                dit = ctx->dit;
                dit_is_cached = 1;
                free(ctx->dit_key);
                ctx->dit_key = strdup(prepared_key);
                fprintf(stderr,
                        "h3: DiT weights reused for a new request; the layout "
                        "was rebound without reloading\n");
            } else {
                fprintf(stderr,
                        "h3: warning: DiT rebind refused (%s); reloading the "
                        "weights\n", detail);
                h3_dit_free(ctx->dit);
                ctx->dit = NULL;
                free(ctx->dit_key);
                ctx->dit_key = NULL;
                free(ctx->dit_weight_key);
                ctx->dit_weight_key = NULL;
            }
        }
    }
    if (!dit) {
        if (conditioned) {
            dit = h3_dit_load_conditioned(
                dit_path, "h3_shaders.metal", &text, &layout, &sigmas,
                (unsigned)params->dit_layers, (unsigned)params->core_reuse,
                params->token_reduction,
                params->ssd_streaming,
                spatial_rope_scale,
                params->use_slower_bf16_mlp,
                params->use_slower_bf16_qkv,
                params->use_slower_bf16_attention_output,
                params->use_slower_row_major_attention_output,
                params->use_slower_unfused_int8_inputs,
                params->use_slower_unfused_qkv_rope,
                params->use_slower_scalar_qkv_rms,
                params->use_slower_uncached_int8_scales,
                params->use_slower_dynamic_fc1_k,
                params->use_slower_grouped_quantizer,
                params->use_int8_row_fc2,
                condition_video_rows, condition_video_elements,
                condition_audio_rows, condition_audio_elements,
                h3_dit_progress_bridge, &progress, detail, sizeof(detail));
        } else {
            dit = h3_dit_load_t2va(
                dit_path, "h3_shaders.metal", &text, &layout, &sigmas,
                (unsigned)params->dit_layers, (unsigned)params->core_reuse,
                params->token_reduction,
                params->ssd_streaming,
                spatial_rope_scale,
                params->use_slower_bf16_mlp,
                params->use_slower_bf16_qkv,
                params->use_slower_bf16_attention_output,
                params->use_slower_row_major_attention_output,
                params->use_slower_unfused_int8_inputs,
                params->use_slower_unfused_qkv_rope,
                params->use_slower_scalar_qkv_rms,
                params->use_slower_uncached_int8_scales,
                params->use_slower_dynamic_fc1_k,
                params->use_slower_grouped_quantizer,
                params->use_int8_row_fc2,
                h3_dit_progress_bridge, &progress, detail, sizeof(detail));
        }
    }
    if (!dit) {
        h3_set_error(ctx, "%s", detail);
        goto cleanup;
    }
    if (params->pdd8 && !h3_dit_enable_pdd_heads(dit, detail, sizeof(detail))) {
        h3_set_error(ctx, "%s", detail);
        goto cleanup;
    }
    /* Every fresh weight read counts; a rebind or an identical reuse does
     * not. The resident service reports this as dit_loads. */
    if (!dit_is_cached) ctx->dit_loads++;
    if ((ctx->cache_enabled || keep_dit) && !dit_is_cached) {
        char *key_copy = strdup(prepared_key);
        char *weight_copy = dit_weight_key ? strdup(dit_weight_key) : NULL;
        if (!key_copy || !weight_copy) {
            fprintf(stderr, "h3: warning: could not retain prepared DiT keys\n");
            free(key_copy);
            free(weight_copy);
        } else {
            ctx->dit = dit;
            free(ctx->dit_key);
            ctx->dit_key = key_copy;
            free(ctx->dit_weight_key);
            ctx->dit_weight_key = weight_copy;
            dit_is_cached = 1;
            fprintf(stderr, keep_dit && !ctx->cache_enabled ?
                "h3: keep-dit: denoiser retained, the next request decodes "
                "without reloading it\n" :
                "h3: prepared DiT cache miss; model retained\n");
        }
    }
    h3_text_embedding_free(&text);
    free(condition_video_rows);
    condition_video_rows = NULL;
    free(condition_audio_rows);
    condition_audio_rows = NULL;
    h3_vram_mark(&vram, "dit loaded");
    if (progress.cancelled) goto cleanup;
    if (params->preview_denoise) {
        h3_progress_emit(&progress, "preview VAE load", 0, 36);
        preview_decoder = h3_acquire_video_decoder(
            ctx, decoder_key, vae_path, latent_h, latent_w,
            h3_preview_vae_progress_bridge, &progress,
            &decoder_is_cached, detail, sizeof(detail));
        if (preview_decoder && ctx->video_decoder == preview_decoder)
            h3_progress_emit(&progress, "preview VAE load", 36, 36);
        if (!preview_decoder) {
            h3_set_error(ctx, "%s", detail);
            goto cleanup;
        }
        live_preview.progress = &progress;
        live_preview.decoder = preview_decoder;
        live_preview.latent_t = temporal.video_t;
        live_preview.latent_h = latent_h;
        live_preview.latent_w = latent_w;
        live_preview.output_frames = temporal.frame_count;
        live_preview.output_width = params->width;
        live_preview.output_height = params->height;
        if (progress.cancelled) goto cleanup;
    }
    if (!preview_decoder)
        vae_prefetch_started = h3_prefetch_start(&vae_prefetch, vae_path);
    size_t video_count = h3_dit_video_elements(dit);
    size_t audio_count = h3_dit_audio_elements(dit);
    video = malloc(video_count * sizeof(*video));
    audio = malloc(audio_count * sizeof(*audio));
    if (!video || !audio) {
        h3_set_error(ctx, "out of memory allocating joint H3 noise");
        goto cleanup;
    }
    /* ComfyUI's prepare_noise() seeds one CPU generator and fills the nested
     * latent's video tensor first, then its audio tensor, from that same
     * stream. Seeding two independent generators would change composition. */
    h3_rng noise_rng;
    h3_rng_seed(&noise_rng, params->seed);
    h3_rng_fill_normal(&noise_rng, video, video_count);
    h3_rng_fill_normal(&noise_rng, audio, audio_count);
    if (!h3_dit_denoise_euler_preview(
            dit, video, audio, params->denoise_reuse,
            h3_dit_progress_bridge, &progress,
            preview_decoder ? h3_deliver_denoise_preview : NULL,
            preview_decoder ? &live_preview : NULL,
            detail, sizeof(detail))) {
        if (!live_preview.failed) h3_set_error(ctx, "%s", detail);
        if (dit_is_cached) {
            ctx->dit = NULL;
            free(ctx->dit_key);
            ctx->dit_key = NULL;
            dit_is_cached = 0;
        }
        goto cleanup;
    }
    h3_vram_mark(&vram, "denoise");
    /* Decode-time ownership, spelled out because the two paths peak
     * differently:
     *   release (default, one-shot): free the denoiser first. The stream
     *     allocator keeps the pages (its ReleaseThreshold is the whole card),
     *     so nvidia-smi barely moves -- 332 MiB here -- but the video VAE is
     *     served those blocks instead of asking the driver for 9.5 GiB more.
     *   resident (keep_dit / H3_KEEP_DIT): the DiT stays mapped for the next
     *     request and the VAEs are paid for on top of it: measured 24,070 MiB
     *     of 24,564 MiB, i.e. the whole 24 GiB card and no headroom at all.
     * A retained DiT is owned by ctx and never freed here. */
    if (dit_is_cached || keep_dit) {
        fprintf(stderr,
                "h3: decode: keeping the DiT resident (keep-dit); the VAEs "
                "will be decoded on top of it\n");
        h3_vram_mark(&vram, "decode (dit resident)");
    } else {
        h3_dit_free(dit);
        fprintf(stderr,
                "h3: decode: released the DiT first; the VAEs decode alone\n");
        h3_vram_mark(&vram, "decode (dit released)");
    }
    dit = NULL;
    if (progress.cancelled) goto cleanup;
    h3_prefetch_join(vae_prefetch, vae_prefetch_started);
    vae_prefetch_started = 0;
    h3_progress_emit(&progress, "audio VAE", 0, 7);
    if (!h3_audio_vae_decode(audio_vae_path, "h3_shaders.metal", audio,
                             temporal.audio_t, h3_audio_vae_progress_bridge,
                             &progress, &waveform, detail, sizeof(detail))) {
        h3_set_error(ctx, "%s", detail);
        goto cleanup;
    }
    free(audio);
    audio = NULL;
    h3_vram_mark(&vram, "audio vae");
    if (progress.cancelled) goto cleanup;
    if (!preview_decoder && ctx->cache_enabled) {
        preview_decoder = h3_acquire_video_decoder(
            ctx, decoder_key, vae_path, latent_h, latent_w,
            h3_vae_progress_bridge, &progress,
            &decoder_is_cached, detail, sizeof(detail));
        if (!preview_decoder) {
            h3_set_error(ctx, "%s", detail);
            goto cleanup;
        }
    }
    int video_ok = preview_decoder ?
        h3_video_vae_decoder_decode(
            preview_decoder, video, temporal.video_t, &frames,
            h3_vae_decode_progress_bridge, &progress,
            detail, sizeof(detail)) :
        h3_video_vae_decode(
            vae_path, "h3_shaders.metal", video,
            temporal.video_t, latent_h, latent_w,
            h3_vae_progress_bridge, &progress, &frames,
            detail, sizeof(detail));
    if (!video_ok) {
        h3_set_error(ctx, "%s", detail);
        goto cleanup;
    }
    free(video);
    video = NULL;
    h3_vram_mark(&vram, "video vae");
    if (progress.cancelled) goto cleanup;
    size_t rgb_count = (size_t)frames.frames * (size_t)frames.height *
                       (size_t)frames.width * 3;
    rgb8 = h3_rgb_f32_to_u8(frames.rgb, rgb_count);
    if (!rgb8) {
        h3_set_error(ctx, "out of memory converting generated RGB frames");
        goto cleanup;
    }
    int output_width = frames.width;
    int output_height = frames.height;
    if (output_width != params->width || output_height != params->height) {
        uint8_t *resized = NULL;
        if (!h3_resize_rgb24_high_quality(
                rgb8, frames.frames, output_width, output_height,
                params->width, params->height, &resized)) {
            h3_set_error(ctx, "cannot resize generated RGB frames");
            goto cleanup;
        }
        free(rgb8);
        rgb8 = resized;
        output_width = params->width;
        output_height = params->height;
    }
    if (params->on_frame) {
        size_t frame_bytes = (size_t)output_width * (size_t)output_height * 3;
        for (int index = 0; index < frames.frames; index++) {
            h3_frame frame = {output_width, output_height, output_width * 3,
                              rgb8 + (size_t)index * frame_bytes,
                              index, frames.frames, -1, 0};
            if (params->on_frame(&frame, params->callback_opaque)) {
                h3_set_error(ctx, "generation cancelled while delivering frame %d",
                             index);
                goto cleanup;
            }
        }
    }
    if (params->output_path && *params->output_path) {
        h3_progress_emit(&progress, "FFmpeg", 0, frames.frames);
        if (!h3_ffmpeg_write_av_rgb24_f32(
                params->output_path, rgb8, frames.frames, output_width,
                output_height, H3_FPS, waveform.pcm, waveform.samples,
                waveform.channels, waveform.sample_rate,
                detail, sizeof(detail))) {
            h3_set_error(ctx, "%s", detail);
            goto cleanup;
        }
        h3_progress_emit(&progress, "FFmpeg", frames.frames, frames.frames);
    }
    result = calloc(1, sizeof(*result));
    if (!result) {
        h3_set_error(ctx, "out of memory creating generation result");
        goto cleanup;
    }
    result->width = output_width;
    result->height = output_height;
    result->frames = frames.frames;
    result->fps = H3_FPS;
    result->sample_rate = waveform.sample_rate;
    result->seed = params->seed;

cleanup:
    /* Also printed on failure: a run that dies inside an allocation is exactly
     * the one whose peak matters. */
    if (vram.known)
        h3_vram_mark(&vram, result ? "peak" : "peak (failed)");
    h3_prefetch_join(vae_prefetch, vae_prefetch_started);
    free(conditioning_key);
    free(prepared_key);
    free(dit_weight_key);
    free(decoder_key);
    free(tokenizer_path); free(text_path); free(dit_path); free(vae_path);
    free(audio_vae_path);
    h3_tokenizer_free(tokenizer);
    h3_tokenizer_ids_free(ids);
    for (size_t image = 0; image < visual_capacity; image++) {
        if (condition_pixels) free(condition_pixels[image]);
    }
    for (size_t image = 0; image < vision_output_count; image++)
        if (vision_outputs) h3_vision_output_free(&vision_outputs[image]);
    for (size_t index = 0; index < params->reference_count; index++)
        if (presentation_timestamps) free(presentation_timestamps[index]);
    free(condition_pixels);
    free(condition_widths);
    free(condition_heights);
    free(condition_frames);
    free(visual_reference_indices);
    free(reference_visual_indices);
    free(vision_outputs);
    free(presentations);
    free(presentation_timestamps);
    free(layout_references);
    free(condition_video_rows);
    free(condition_audio_rows);
    h3_text_embedding_free(&text);
    h3_layout_free(&layout);
    if (!dit_is_cached) h3_dit_free(dit);
    if (!decoder_is_cached) h3_video_vae_decoder_free(preview_decoder);
    h3_env_guard_restore(&lora_guard);
    h3_env_guard_restore(&fbc_guard);
    h3_env_guard_restore(&sol_attn_guard);
    if (!keep_dit) h3_gpu_pool_trim(0);
    free(video); free(audio); free(rgb8);
    h3_video_frames_free(&frames);
    h3_audio_waveform_free(&waveform);
    return result;
}

void h3_result_free(h3_result *result) {
    free(result);
}
