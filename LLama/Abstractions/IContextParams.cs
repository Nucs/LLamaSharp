using System;
using System.Text;
using LLama.Native;

namespace LLama.Abstractions;

/// <summary>
/// The parameters for initializing a LLama context from a model.
/// </summary>
public interface IContextParams
{
    /// <summary>
    /// Model context size (n_ctx)
    /// </summary>
    uint? ContextSize { get; }

    /// <summary>
    /// The type of context
    /// </summary>
    LLamaContextType ContextType { get; }

    /// <summary>
    /// maximum batch size that can be submitted at once (must be >=32 to use BLAS) (n_batch)
    /// </summary>
    uint BatchSize { get; }

    /// <summary>
    /// Physical batch size
    /// </summary>
    uint UBatchSize { get; }

    /// <summary>
    /// Maximum simultaneous sequences. Sequence IDs must be less than this value, including with a unified KV cache.
    /// </summary>
    uint SeqMax { get; }

    /// <summary>
    /// The number of recurrent-state snapshots per seq for rollback
    /// </summary>
    uint RecurrentRollbackSnapshots { get; }

    /// <summary>
    /// Maximum number of tokens in one batch which can have logits or embeddings (null = <see cref="BatchSize"/>) (n_outputs_max)
    /// </summary>
    /// <remarks>
    /// The memory for this is reserved when the context is created, and it is most of the compute buffer: with 128k tokens in the
    /// vocabulary and a batch size of 512 it makes every context 200MB larger, which is VRAM if the model is on the GPU. Generating text
    /// only takes one output per sequence, so set this to <see cref="SeqMax"/> to save the memory. With a GPU that also makes the first
    /// response of every context faster, by about 60ms on a desktop GPU.
    /// <br />
    /// Leave it unset if a batch can ask for the logits of a whole prompt, or if <see cref="Embeddings"/> is set (every token is an
    /// output then). Decoding a batch with too many outputs throws an exception. Lower values than <see cref="SeqMax"/> have the same
    /// effect as <see cref="SeqMax"/>.
    /// </remarks>
    uint? OutputsMax { get; }

    /// <summary>
    /// If true, extract embeddings (together with logits).
    /// </summary>
    bool Embeddings { get; }

    /// <summary>
    /// RoPE base frequency (null to fetch from the model)
    /// </summary>
    float? RopeFrequencyBase { get; }

    /// <summary>
    /// RoPE frequency scaling factor (null to fetch from the model)
    /// </summary>
    float? RopeFrequencyScale { get; }

    /// <summary>
    /// The encoding to use for models
    /// </summary>
    Encoding Encoding { get; }

    /// <summary>
    /// Number of CPU threads for evaluating single tokens, that is for generating the response of one conversation (null = half of the logical
    /// processors) (n_threads)
    /// </summary>
    /// <remarks>
    /// The best value depends on the model and on what else is running. If nothing else is, one thread per physical core can be up to 1.2x
    /// faster than the default with models of 1B parameters and more. On a busy computer it is slower, because all threads have to wait
    /// whenever another program interrupts one of them. Irrelevant if all layers are on a GPU.
    /// </remarks>
    int? Threads { get; }

    /// <summary>
    /// Number of CPU threads for evaluating several tokens at once: prompts, embeddings, and conversations which share a batch (null = half of
    /// the logical processors) (n_threads_batch)
    /// </summary>
    /// <remarks>
    /// This decides how long it takes until the first token of a response. The default leaves room for other programs. If they do not need it,
    /// one thread per physical core is 1.1x to 1.3x faster on processors which also have efficiency cores, and up to 1.5x on those without
    /// hyper-threading. If they do, the same number can be several times slower than the default. Irrelevant if all layers are on a GPU.
    /// </remarks>
    int? BatchThreads { get; }

    /// <summary>
    /// YaRN extrapolation mix factor (null = from model)
    /// </summary>
    float? YarnExtrapolationFactor { get; }

    /// <summary>
    /// YaRN magnitude scaling factor (null = from model)
    /// </summary>
    float? YarnAttentionFactor { get; }

    /// <summary>
    /// YaRN low correction dim (null = from model)
    /// </summary>
    float? YarnBetaFast { get; }

    /// <summary>
    /// YaRN high correction dim (null = from model)
    /// </summary>
    float? YarnBetaSlow { get; }

    /// <summary>
    /// YaRN original context length (null = from model)
    /// </summary>
    uint? YarnOriginalContext { get; }

    /// <summary>
    /// YaRN scaling method to use.
    /// </summary>
    RopeScalingType? YarnScalingType { get; }

    /// <summary>
    /// Override the type of the K cache
    /// </summary>
    GGMLType? TypeK { get; }

    /// <summary>
    /// Override the type of the V cache
    /// </summary>
    GGMLType? TypeV { get; }

    /// <summary>
    /// Gets the device cache size in bytes for experts kept in host memory, 0 = disabled.
    /// </summary>
    nuint MoeCacheSize { get; }

    /// <summary>
    /// Gets the share of the MoE cache misses computed on the CPU instead of uploaded, 0 = all uploaded. <b>EXPERIMENTAL</b>
    /// </summary>
    float MoeCacheCpuShare { get; }

    /// <summary>
    /// Whether to disable offloading the KQV cache to the GPU
    /// </summary>
    bool NoKqvOffload { get; }

    /// <summary>
    /// Whether to use flash attention
    /// </summary>
    bool? FlashAttention { get; }

    /// <summary>
    /// How to pool (sum) embedding results by sequence id (ignored if no pooling layer)
    /// </summary>
    LLamaPoolingType PoolingType { get; }

    /// <summary>
    /// Attention type to use for embeddings
    /// </summary>
    LLamaAttentionType AttentionType { get; }

    /// <summary>
    /// Offload host tensor operations to device
    /// </summary>
    bool? OpOffload { get; }

    /// <summary>
    /// use a unified buffer across the input sequences when computing the attention.
    /// try to disable when n_seq_max > 1 for improved performance when the sequences do not share a large prefix
    /// <br />
    /// ref: <a href="https://github.com/ggml-org/llama.cpp/pull/14363">https://github.com/ggml-org/llama.cpp/pull/14363</a>
    /// </summary>
    bool? KVUnified { get; }

    /// <summary>
    /// Use full-size SWA cache (https://github.com/ggml-org/llama.cpp/pull/13194#issuecomment-2868343055)
    /// </summary>
    /// <remarks>Setting to false when n_seq_max > 1 can cause bad performance in some cases
    ///       ref: https://github.com/ggml-org/llama.cpp/pull/13845#issuecomment-2924800573
    /// </remarks>
    bool? SwaFull { get; }
}
