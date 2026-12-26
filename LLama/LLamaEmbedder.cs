using System;
using System.Collections.Generic;
using System.Threading;
using System.Threading.Tasks;
using LLama.Abstractions;
using LLama.Exceptions;
using LLama.Extensions;
using LLama.Native;
using Microsoft.Extensions.Logging;

namespace LLama;

/// <summary>
/// Generate high dimensional embedding vectors from text
/// </summary>
public sealed partial class LLamaEmbedder
    : IDisposable
{
    /// <summary>
    /// Dimension of embedding vectors
    /// </summary>
    public int EmbeddingSize { get; private set; }

    /// <summary>
    /// LLama Context. When <c>keepContextAlive</c> is <c>false</c>, this context is disposed between calls to reduce memory usage.
    /// </summary>
    public LLamaContext Context { get; private set; }

    private readonly LLamaWeights _weights;
    private readonly IContextParams _params;
    private readonly ILogger? _logger;
    private readonly LLamaPoolingType _poolingType;
    private readonly bool _keepContextAlive;
    private readonly SemaphoreSlim _semaphore = new(1, 1);
    private int _disposed;

    /// <summary>
    /// Create a new embedder, using the given LLamaWeights.
    /// The underlying <see cref="LLamaContext"/> is disposed between calls to reduce memory usage.
    /// </summary>
    /// <param name="weights"></param>
    /// <param name="params"></param>
    /// <param name="logger"></param>
    public LLamaEmbedder(LLamaWeights weights, IContextParams @params, ILogger? logger = null)
        : this(weights, @params, keepContextAlive: false, logger)
    {
    }

    /// <summary>
    /// Create a new embedder, using the given LLamaWeights
    /// </summary>
    /// <param name="weights">The model to use, it has to stay loaded for as long as this embedder is used.</param>
    /// <param name="params">The parameters of the context. The batch size has to be equal to the ubatch size, and embeddings are always enabled.</param>
    /// <param name="keepContextAlive">
    /// If <c>true</c>, keeps the underlying <see cref="LLamaContext"/> allocated for the lifetime of this embedder to avoid
    /// context re-creation overhead across calls. If <c>false</c>, disposes the context between calls to reduce memory usage.
    /// </param>
    /// <param name="logger">Logger for the context.</param>
    /// <exception cref="ArgumentNullException">Thrown if there are no weights or parameters.</exception>
    /// <exception cref="ArgumentException">Thrown if the batch size is not equal to the ubatch size.</exception>
    /// <exception cref="NotSupportedException">Thrown if the model has both an encoder and a decoder.</exception>
    /// <exception cref="ObjectDisposedException">Thrown if the weights have been disposed.</exception>
    /// <exception cref="RuntimeError">Thrown if the context cannot be created.</exception>
    public LLamaEmbedder(LLamaWeights weights, IContextParams @params, bool keepContextAlive, ILogger? logger = null)
    {
        if (weights is null)
            throw new ArgumentNullException(nameof(weights));
        if (@params is null)
            throw new ArgumentNullException(nameof(@params));
        if (@params.UBatchSize != @params.BatchSize)
            throw new ArgumentException("For non-causal models, batch size must be equal to ubatch size", nameof(@params));
        if (weights.NativeHandle is { HasEncoder: true, HasDecoder: true })
            throw new NotSupportedException("Computing embeddings in encoder-decoder models is not supported");

        _weights = weights;
        _params = @params;
        _logger = logger;
        _keepContextAlive = keepContextAlive;

        Context = CreateContext();
        try
        {
            Context.NativeHandle.SetEmbeddings(true);
            EmbeddingSize = Context.EmbeddingSize;
            _poolingType = Context.NativeHandle.PoolingType;
        }
        catch
        {
            Context.Dispose();
            throw;
        }

        if (!_keepContextAlive)
            Context.Dispose();
    }

    /// <inheritdoc />
    public void Dispose()
    {
        if (Interlocked.Exchange(ref _disposed, 1) != 0)
            return;

        _semaphore.Wait();
        try
        {
            Context.Dispose();
        }
        finally
        {
            _semaphore.Release();
        }
    }

    /// <summary>
    /// Get high dimensional embedding vectors for the given text. Depending on the pooling type used when constructing
    /// this <see cref="LLamaEmbedder"/> this may return an embedding vector per token, or one single embedding vector for the entire string.
    /// </summary>
    /// <remarks>Embedding vectors are Euclidean (L2) normalized.</remarks>
    /// <param name="input"></param>
    /// <param name="cancellationToken"></param>
    /// <returns></returns>
    /// <exception cref="ArgumentNullException"></exception>
    /// <exception cref="ArgumentException"></exception>
    /// <exception cref="RuntimeError"></exception>
    /// <exception cref="NotSupportedException"></exception>
    /// <exception cref="ObjectDisposedException"></exception>
    public async Task<IReadOnlyList<float[]>> GetEmbeddings(string input, CancellationToken cancellationToken = default) =>
        (await GetEmbeddingsWithTokenCount(input, cancellationToken).ConfigureAwait(false)).Embeddings;

    /// <summary>
    /// Get high dimensional embedding vectors and the tokenized input length for the given text. Depending on the pooling type used when
    /// constructing this <see cref="LLamaEmbedder"/> this may return an embedding vector per token, or one single embedding vector for the entire string.
    /// </summary>
    /// <remarks>Embedding vectors are Euclidean (L2) normalized.</remarks>
    /// <param name="input"></param>
    /// <param name="cancellationToken"></param>
    /// <returns>A tuple containing the embedding vector(s) and the number of input tokens.</returns>
    /// <exception cref="ArgumentNullException"></exception>
    /// <exception cref="ArgumentException"></exception>
    /// <exception cref="RuntimeError"></exception>
    /// <exception cref="NotSupportedException"></exception>
    /// <exception cref="ObjectDisposedException"></exception>
    public async Task<(IReadOnlyList<float[]> Embeddings, int Tokens)> GetEmbeddingsWithTokenCount(string input, CancellationToken cancellationToken = default)
    {
        if (input is null)
            throw new ArgumentNullException(nameof(input));

        ThrowIfDisposed();

        await _semaphore.WaitAsync(cancellationToken).ConfigureAwait(false);
        try
        {
            ThrowIfDisposed();

            var context = AcquireContext(out var shouldDispose);
            try
            {
                return await GetEmbeddingsCore(context, new LLamaBatch(), input, cancellationToken).ConfigureAwait(false);
            }
            finally
            {
                if (shouldDispose)
                    context.Dispose();
            }
        }
        finally
        {
            _semaphore.Release();
        }
    }

    private void ThrowIfDisposed()
    {
        if (Volatile.Read(ref _disposed) != 0)
            throw new ObjectDisposedException(nameof(LLamaEmbedder));
    }

    /// <summary>
    /// Create a context which extracts embeddings from the start. A context reserves all of its memory when it is created and again after
    /// embeddings are switched on, so doing that later takes almost twice as long. That is noticeable for every call if the context is not
    /// kept alive.
    /// </summary>
    /// <returns>A new context, enabling embeddings for it again has no effect.</returns>
    /// <exception cref="ObjectDisposedException">Thrown if the weights have been disposed.</exception>
    /// <exception cref="RuntimeError">Thrown if llama.cpp cannot create the context.</exception>
    private LLamaContext CreateContext()
    {
        _params.ToLlamaContextParams(out var nativeParams);
        nativeParams.embeddings = true;

        // Every token is an output now, which is more than a limit for generating text would allow
        nativeParams.n_outputs_max = 0;

        return new LLamaContext(_weights, _params, nativeParams, _logger);
    }

    /// <summary>
    /// Get a context for a single call. Only call this while holding the semaphore, because a context which is kept alive is shared by all calls.
    /// </summary>
    /// <param name="shouldDispose">Whether the caller owns the context and has to dispose it after the call.</param>
    /// <returns>A context with embeddings enabled. If it has been used before then its memory still holds the previous input.</returns>
    /// <exception cref="ObjectDisposedException">Thrown if the weights have been disposed.</exception>
    /// <exception cref="RuntimeError">Thrown if a context has to be created and that fails.</exception>
    private LLamaContext AcquireContext(out bool shouldDispose)
    {
        if (_keepContextAlive)
        {
            if (Context.NativeHandle.IsClosed)
            {
                var keptContext = CreateContext();
                try
                {
                    keptContext.NativeHandle.SetEmbeddings(true);
                }
                catch
                {
                    keptContext.Dispose();
                    throw;
                }

                Context = keptContext;
            }

            shouldDispose = false;
            return Context;
        }

        var context = CreateContext();
        try
        {
            context.NativeHandle.SetEmbeddings(true);
        }
        catch
        {
            context.Dispose();
            throw;
        }

        shouldDispose = true;
        return context;
    }

    /// <summary>
    /// Compute the embeddings of one input with a context which nobody else is using at the moment.
    /// </summary>
    /// <param name="context">A context with embeddings enabled, whatever is in its memory is discarded.</param>
    /// <param name="batch">Batch to submit the tokens with, its contents are replaced.</param>
    /// <param name="input">The text to get embeddings for.</param>
    /// <param name="cancellationToken">Checked before every batch, a batch which has been submitted is not interrupted.</param>
    /// <returns>One normalized vector, or one for every token if there is no pooling, and the number of tokens in the input.</returns>
    /// <exception cref="ArgumentException">Thrown if the input has no tokens, or more than fit into the context.</exception>
    /// <exception cref="RuntimeError">Thrown if llama.cpp fails to encode or decode the input.</exception>
    /// <exception cref="NotSupportedException">Thrown if the model is neither an encoder nor a decoder.</exception>
    /// <exception cref="OperationCanceledException">Thrown if the operation was cancelled.</exception>
    private async Task<(IReadOnlyList<float[]> Embeddings, int Tokens)> GetEmbeddingsCore(
        LLamaContext context,
        LLamaBatch batch,
        string input,
        CancellationToken cancellationToken)
    {
        // Clear any KV/memory state left over from a previous input when reusing a context. Forgetting which cells are in use is enough,
        // and wiping all of the data can take longer than computing the embedding of a short text.
        context.NativeHandle.MemoryClear(false);

        // Add all of the tokens to the batch
        var tokens = context.Tokenize(input, special: true);
        if (tokens.Length == 0)
            throw new ArgumentException("Embedding prompt produced no tokens.", nameof(input));
        if (tokens.Length > context.ContextSize)
            throw new ArgumentException($"Embedding prompt is longer than the context window ({tokens.Length} > {context.ContextSize})", nameof(input));

        // Check if we should cancel the work, just before doing anything expensive (encode/decode)
        cancellationToken.ThrowIfCancellationRequested();

        // Evaluate prompt in batch-size chunks
        var n_past = 0;
        var batchSize = (int)context.Params.BatchSize;
        var hasEncoder = _weights.NativeHandle.HasEncoder;
        var hasDecoder = _weights.NativeHandle.HasDecoder;

        var poolingType = context.NativeHandle.PoolingType;
        var resultsCount = poolingType == LLamaPoolingType.None ? tokens.Length : 1;
        var results = new List<float[]>(resultsCount);

        for (var i = 0; i < tokens.Length; i += batchSize)
        {
            var n_eval = tokens.Length - i;
            if (n_eval > batchSize)
                n_eval = batchSize;

            batch.Clear();
            if (poolingType == LLamaPoolingType.None)
            {
                for (var j = 0; j < n_eval; j++)
                    batch.Add(tokens[i + j], n_past++, LLamaSeqId.Zero, true);
            }
            else
            {
                var isLastChunk = i + n_eval == tokens.Length;
                batch.AddRange(tokens.AsSpan(i, n_eval), n_past, LLamaSeqId.Zero, isLastChunk);
                n_past += n_eval;
            }

            // Run model
            switch (hasEncoder, hasDecoder)
            {
                case (true, false):
                    {
                        var result = await context.EncodeAsync(batch, cancellationToken).ConfigureAwait(false);
                        if (result != EncodeResult.Ok)
                            throw new RuntimeError($"Failed to encode: {result}");
                        break;
                    }

                case (false, true):
                    {
                        var result = await context.DecodeAsync(batch, cancellationToken).ConfigureAwait(false);
                        if (result != DecodeResult.Ok)
                            throw new RuntimeError($"Failed to decode: {result}");
                        break;
                    }

                default:
                    throw new NotSupportedException("Unsupported model type");
            }

            if (poolingType == LLamaPoolingType.None)
            {
                for (var j = 0; j < n_eval; j++)
                    results.Add(context.NativeHandle.GetEmbeddingsIth(j).ToArray());
            }
        }

        if (poolingType != LLamaPoolingType.None)
        {
            results.Add(context.NativeHandle.GetEmbeddingsSeq(LLamaSeqId.Zero).ToArray());
        }

        // Normalize the embeddings vector
        // https://github.com/ggerganov/llama.cpp/blob/2891c8aa9af17f4ff636ff3868bc34ff72b56e25/examples/embedding/embedding.cpp#L92
        foreach (var embedding in results)
        {
            embedding.EuclideanNormalization();
        }

        // A numeric overflow leaves NaN in the memory. Cells which are not in use are masked by adding negative infinity, and that does not
        // hide NaN. So in this case the data has to be wiped, or the next inputs would get NaN as well. The last token depends on all of the
        // others and normalization spreads NaN over the whole vector, so there is just one number to check.
        if (float.IsNaN(results[results.Count - 1][0]))
            context.NativeHandle.MemoryClear(true);

        return (results, tokens.Length);
    }
}