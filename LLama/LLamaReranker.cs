using System;
using System.Collections.Generic;
using System.Threading;
using System.Threading.Tasks;
using LLama.Abstractions;
using LLama.Exceptions;
using LLama.Native;
using Microsoft.Extensions.Logging;

namespace LLama;

/// <summary>
/// Get rank scores between prompt and documents 
/// </summary>
public sealed partial class LLamaReranker
    : IDisposable
{
    /// <summary>
    /// Dimension of embedding vectors
    /// </summary>
    public int EmbeddingSize => Context.EmbeddingSize;

    /// <summary>
    /// LLama Context
    /// </summary>
    public LLamaContext Context { get; }

    /// <summary>
    /// Create a new reranker, using the given LLamaWeights
    /// </summary>
    /// <param name="weights"></param>
    /// <param name="params"></param>
    /// <param name="logger"></param>
    public LLamaReranker(LLamaWeights weights, IContextParams @params, ILogger? logger = null)
    {
        if (@params.UBatchSize != @params.BatchSize)
            throw new ArgumentException("For non-causal models, batch size must be equal to ubatch size", nameof(@params));
        if (weights.NativeHandle is { HasEncoder: true, HasDecoder: true })
            throw new NotSupportedException("Computing rank in encoder-decoder models is not supported");
        if (@params.PoolingType != LLamaPoolingType.Rank)
            throw new NotSupportedException("Computing rank score, PoolingType must be equal to LLamaPoolingType.Rank");
        Context = weights.CreateContext(@params, logger);
        Context.NativeHandle.SetEmbeddings(true);
    }

    /// <inheritdoc />
    public void Dispose()
    {
        Context.Dispose();
    }

    /// <summary>
    /// Retrieve relevance scores for input and documents by reranking, execute once.
    /// </summary>
    /// <param name="input"></param>
    /// <param name="documents"></param>
    /// <param name="normalize">Whether to normalize the score to the range (0, 1)</param>
    /// <param name="cancellationToken"></param>
    /// <returns></returns>
    /// <exception cref="RuntimeError"></exception>
    /// <exception cref="NotSupportedException"></exception>
    public async Task<IReadOnlyList<float>> GetRelevanceScores(string input, IReadOnlyList<string> documents, bool normalize = false, CancellationToken cancellationToken = default)
    {
        List<float> scores = new List<float>(documents.Count);
        var inputTokens = Context.Tokenize(input);
        var batch = new LLamaBatch();
        var clearFlag = 0;

        for(var idx = 0; idx < documents.Count; idx++)
        {
            var docTokens = Context.Tokenize(documents[idx] ?? "");
            LLamaToken[] tokens = [.. inputTokens, .. docTokens];

            if (batch.TokenCount + tokens.Length > Context.ContextSize || idx - clearFlag >= Context.NativeHandle.MaxSeq)
            {
                scores.AddRange(await CalcRelevanceScores(batch, normalize, cancellationToken));
                batch.Clear();
                clearFlag = idx;
            }

            for (var i = 0; i < tokens.Length; i++)
                batch.Add(tokens[i], i, (LLamaSeqId)(idx - clearFlag), true);
        }
        if (batch.LogitPositionCount > 0)
        {
            scores.AddRange(await CalcRelevanceScores(batch, normalize, cancellationToken));
            batch.Clear();
        }

        return scores;
    }

    /// <summary>
    /// Retrieve relevance score for input and document by reranking
    /// </summary>
    /// <param name="input">The query.</param>
    /// <param name="document">The document to compare with the query. Together they have to fit into a single batch.</param>
    /// <param name="cancellationToken">Checked before the model runs, after that the call is not interrupted.</param>
    /// <param name="normalize">Whether to normalize the score to the range (0, 1)</param>
    /// <returns>The score (higher is more relevant), and the number of tokens in the query and the document together.</returns>
    /// <exception cref="ArgumentException">Thrown if there are more tokens than fit into a batch.</exception>
    /// <exception cref="RuntimeError">Thrown if llama.cpp fails to encode or decode the tokens.</exception>
    /// <exception cref="NotSupportedException">Thrown if the model is neither an encoder nor a decoder.</exception>
    /// <exception cref="OperationCanceledException">Thrown if the operation was cancelled.</exception>
    public async Task<(float Score, int Tokens)> GetRelevanceScoreWithTokenCount(string input, string document, bool normalize = false, CancellationToken cancellationToken = default)
    {
        var inputTokens = Context.Tokenize(input);
        var docTokens = Context.Tokenize(document);
        LLamaToken[] tokens = [..inputTokens, ..docTokens];
        var batch = new LLamaBatch();
        for (var i = 0; i < tokens.Length; i++)
            batch.Add(tokens[i], i, LLamaSeqId.Zero, true);

        // clear previous kv_cache values. The data does not have to be wiped for that, which would take several milliseconds.
        Context.NativeHandle.MemoryClear(false);

        // Check if we should cancel the work, just before doing anything expensive (encode/decode)
        cancellationToken.ThrowIfCancellationRequested();

        // Run model
        switch (Context.NativeHandle.ModelHandle.HasEncoder, Context.NativeHandle.ModelHandle.HasDecoder)
        {
            case (true, false):
                {
                    var result = await Context.EncodeAsync(batch, cancellationToken);
                    if (result != EncodeResult.Ok)
                        throw new RuntimeError($"Failed to encode: {result}");
                    break;
                }

            case (false, true):
                {
                    var result = await Context.DecodeAsync(batch, cancellationToken);
                    if (result != DecodeResult.Ok)
                        throw new RuntimeError($"Failed to decode: {result}");
                    break;
                }

            default:
                throw new NotSupportedException("Unsupported model type");
        }

        var score = Context.NativeHandle.GetEmbeddingsSeq(LLamaSeqId.Zero)[0];

        // A numeric overflow leaves NaN in the memory. Masking unused cells does not hide NaN, so in this case the data has to be wiped, or
        // the next scores would be NaN as well.
        Context.NativeHandle.MemoryClear(float.IsNaN(score));

        return (normalize ? Sigmoid(score) : score, tokens.Length);
    }

    /// <summary>
    /// Compute the scores of several documents with a single batch.
    /// </summary>
    /// <param name="batch">The query and one of the documents for each sequence. The sequences have to be numbered from zero without gaps.</param>
    /// <param name="normalize">Whether to normalize the scores to the range (0, 1)</param>
    /// <param name="cancellationToken">Checked before the model runs, after that the call is not interrupted.</param>
    /// <returns>One score per sequence, in the order of the sequences.</returns>
    /// <exception cref="ArgumentException">Thrown if the batch is larger than the batch size of the context.</exception>
    /// <exception cref="RuntimeError">Thrown if llama.cpp fails to encode or decode the batch.</exception>
    /// <exception cref="NotSupportedException">Thrown if the model is neither an encoder nor a decoder.</exception>
    /// <exception cref="OperationCanceledException">Thrown if the operation was cancelled.</exception>
    private async Task<IReadOnlyList<float>> CalcRelevanceScores(LLamaBatch batch, bool normalize = false, CancellationToken cancellationToken = default)
    {
        var (logicCap, _) = batch.GetLogitPositions()[batch.LogitPositionCount - 1];
        var seqNum = logicCap.Value + 1;
        List<float> scores = new List<float>(seqNum);
        // clear previous kv_cache values. The data does not have to be wiped for that, which would take several milliseconds.
        Context.NativeHandle.MemoryClear(false);

        // Check if we should cancel the work, just before doing anything expensive (encode/decode)
        cancellationToken.ThrowIfCancellationRequested();

        // Run model
        switch (Context.NativeHandle.ModelHandle.HasEncoder, Context.NativeHandle.ModelHandle.HasDecoder)
        {
            case (true, false):
                {
                    var result = await Context.EncodeAsync(batch, cancellationToken);
                    if (result != EncodeResult.Ok)
                        throw new RuntimeError($"Failed to encode: {result}");
                    break;
                }

            case (false, true):
                {
                    var result = await Context.DecodeAsync(batch, cancellationToken);
                    if (result != DecodeResult.Ok)
                        throw new RuntimeError($"Failed to decode: {result}");
                    break;
                }

            default:
                throw new NotSupportedException("Unsupported model type");
        }

        for (var seq = 0; seq < seqNum; seq++)
        {
            var score = Context.NativeHandle.GetEmbeddingsSeq((LLamaSeqId)seq)[0];
            scores.Add(normalize ? Sigmoid(score) : score);
        }

        // A numeric overflow leaves NaN in the memory. Masking unused cells does not hide NaN, so in this case the data has to be wiped, or
        // the next scores would be NaN as well.
        Context.NativeHandle.MemoryClear(scores.Exists(float.IsNaN));

        return scores;
    }

    private float Sigmoid(float x)
    {
        return (float)(1 / (1 + Math.Exp(-x)));
    }
}
