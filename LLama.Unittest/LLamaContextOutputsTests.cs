using LLama.Common;
using LLama.Native;

namespace LLama.Unittest;

/// <summary>
/// Checks the limit on the number of outputs in a batch. llama.cpp guards its own limit with an assertion, so every mistake here shows up as a
/// test process which disappears.
/// </summary>
public sealed class LLamaContextOutputsTests
    : IDisposable
{
    private readonly LLamaWeights _weights;
    private readonly ModelParams _params;
    private readonly LLamaToken[] _tokens;

    /// <summary>
    /// Load a model and tokenize a few words to decode.
    /// </summary>
    public LLamaContextOutputsTests()
    {
        _params = new ModelParams(Constants.GenerativeModelPath2)
        {
            ContextSize = 64,
            GpuLayerCount = Constants.CIGpuLayerCount,
        };
        _weights = LLamaWeights.LoadFromFile(_params);
        _tokens = _weights.Tokenize("The quick brown fox jumps over the lazy dog", true, true, System.Text.Encoding.UTF8);
    }

    /// <inheritdoc />
    public void Dispose()
    {
        _weights.Dispose();
    }

    /// <summary>
    /// The limit saves memory, it does not change what the model computes.
    /// </summary>
    [Fact]
    public void LimitDoesNotChangeLogits()
    {
        using var unlimited = _weights.CreateContext(_params);
        using var limited = _weights.CreateContext(_params with { OutputsMax = 1 });

        Assert.Equal(DecodeResult.Ok, unlimited.Decode(CreateBatch(outputs: 1)));
        Assert.Equal(DecodeResult.Ok, limited.Decode(CreateBatch(outputs: 1)));

        Assert.Equal(unlimited.NativeHandle.GetLogitsIth(-1).ToArray(), limited.NativeHandle.GetLogitsIth(-1).ToArray());
    }

    /// <summary>
    /// A batch with as many outputs as the limit is fine, one more is refused without any effect on the context.
    /// </summary>
    [Fact]
    public void TooManyOutputsThrow()
    {
        using var context = _weights.CreateContext(_params with { OutputsMax = 2 });

        Assert.Throws<ArgumentException>(() => context.Decode(CreateBatch(outputs: 3)));
        Assert.Equal(DecodeResult.Ok, context.Decode(CreateBatch(outputs: 2)));
        Assert.Throws<ArgumentException>(() => context.Encode(CreateBatch(outputs: 0)));

        // There is no limit unless one is asked for
        using var unlimited = _weights.CreateContext(_params);
        Assert.Equal(DecodeResult.Ok, unlimited.Decode(CreateBatch(outputs: _tokens.Length)));
    }

    /// <summary>
    /// A batch of embeddings has the same limit as a batch of tokens.
    /// </summary>
    [Fact]
    public void TooManyOutputsOfEmbeddingsThrow()
    {
        using var context = _weights.CreateContext(_params with { OutputsMax = 2 });
        var batch = new LLamaBatchEmbeddings(context.EmbeddingSize);
        for (var i = 0; i < 3; i++)
            batch.Add(new float[context.EmbeddingSize], i, LLamaSeqId.Zero, true);
        Assert.Throws<ArgumentException>(() => context.Decode(batch));

        batch.Clear();
        for (var i = 0; i < 3; i++)
            batch.Add(new float[context.EmbeddingSize], i, LLamaSeqId.Zero, i < 2);
        Assert.Equal(DecodeResult.Ok, context.Decode(batch));
    }

    /// <summary>
    /// llama.cpp always needs room for one output per sequence, so a lower limit has to be raised. A token is a single output no matter how
    /// many sequences it belongs to.
    /// </summary>
    [Fact]
    public void LimitCountsTokensAndNotSequences()
    {
        using var context = _weights.CreateContext(_params with { SeqMax = 4, OutputsMax = 1 });
        LLamaSeqId[] sequences = [(LLamaSeqId)0, (LLamaSeqId)1, (LLamaSeqId)2, (LLamaSeqId)3];

        var batch = new LLamaBatch();
        for (var i = 0; i < 4; i++)
            batch.Add(_tokens[i], i, sequences, true);
        Assert.Equal(DecodeResult.Ok, context.Decode(batch));

        batch.Add(_tokens[4], 4, sequences, true);
        Assert.Throws<ArgumentException>(() => context.Decode(batch));
    }

    /// <summary>
    /// With embeddings every token is an output, even if it does not ask for one.
    /// </summary>
    [Fact]
    public void EmbeddingsCountEveryToken()
    {
        using var context = _weights.CreateContext(_params with { OutputsMax = 2 });

        context.NativeHandle.SetEmbeddings(true);
        Assert.Throws<ArgumentException>(() => context.Decode(CreateBatch(outputs: 1)));

        context.NativeHandle.SetEmbeddings(false);
        Assert.Equal(DecodeResult.Ok, context.Decode(CreateBatch(outputs: 1)));
    }

    /// <summary>
    /// The asynchronous methods wait for the outputs as well, which must not change the outputs or hide an error.
    /// </summary>
    [Fact]
    public async Task DecodeAsyncGivesSameLogits()
    {
        using var context = _weights.CreateContext(_params);
        Assert.Equal(DecodeResult.Ok, context.Decode(CreateBatch(outputs: 3)));
        var expected = Enumerable.Range(_tokens.Length - 3, 3).Select(i => context.NativeHandle.GetLogitsIth(i).ToArray()).ToArray();
        var ct = TestContext.Current.CancellationToken;

        context.NativeHandle.MemoryClear(false);
        Assert.Equal(DecodeResult.Ok, await context.DecodeAsync(CreateBatch(outputs: 3), ct));
        for (var i = 0; i < 3; i++)
            Assert.Equal(expected[i], context.NativeHandle.GetLogitsIth(_tokens.Length - 3 + i).ToArray());

        context.NativeHandle.MemoryClear(false);
        var batch = new LLamaBatch();
        Assert.Equal((DecodeResult.Ok, 0, _tokens.Length), await context.DecodeAsync(_tokens.ToList(), LLamaSeqId.Zero, batch, 0, ct));
        Assert.Equal(expected[2], context.NativeHandle.GetLogitsIth(batch.TokenCount - 1).ToArray());

        // Nothing to decode, and nothing to wait for
        Assert.Equal(DecodeResult.Ok, await context.DecodeAsync(new LLamaBatch(), ct));
        Assert.Equal((DecodeResult.Ok, 0, 5), await context.DecodeAsync([], LLamaSeqId.Zero, batch, 5, ct));

        // Positions which do not follow the ones in the memory
        Assert.NotEqual(DecodeResult.Ok, await context.DecodeAsync(CreateBatch(outputs: 1), ct));

        context.Dispose();
        await Assert.ThrowsAsync<ObjectDisposedException>(() => context.DecodeAsync(CreateBatch(outputs: 1), ct));
    }

    /// <summary>
    /// Put all of the tokens into a batch.
    /// </summary>
    /// <param name="outputs">How many of the last tokens ask for logits.</param>
    /// <returns>A new batch.</returns>
    private LLamaBatch CreateBatch(int outputs)
    {
        var batch = new LLamaBatch();
        for (var i = 0; i < _tokens.Length; i++)
            batch.Add(_tokens[i], i, LLamaSeqId.Zero, i >= _tokens.Length - outputs);
        return batch;
    }
}
