using LLama.Common;
using LLama.Native;
using LLama.Sampling;

namespace LLama.Unittest;

/// <summary>
/// <see cref="DefaultSamplingPipeline"/> only passes the most likely tokens to llama.cpp. It has to select the same tokens as if it passed all
/// of them.
/// </summary>
public sealed class SamplingShortlistTests
    : IDisposable
{
    private readonly LLamaWeights _weights;
    private readonly LLamaContext _context;

    /// <summary>
    /// Create a context with logits, which the tests replace with their own.
    /// </summary>
    public SamplingShortlistTests()
    {
        var @params = new ModelParams(Constants.GenerativeModelPath2) { ContextSize = 64, GpuLayerCount = Constants.CIGpuLayerCount };
        _weights = LLamaWeights.LoadFromFile(@params);
        _context = _weights.CreateContext(@params);

        var batch = new LLamaBatch();
        batch.Add(1, 0, LLamaSeqId.Zero, true);
        Assert.Equal(DecodeResult.Ok, _context.Decode(batch));
    }

    /// <inheritdoc />
    public void Dispose()
    {
        _context.Dispose();
        _weights.Dispose();
    }

    /// <summary>
    /// A derived class may have built any chain, so it never takes the short way. That makes this one the reference.
    /// </summary>
    private sealed class WholeVocabulary
        : DefaultSamplingPipeline;

    /// <summary>
    /// Every sample depends on the ones before it, so a single wrong token changes the rest of the sequence.
    /// </summary>
    /// <param name="topK">Number of tokens to choose from.</param>
    /// <param name="repeat">Repeat penalty, below 1 it makes tokens more likely.</param>
    /// <param name="presence">Presence penalty.</param>
    /// <param name="penaltyCount">Number of tokens which the penalties remember.</param>
    [Theory]
    [InlineData(40, 1f, 0f, 64)]
    [InlineData(1, 1f, 0f, 64)]
    [InlineData(128, 1f, 0f, 64)]
    [InlineData(200, 1f, 0f, 64)]
    [InlineData(0, 1f, 0f, 64)]
    [InlineData(40, 1.3f, 0f, 64)]
    [InlineData(40, 1f, 2f, 64)]
    [InlineData(5, 1.3f, 2f, 3)]
    [InlineData(100, 1.3f, 0f, 64)]
    [InlineData(40, 0.8f, 0f, 64)]
    public void SelectsSameTokens(int topK, float repeat, float presence, int penaltyCount)
    {
        // Some GPU backends are so imprecise that many logits are equal, and their order decides which token a seed selects. Neither the
        // standard library of macOS nor a penalty guarantees the same order, so all logits are different in these cases.
        var equalLogits = repeat == 1 && presence == 0 && !OperatingSystem.IsMacOS();

        using var expected = new WholeVocabulary { Seed = 7, TopK = topK, RepeatPenalty = repeat, PresencePenalty = presence, PenaltyCount = penaltyCount, TopP = 1, MinP = 0, Temperature = 2 };
        using var actual = new DefaultSamplingPipeline { Seed = 7, TopK = topK, RepeatPenalty = repeat, PresencePenalty = presence, PenaltyCount = penaltyCount, TopP = 1, MinP = 0, Temperature = 2 };

        var random = new Random(1);
        var logits = _context.NativeHandle.GetLogitsIth(0);
        var values = Enumerable.Range(0, logits.Length).Select(i => i * 10f / _context.Vocab.Count).ToArray();
        for (var step = 0; step < 150; step++)
        {
            random.Shuffle(values);
            values.CopyTo(logits);

            // Some tokens are likely for a while, so that they repeat and are still remembered when they no longer are. The very last token does
            // not fill a vector.
            for (var i = 0; i < 10; i++)
                logits[i * 997 + step / 5] = 10 + i / 4f + (float)random.NextDouble() / 5;
            if (step % 10 == 0)
                logits[^1] = 13;

            if (equalLogits)
            {
                for (var i = 0; i < logits.Length; i++)
                    logits[i] = (float)(Half)logits[i];
            }

            Assert.Equal((step, expected.Sample(_context.NativeHandle, 0)), (step, actual.Sample(_context.NativeHandle, 0)));
        }
    }

    /// <summary>
    /// After a numeric overflow all logits are NaN. That has to end in some token like before, and not in an exception.
    /// </summary>
    [Fact]
    public void UnusableLogitsDoNotThrow()
    {
        using var pipeline = new DefaultSamplingPipeline();
        pipeline.Sample(_context.NativeHandle, 0);
        _context.NativeHandle.GetLogitsIth(0).Fill(float.NaN);

        Assert.InRange((int)pipeline.Sample(_context.NativeHandle, 0), 0, _context.Vocab.Count - 1);
    }
}
