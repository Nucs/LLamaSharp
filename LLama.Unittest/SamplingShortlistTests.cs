using LLama.Common;
using LLama.Native;
using LLama.Sampling;

namespace LLama.Unittest;

/// <summary>
/// The built in pipelines only look at the most likely tokens where that is enough. These tests check that they select exactly the same
/// tokens as running llama.cpp over the whole vocabulary.
/// </summary>
/// <remarks>
/// A derived class may have built any chain, so a pipeline never takes the short way in one. That makes an empty derived class a pipeline
/// with the same settings which does everything the original way.
/// </remarks>
public sealed class SamplingShortlistTests
    : IDisposable
{
    /// <summary>
    /// Enough steps for the penalties to have a full history of tokens.
    /// </summary>
    private const int Steps = 150;

    private readonly LLamaWeights _weights;
    private readonly LLamaContext _context;

    /// <summary>
    /// Create a context with logits to sample from. The model only matters for its vocabulary, because the tests replace the logits.
    /// </summary>
    public SamplingShortlistTests()
    {
        var @params = new ModelParams(Constants.GenerativeModelPath2)
        {
            ContextSize = 64,
            GpuLayerCount = Constants.CIGpuLayerCount,
        };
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
    /// Settings, together with the number of tokens which have to be considered (zero if that is the whole vocabulary).
    /// </summary>
    public static TheoryData<string, int> Configurations()
    {
        return new()
        {
            { "default", 40 },
            { "top-k 1", 1 },
            { "top-k 200", 200 },
            { "top-k larger than the shortlist can be", 0 },
            { "no top-k", 0 },
            { "temperature 0", 40 },
            { "high temperature, no other limits", 40 },
            { "typical", 40 },
            { "min keep", 40 },
            { "repeat penalty", 104 },
            { "frequency and presence penalty", 104 },
            { "all penalties with a short history", 45 },
            { "penalty without a history", 40 },
            { "penalty which makes repetition more likely", 0 },
            { "negative frequency penalty", 0 },
            { "negative bias", 43 },
            { "negative bias and penalties", 107 },
            { "positive bias", 0 },
        };
    }

    /// <summary>
    /// Sample a sequence of tokens both ways. All of the samplers depend on earlier tokens or on the state of the random generator, so a
    /// single wrong candidate changes the rest of the sequence.
    /// </summary>
    /// <param name="configuration">Name of the settings.</param>
    /// <param name="shortlist">How many tokens have to be considered, which shows that the short way really was used.</param>
    [Theory]
    [MemberData(nameof(Configurations))]
    public void DefaultPipelineMatchesWholeVocabulary(string configuration, int shortlist)
    {
        using var actual = Create<DefaultSamplingPipeline>(configuration);
        using var expected = Create<WholeVocabularyPipeline>(configuration);

        AssertSameTokens(expected, actual);

        Assert.Equal(shortlist, actual.ShortlistLength);
        Assert.Equal(0, expected.ShortlistLength);
    }

    /// <summary>
    /// Some GPU backends calculate with half precision, and then tokens often have equal logits. The random generator selects a position in
    /// the list of candidates, so the order of such tokens decides which one it is.
    /// </summary>
    /// <param name="configuration">Name of the settings.</param>
    [Theory]
    [InlineData("default")]
    [InlineData("temperature 0")]
    [InlineData("high temperature, no other limits")]
    public void EqualLogitsGiveSameTokens(string configuration)
    {
        Assert.SkipWhen(OperatingSystem.IsMacOS(), "The standard library of macOS orders equal logits in another way");

        using var actual = Create<DefaultSamplingPipeline>(configuration);
        using var expected = Create<WholeVocabularyPipeline>(configuration);

        AssertSameTokens(expected, actual, halfPrecision: true);
    }

    /// <summary>
    /// The grammar rejects most tokens here, so all of the ways to find an allowed one get used.
    /// </summary>
    /// <param name="mode">How the grammar is applied.</param>
    /// <param name="configuration">Name of the other settings.</param>
    [Theory]
    [InlineData(DefaultSamplingPipeline.GrammarOptimizationMode.None, "default")]
    [InlineData(DefaultSamplingPipeline.GrammarOptimizationMode.Basic, "default")]
    [InlineData(DefaultSamplingPipeline.GrammarOptimizationMode.Extended, "default")]
    [InlineData(DefaultSamplingPipeline.GrammarOptimizationMode.Extended, "repeat penalty")]
    [InlineData(DefaultSamplingPipeline.GrammarOptimizationMode.Extended, "negative bias")]
    [InlineData(DefaultSamplingPipeline.GrammarOptimizationMode.Extended, "no top-k")]
    public void DefaultPipelineWithGrammarMatchesWholeVocabulary(DefaultSamplingPipeline.GrammarOptimizationMode mode, string configuration)
    {
        using var actual = Create<DefaultSamplingPipeline>(configuration, Lowercase, mode);
        using var expected = Create<WholeVocabularyPipeline>(configuration, Lowercase, mode);

        AssertSameTokens(expected, actual, steps: 25);
    }

    /// <summary>
    /// The most likely token, with and without a grammar which may not allow it.
    /// </summary>
    /// <param name="grammar">Whether to use a grammar.</param>
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void GreedyPipelineMatchesWholeVocabulary(bool grammar)
    {
        using var actual = new GreedySamplingPipeline { Grammar = grammar ? Lowercase : null };
        using var expected = new WholeVocabularyGreedyPipeline { Grammar = grammar ? Lowercase : null };

        AssertSameTokens(expected, actual, steps: grammar ? 25 : Steps);
    }

    /// <summary>
    /// A pipeline can be used again after a reset, and even after it has been disposed. In the second case the chain is created again, and
    /// biases which were added in the meantime count.
    /// </summary>
    [Fact]
    public void PipelineCanBeUsedAgain()
    {
        var bias = new Dictionary<LLamaToken, float>();
        using var pipeline = new DefaultSamplingPipeline { Seed = 7, LogitBias = bias };

        FillLogits(1);
        var first = Enumerable.Range(0, 20).Select(_ => pipeline.Sample(_context.NativeHandle, 0)).ToArray();
        pipeline.Reset();
        Assert.Equal(first, Enumerable.Range(0, 20).Select(_ => pipeline.Sample(_context.NativeHandle, 0)));

        // This token is the least likely one, a shortlist would never contain it
        _context.NativeHandle.GetLogitsIth(0)[12345] = -1000;
        pipeline.Dispose();
        bias[12345] = 5000;
        Assert.Equal(12345, (int)pipeline.Sample(_context.NativeHandle, 0));
        Assert.Equal(12345, (int)pipeline.Sample(_context.NativeHandle, 0));
        Assert.Equal(0, pipeline.ShortlistLength);
    }

    /// <summary>
    /// If a model overflows then all logits are NaN. That is useless, but has to end in a token like before and not in an exception.
    /// </summary>
    [Fact]
    public void UnusableLogitsDoNotThrow()
    {
        using var pipeline = new DefaultSamplingPipeline();
        FillLogits(1);
        pipeline.Sample(_context.NativeHandle, 0);

        _context.NativeHandle.GetLogitsIth(0).Fill(float.NaN);

        Assert.InRange((int)pipeline.Sample(_context.NativeHandle, 0), 0, _context.Vocab.Count - 1);
    }

    /// <summary>
    /// Asking for logits which do not exist has to be an exception. It terminates the process if llama.cpp notices it, so no path may leave
    /// that to llama.cpp. The first token always takes the native path, because the settings are not known before the chain exists.
    /// </summary>
    [Fact]
    public void InvalidIndexThrows()
    {
        using var pipeline = new DefaultSamplingPipeline();
        using var greedy = new GreedySamplingPipeline();
        using var grammar = new DefaultSamplingPipeline { Grammar = Lowercase };
        FillLogits(1);

        for (var i = 0; i < 2; i++)
        {
            Assert.Throws<Exceptions.GetLogitsInvalidIndexException>(() => pipeline.Sample(_context.NativeHandle, 5));
            Assert.Throws<Exceptions.GetLogitsInvalidIndexException>(() => greedy.Sample(_context.NativeHandle, 5));
            Assert.Throws<Exceptions.GetLogitsInvalidIndexException>(() => grammar.Sample(_context.NativeHandle, 5));

            pipeline.Sample(_context.NativeHandle, 0);
            greedy.Sample(_context.NativeHandle, 0);
            grammar.Sample(_context.NativeHandle, 0);
        }
    }

    /// <summary>
    /// A grammar which accepts any number of tokens, but only a small part of the vocabulary.
    /// </summary>
    private static Grammar Lowercase { get; } = new("root ::= [a-z ]*", "root");

    /// <summary>
    /// The original way of sampling with a <see cref="DefaultSamplingPipeline"/>.
    /// </summary>
    private sealed class WholeVocabularyPipeline
        : DefaultSamplingPipeline;

    /// <summary>
    /// The original way of sampling with a <see cref="GreedySamplingPipeline"/>.
    /// </summary>
    private sealed class WholeVocabularyGreedyPipeline
        : GreedySamplingPipeline;

    /// <summary>
    /// Sample with two pipelines from the same logits, which are different for every step.
    /// </summary>
    /// <param name="expected">The pipeline which is known to be right.</param>
    /// <param name="actual">The pipeline to test.</param>
    /// <param name="steps">Number of tokens to sample.</param>
    /// <param name="halfPrecision">Whether to round the logits, which makes many of them equal.</param>
    private void AssertSameTokens(ISamplingPipeline expected, ISamplingPipeline actual, int steps = Steps, bool halfPrecision = false)
    {
        var tokens = new HashSet<int>();
        for (var step = 0; step < steps; step++)
        {
            FillLogits(step, halfPrecision);

            var token = expected.Sample(_context.NativeHandle, 0);
            Assert.Equal((step, token), (step, actual.Sample(_context.NativeHandle, 0)));
            tokens.Add((int)token);
        }

        // If it was always the same token then this would not have tested anything
        Assert.InRange(tokens.Count, 5, steps);
    }

    /// <summary>
    /// Replace the logits with ones that look like the output of a model: most tokens are unlikely, and a few common ones are likely all the
    /// time. The latter makes tokens repeat, otherwise penalties would have nothing to do.
    /// </summary>
    /// <param name="seed">Seed for the values, equal seeds give equal logits.</param>
    /// <param name="halfPrecision">Whether to round the logits, which makes many of them equal.</param>
    private void FillLogits(int seed, bool halfPrecision = false)
    {
        var random = new Random(seed);
        var logits = _context.NativeHandle.GetLogitsIth(0);
        for (var i = 0; i < logits.Length; i++)
        {
            var normal = Math.Sqrt(-2 * Math.Log(1 - random.NextDouble())) * Math.Cos(2 * Math.PI * random.NextDouble());
            logits[i] = (float)(normal * 2 + (i % 997 == 0 ? 7 : 0));
            if (halfPrecision)
                logits[i] = (float)(Half)logits[i];
        }
    }

    /// <summary>
    /// Create a pipeline of a particular type, which is what decides how it samples.
    /// </summary>
    /// <typeparam name="T">Type of the pipeline.</typeparam>
    /// <param name="configuration">Name of the settings.</param>
    /// <param name="grammar">Grammar to use, if any.</param>
    /// <param name="mode">How to apply the grammar.</param>
    /// <returns>A new pipeline, equal arguments give equal settings.</returns>
    /// <exception cref="ArgumentException">Thrown if there are no settings with this name.</exception>
    private static T Create<T>(
        string configuration,
        Grammar? grammar = null,
        DefaultSamplingPipeline.GrammarOptimizationMode mode = DefaultSamplingPipeline.GrammarOptimizationMode.Extended
    )
        where T : DefaultSamplingPipeline, new()
    {
        using var settings = GetSettings(configuration);
        return new T
        {
            Seed = settings.Seed,
            Temperature = settings.Temperature,
            TopK = settings.TopK,
            TopP = settings.TopP,
            MinP = settings.MinP,
            TypicalP = settings.TypicalP,
            MinKeep = settings.MinKeep,
            RepeatPenalty = settings.RepeatPenalty,
            FrequencyPenalty = settings.FrequencyPenalty,
            PresencePenalty = settings.PresencePenalty,
            PenaltyCount = settings.PenaltyCount,
            LogitBias = settings.LogitBias,
            Grammar = grammar,
            GrammarOptimization = mode,
        };
    }

    /// <summary>
    /// Look up the settings of a test case.
    /// </summary>
    /// <param name="configuration">Name of the settings.</param>
    /// <returns>A pipeline which is only good for reading its properties.</returns>
    /// <exception cref="ArgumentException">Thrown if there are no settings with this name.</exception>
    private static DefaultSamplingPipeline GetSettings(string configuration)
    {
        var bias = new Dictionary<LLamaToken, float> { [0] = -3, [997] = -100, [1994] = 0 };
        return configuration switch
        {
            "default" => new() { Seed = 1 },
            "top-k 1" => new() { Seed = 2, TopK = 1 },
            "top-k 200" => new() { Seed = 3, TopK = 200, TopP = 1, MinP = 0 },
            "top-k larger than the shortlist can be" => new() { Seed = 4, TopK = TopLogits.MaxCount + 1, TopP = 1, MinP = 0 },
            "no top-k" => new() { Seed = 5, TopK = 0 },
            "temperature 0" => new() { Seed = 6, Temperature = 0 },
            "high temperature, no other limits" => new() { Seed = 7, Temperature = 3, TopP = 1, MinP = 0 },
            "typical" => new() { Seed = 8, TypicalP = 0.7f },
            "min keep" => new() { Seed = 9, TopP = 0.1f, MinP = 0.9f, MinKeep = 5 },
            "repeat penalty" => new() { Seed = 10, RepeatPenalty = 1.3f },
            "frequency and presence penalty" => new() { Seed = 11, FrequencyPenalty = 0.7f, PresencePenalty = 1.5f },
            "all penalties with a short history" => new() { Seed = 12, RepeatPenalty = 1.1f, FrequencyPenalty = 0.4f, PresencePenalty = 0.2f, PenaltyCount = 5 },
            "penalty without a history" => new() { Seed = 13, RepeatPenalty = 1.3f, PenaltyCount = 0 },
            "penalty which makes repetition more likely" => new() { Seed = 14, RepeatPenalty = 0.8f },
            "negative frequency penalty" => new() { Seed = 15, FrequencyPenalty = -0.5f },
            "negative bias" => new() { Seed = 16, LogitBias = bias },
            "negative bias and penalties" => new() { Seed = 17, LogitBias = bias, RepeatPenalty = 1.2f, PresencePenalty = 0.5f },
            "positive bias" => new() { Seed = 18, LogitBias = new Dictionary<LLamaToken, float> { [4321] = 12 } },
            _ => throw new ArgumentException($"Unknown configuration '{configuration}'", nameof(configuration)),
        };
    }
}
