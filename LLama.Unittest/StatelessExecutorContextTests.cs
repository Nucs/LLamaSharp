using LLama.Common;
using LLama.Exceptions;
using LLama.Native;
using LLama.Sampling;

namespace LLama.Unittest;

/// <summary>
/// Checks who owns the context of a <see cref="StatelessExecutor"/>, and that a call never notices whether its context has been used before.
/// </summary>
public sealed class StatelessExecutorContextTests
    : IDisposable
{
    private const string LongPrompt = "Question. Which animals make good pets for a family with young children and a small garden?\nAnswer:";
    private const string ShortPrompt = "Question. what is a cat?\nAnswer:";

    private readonly LLamaWeights _weights;
    private readonly ModelParams _params;

    /// <summary>
    /// Load a model. Flash attention is off because without it NaN in unused cells is not hidden on any backend, which is the harder case.
    /// </summary>
    public StatelessExecutorContextTests()
    {
        _params = new ModelParams(Constants.GenerativeModelPath2)
        {
            ContextSize = 256,
            FlashAttention = false,
            GpuLayerCount = Constants.CIGpuLayerCount,
        };
        _weights = LLamaWeights.LoadFromFile(_params);
    }

    /// <inheritdoc />
    public void Dispose()
    {
        _weights.Dispose();
    }

    /// <summary>
    /// The point of keeping a context is that nobody can tell from the response. A long call before a short one leaves the most behind.
    /// </summary>
    [Fact]
    public async Task KeptContextGivesSameResponses()
    {
        var onDemand = new StatelessExecutor(_weights, _params);
        var expectedLong = await Infer(onDemand, LongPrompt);
        var expectedShort = await Infer(onDemand, ShortPrompt);
        Assert.True(onDemand.Context.NativeHandle.IsClosed);
        Assert.NotEqual(expectedLong, expectedShort);

        using var keepAlive = new StatelessExecutor(_weights, _params, keepContextAlive: true);
        var context = keepAlive.Context;
        for (var i = 0; i < 2; i++)
        {
            Assert.Equal(expectedLong, await Infer(keepAlive, LongPrompt));
            Assert.Equal(expectedShort, await Infer(keepAlive, ShortPrompt));
        }

        Assert.Same(context, keepAlive.Context);
        Assert.False(context.NativeHandle.IsClosed);
    }

    /// <summary>
    /// Leaving the loop early is the normal way to stop a response, so it must not cost the context.
    /// </summary>
    [Fact]
    public async Task ContextIsKeptIfCallerStopsEarly()
    {
        using var executor = new StatelessExecutor(_weights, _params, keepContextAlive: true);
        var expected = await Infer(executor, ShortPrompt);
        var context = executor.Context;

        await foreach (var _ in executor.InferAsync(LongPrompt, Parameters(), TestContext.Current.CancellationToken))
            break;

        Assert.Equal(expected, await Infer(executor, ShortPrompt));
        Assert.Same(context, executor.Context);
    }

    /// <summary>
    /// A call which starts while another one is suspended gets a context of its own, and afterwards only one of the two is kept.
    /// </summary>
    [Fact]
    public async Task OverlappingCallsDoNotShareContext()
    {
        using var executor = new StatelessExecutor(_weights, _params, keepContextAlive: true);
        var expectedLong = await Infer(executor, LongPrompt);
        var expectedShort = await Infer(executor, ShortPrompt);

        var response = "";
        LLamaContext? inner = null;
        LLamaContext? outer = null;
        await foreach (var text in executor.InferAsync(LongPrompt, Parameters(), TestContext.Current.CancellationToken))
        {
            response += text;
            if (inner != null)
                continue;

            outer = executor.Context;
            Assert.Equal(expectedShort, await Infer(executor, ShortPrompt));
            inner = executor.Context;
        }

        Assert.Equal(expectedLong, response);
        Assert.NotSame(outer, inner);
        Assert.True(outer!.NativeHandle.IsClosed);
        Assert.False(inner!.NativeHandle.IsClosed);
    }

    /// <summary>
    /// Disposing the executor releases the context, also if a call is still using it at that moment.
    /// </summary>
    [Fact]
    public async Task DisposeReleasesContext()
    {
        var idle = new StatelessExecutor(_weights, _params, keepContextAlive: true);
        idle.Dispose();
        idle.Dispose();
        Assert.True(idle.Context.NativeHandle.IsClosed);
        await Assert.ThrowsAsync<ObjectDisposedException>(() => Infer(idle, ShortPrompt));

        var running = new StatelessExecutor(_weights, _params, keepContextAlive: true);
        var expected = await Infer(running, ShortPrompt);
        var response = "";
        await foreach (var text in running.InferAsync(ShortPrompt, Parameters(), TestContext.Current.CancellationToken))
        {
            response += text;
            running.Dispose();
            Assert.False(running.Context.NativeHandle.IsClosed);
        }

        Assert.Equal(expected, response);
        Assert.True(running.Context.NativeHandle.IsClosed);
    }

    /// <summary>
    /// After an error the context is not trusted any more, the next call just creates another one.
    /// </summary>
    [Fact]
    public async Task ContextIsNotKeptAfterError()
    {
        using var executor = new StatelessExecutor(_weights, _params, keepContextAlive: true);
        var expected = await Infer(executor, ShortPrompt);
        var context = executor.Context;

        await Assert.ThrowsAsync<InvalidOperationException>(() => Infer(executor, ShortPrompt, new InferenceParams { SamplingPipeline = new BrokenPipeline() }));
        Assert.True(context.NativeHandle.IsClosed);

        Assert.Equal(expected, await Infer(executor, ShortPrompt));
        Assert.NotSame(context, executor.Context);
    }

    /// <summary>
    /// A numeric overflow in one response leaves NaN in the memory of the context. That must not have any effect on the next response.
    /// </summary>
    [Fact]
    public async Task ContextIsNotKeptAfterOverflow()
    {
        using var executor = new StatelessExecutor(_weights, _params, keepContextAlive: true);
        var expected = await Infer(executor, ShortPrompt);
        var context = executor.Context;

        await foreach (var _ in executor.InferAsync(LongPrompt, Parameters(), TestContext.Current.CancellationToken))
            FillMemoryWithNaN(context);
        Assert.True(context.NativeHandle.IsClosed);

        Assert.Equal(expected, await Infer(executor, ShortPrompt));
    }

    /// <summary>
    /// The last token does not have to be evaluated, so a response which just fits into the context is not an error.
    /// </summary>
    [Fact]
    public async Task ResponseCanFillContext()
    {
        var executor = new StatelessExecutor(_weights, _params);
        using var context = _weights.CreateContext(_params);
        var free = (int)context.ContextSize - context.Tokenize(LongPrompt, special: true).Length;
        var endless = new Dictionary<LLamaToken, float>();
        foreach (var token in Enumerable.Range(0, context.Vocab.Count).Where(t => ((LLamaToken)t).IsEndOfGeneration(context.Vocab)))
            endless[token] = float.NegativeInfinity;

        var count = 0;
        await foreach (var _ in executor.InferAsync(LongPrompt, Endless(free), TestContext.Current.CancellationToken))
            count++;
        Assert.Equal(free, count);

        // One more does not fit, because then the last but one has to be evaluated
        await Assert.ThrowsAsync<ContextOverflowException>(() => Infer(executor, LongPrompt, Endless(free + 1)));

        InferenceParams Endless(int maxTokens) => new()
        {
            MaxTokens = maxTokens,
            SamplingPipeline = new DefaultSamplingPipeline { Temperature = 0, LogitBias = endless },
        };
    }

    /// <summary>
    /// Without a prompt there is nothing to continue. This used to terminate the process, and with a kept context it would continue the
    /// response of the previous call.
    /// </summary>
    [Fact]
    public async Task EmptyPromptThrows()
    {
        using var executor = new StatelessExecutor(_weights, _params, keepContextAlive: true);
        await Infer(executor, ShortPrompt);
        Assert.Empty(_weights.Tokenize("", true, true, System.Text.Encoding.UTF8));

        await Assert.ThrowsAsync<ArgumentException>(() => Infer(executor, ""));
    }

    /// <summary>
    /// Get a complete response.
    /// </summary>
    /// <param name="executor">The executor to use.</param>
    /// <param name="prompt">The prompt to respond to.</param>
    /// <param name="parameters">Parameters for the response, by default a short one which is always the same.</param>
    /// <returns>The text of the response.</returns>
    private static async Task<string> Infer(StatelessExecutor executor, string prompt, InferenceParams? parameters = null)
    {
        var ct = TestContext.Current.CancellationToken;
        return string.Concat(await executor.InferAsync(prompt, parameters ?? Parameters(), ct).ToListAsync(ct));
    }

    /// <summary>
    /// Parameters for a short response without any randomness.
    /// </summary>
    /// <returns>New parameters, so that calls which overlap do not share a sampling pipeline.</returns>
    private static InferenceParams Parameters() => new() { MaxTokens = 12, SamplingPipeline = new GreedySamplingPipeline() };

    /// <summary>
    /// Overwrite the end of the KV cache with NaN, which is where the values of the last tokens are.
    /// </summary>
    /// <param name="context">The context to break.</param>
    internal static unsafe void FillMemoryWithNaN(LLamaContext context)
    {
        // The end of a saved state is the data of the last layer
        const int length = 256;
        using var state = context.GetState();
        var end = new Span<Half>((byte*)state.DangerousGetHandle() + state.Size - length, length / sizeof(Half));
        end.Fill(Half.NaN);
        context.LoadState(state);
    }

    /// <summary>
    /// A pipeline which always fails, in place of whatever can go wrong during a call.
    /// </summary>
    private sealed class BrokenPipeline
        : BaseSamplingPipeline
    {
        /// <inheritdoc />
        protected override SafeLLamaSamplerChainHandle CreateChain(SafeLLamaContextHandle context) => throw new InvalidOperationException("broken");
    }
}
