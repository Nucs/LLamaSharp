using LLama.Batched;
using LLama.Common;
using LLama.Native;
using LLama.Sampling;

namespace LLama.Unittest;

/// <summary>
/// Checks that the conversations of a <see cref="BatchedExecutor"/> can be sampled on several threads.
/// </summary>
public sealed class BatchedExecutorSamplingTests
    : IDisposable
{
    private const int Conversations = 8;

    private readonly LLamaWeights _weights;
    private readonly ModelParams _params;

    /// <summary>
    /// Load a model.
    /// </summary>
    public BatchedExecutorSamplingTests()
    {
        _params = new ModelParams(Constants.GenerativeModelPath2)
        {
            ContextSize = 512,
            SeqMax = Conversations,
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
    /// One thread per conversation has to give the same responses as one thread for all of them. This also covers splitting the sequences into
    /// separate caches, because then llama.cpp puts the logits into the right order only when they are read for the first time.
    /// </summary>
    /// <param name="unified">Whether all sequences share one cache.</param>
    /// <param name="topK">Zero makes the pipelines sample from the whole vocabulary in native code.</param>
    [Theory]
    [InlineData(true, 40)]
    [InlineData(true, 0)]
    [InlineData(false, 40)]
    public async Task ParallelSamplingGivesSameResponses(bool unified, int topK)
    {
        var @params = _params with { KVUnified = unified };

        var expected = await Generate(@params, topK, parallel: false);
        var actual = await Generate(@params, topK, parallel: true);

        Assert.Equal(expected, actual);

        // The conversations have different prompts, so equal responses would mean that they got the logits of each other
        Assert.Equal(Conversations, expected.Select(tokens => string.Join(",", tokens)).Distinct().Count());
    }

    /// <summary>
    /// Continue several conversations at the same time.
    /// </summary>
    /// <param name="params">Parameters of the context.</param>
    /// <param name="topK">Top-k setting for all of the pipelines.</param>
    /// <param name="parallel">Whether every conversation is sampled on a different thread.</param>
    /// <returns>The tokens of every conversation.</returns>
    private async Task<int[][]> Generate(ModelParams @params, int topK, bool parallel)
    {
        const int steps = 10;
        var ct = TestContext.Current.CancellationToken;
        using var executor = new BatchedExecutor(_weights, @params);
        var conversations = new Conversation[Conversations];
        var pipelines = new DefaultSamplingPipeline[Conversations];
        var responses = new int[Conversations][];
        for (var i = 0; i < Conversations; i++)
        {
            conversations[i] = executor.Create();
            conversations[i].Prompt($"The number {i} is my favourite because", true, false);
            pipelines[i] = new DefaultSamplingPipeline { Seed = (uint)i, TopK = topK, RepeatPenalty = 1.1f };
            responses[i] = new int[steps];
        }

        for (var step = 0; step < steps; step++)
        {
            Assert.Equal(DecodeResult.Ok, await executor.Infer(ct));

            // Every long running task has its own thread, so all of them can wait for each other and then start at about the same time
            if (parallel)
            {
                using var start = new Barrier(Conversations);
                await Task.WhenAll(Enumerable.Range(0, Conversations).Select(i => Task.Factory.StartNew(() =>
                {
                    start.SignalAndWait(ct);
                    responses[i][step] = (int)conversations[i].Sample(pipelines[i]);
                }, ct, TaskCreationOptions.LongRunning, TaskScheduler.Default)));
            }
            else
            {
                for (var i = 0; i < Conversations; i++)
                    responses[i][step] = (int)conversations[i].Sample(pipelines[i]);
            }

            for (var i = 0; i < Conversations; i++)
                conversations[i].Prompt((LLamaToken)responses[i][step]);
        }

        for (var i = 0; i < Conversations; i++)
        {
            conversations[i].Dispose();
            pipelines[i].Dispose();
        }

        return responses;
    }
}
