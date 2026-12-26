using LLama.Common;
using LLama.Native;

namespace LLama.Unittest;

/// <summary>
/// Checks the thread which evaluates models on the CPU. All contexts share it, so whatever blocks it would block the whole application.
/// </summary>
public sealed class InferenceThreadTests
{
    /// <summary>
    /// Everything runs on the same thread, in the order in which it was queued.
    /// </summary>
    /// <returns>A task which completes with the test.</returns>
    [Fact]
    public async Task AlwaysTheSameThread()
    {
        var order = new List<int>();
        var threads = await Task.WhenAll(Enumerable.Range(0, 50).Select(i => InferenceThread.Run(() =>
        {
            order.Add(i);
            return Environment.CurrentManagedThreadId;
        }, CancellationToken.None)));

        Assert.Single(threads.Distinct());
        Assert.NotEqual(Environment.CurrentManagedThreadId, threads[0]);
        Assert.Equal(Enumerable.Range(0, 50), order);
    }

    /// <summary>
    /// The application can block after an evaluation, and other contexts still make progress.
    /// </summary>
    /// <returns>A task which completes with the test.</returns>
    [Fact]
    public async Task ContinuationsRunSomewhereElse()
    {
        using var finished = new ManualResetEventSlim();
        var thread = await InferenceThread.Run(() => Environment.CurrentManagedThreadId, CancellationToken.None);

        var blocked = Continue();
        Assert.Equal(1, await InferenceThread.Run(() => 1, CancellationToken.None).WaitAsync(TimeSpan.FromSeconds(30), TestContext.Current.CancellationToken));
        finished.Set();
        Assert.NotEqual(thread, await blocked);

        async Task<int> Continue()
        {
            // The delay makes sure that the continuation is there before the result is
            await InferenceThread.Run(() => { Thread.Sleep(20); return 0; }, CancellationToken.None).ConfigureAwait(false);
            finished.Wait(TimeSpan.FromSeconds(30));
            return Environment.CurrentManagedThreadId;
        }
    }

    /// <summary>
    /// An exception reaches the caller, and the thread survives it.
    /// </summary>
    /// <returns>A task which completes with the test.</returns>
    [Fact]
    public async Task ExceptionsReachTheCaller()
    {
        await Assert.ThrowsAsync<FormatException>(() => InferenceThread.Run(() => int.Parse("not a number"), CancellationToken.None));

        Assert.Equal(1, await InferenceThread.Run(() => 1, CancellationToken.None));
    }

    /// <summary>
    /// Whoever cancels while others have their turn does not cost them any time, because the work never starts.
    /// </summary>
    /// <returns>A task which completes with the test.</returns>
    [Fact]
    public async Task CancelledBeforeItStarts()
    {
        using var release = new ManualResetEventSlim();
        using var cancellation = new CancellationTokenSource();
        var started = false;

        var busy = InferenceThread.Run(() => release.Wait(TimeSpan.FromSeconds(30)), CancellationToken.None);
        var queued = InferenceThread.Run(() => started = true, cancellation.Token);
        cancellation.Cancel();
        release.Set();

        await Assert.ThrowsAnyAsync<OperationCanceledException>(() => queued);
        Assert.True(await busy);
        Assert.False(started);
    }

    /// <summary>
    /// Code of the application can run on the thread, because llama.cpp calls its logger. Tasks which are started there belong to the pool.
    /// </summary>
    /// <returns>A task which completes with the test.</returns>
    [Fact]
    public async Task OtherTasksDoNotEndUpHere()
    {
        var (thread, inner) = await InferenceThread.Run(
            () => (Environment.CurrentManagedThreadId, Task.Factory.StartNew(() => Environment.CurrentManagedThreadId)),
            CancellationToken.None);

        Assert.NotEqual(thread, await inner);
    }

    /// <summary>
    /// Only models without any layer on a GPU use the thread.
    /// </summary>
    /// <param name="layers">Layers to offload.</param>
    [Theory]
    [InlineData(0)]
    [InlineData(1)]
    public void ModelKnowsWhetherItRunsOnCpu(int layers)
    {
        using var weights = LLamaWeights.LoadFromFile(new ModelParams(Constants.EmbeddingModelPath) { GpuLayerCount = layers });

        Assert.Equal(layers == 0 || !NativeApi.llama_supports_gpu_offload(), weights.NativeHandle.RunsOnCpu);
    }

    /// <summary>
    /// Several contexts can be used at the same time, and each of them gets the same results as it would alone.
    /// </summary>
    /// <returns>A task which completes with the test.</returns>
    [Fact]
    public async Task ContextsCanBeUsedAtTheSameTime()
    {
        var parameters = new ModelParams(Constants.EmbeddingModelPath)
        {
            ContextSize = 128,
            Embeddings = true,
            GpuLayerCount = 0,
            PoolingType = LLamaPoolingType.Mean,
        };
        using var weights = LLamaWeights.LoadFromFile(parameters);
        var texts = Enumerable.Range(0, 4).Select(i => $"This is the text of user number {i}, and it is about {i * 7} things.").ToArray();

        var alone = new List<float[]>();
        foreach (var text in texts)
            alone.Add(await Embed(text));

        var together = await Task.WhenAll(texts.Select(text => Task.Run(() => Embed(text))));

        for (var i = 0; i < texts.Length; i++)
            Assert.Equal(alone[i], together[i]);

        async Task<float[]> Embed(string text)
        {
            using var embedder = new LLamaEmbedder(weights, parameters);
            return (await embedder.GetEmbeddings(text)).Single();
        }
    }
}
