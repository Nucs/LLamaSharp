using System;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.Threading;
using System.Threading.Tasks;

namespace LLama.Native;

/// <summary>
/// One thread for evaluating models on the CPU while there are several requests at the same time. With the thread pool instead they slow each
/// other down, because each of them reaches llama.cpp from another thread. A single conversation and models on a GPU do not have this problem,
/// and should not pay for the additional switch between threads.
/// </summary>
/// <remarks>
/// <para>
/// llama.cpp divides its work between the thread which calls it and a team of workers, and the OpenMP runtime has a separate team for
/// <b>every</b> thread which calls it. Workers keep running for a moment when they are done, to be ready for the next operation. So with the
/// thread pool, the workers of the previous request compete for the processor with those of the current one.
/// </para>
/// <para>
/// Nothing is lost by using a single thread, because evaluations take turns anyway (see <see cref="SafeLLamaContextHandle.Decode(LLamaBatch)"/>).
/// It also means that they queue up here, instead of each of them blocking a thread of the pool.
/// </para>
/// <para>
/// All contexts share this thread: never wait on it, and never let it run code of the application. Whatever awaits a task from here
/// continues on another thread.
/// </para>
/// </remarks>
internal sealed class InferenceThread
    : TaskScheduler
{
    private static readonly Lazy<InferenceThread> _instance = new(() => new InferenceThread());

    private readonly BlockingCollection<Task> _queue = new();
    private readonly Thread _thread;

    /// <inheritdoc />
    public override int MaximumConcurrencyLevel => 1;

    /// <summary>
    /// Start the thread. It lives as long as the process does, so there is only one and it does not exist before it is needed.
    /// </summary>
    private InferenceThread()
    {
        // A background thread does not keep the process alive when everything else has finished
        _thread = new Thread(ExecuteQueue)
        {
            IsBackground = true,
            Name = "LLamaSharp inference",
        };
        _thread.Start();
    }

    /// <summary>
    /// Run something on this thread, after everything which has been queued before.
    /// </summary>
    /// <typeparam name="T">Type of the result.</typeparam>
    /// <param name="work">What to run. It must not wait for another evaluation, which could never start.</param>
    /// <param name="cancellationToken">Can only prevent the work from starting, it does not interrupt it.</param>
    /// <returns>A task with the result, or with the exception thrown by <paramref name="work"/>.</returns>
    public static Task<T> Run<T>(Func<T> work, CancellationToken cancellationToken)
    {
        const TaskCreationOptions options =
            // An application which blocks after awaiting an evaluation would otherwise block all contexts
            TaskCreationOptions.RunContinuationsAsynchronously |
            // llama.cpp calls the logger of the application, and a task which is started there does not belong on this thread either
            TaskCreationOptions.HideScheduler |
            TaskCreationOptions.DenyChildAttach;

        return Task.Factory.StartNew(work, cancellationToken, options, _instance.Value);
    }

    /// <summary>
    /// Main loop of the thread, never returns.
    /// </summary>
    private void ExecuteQueue()
    {
        // Exceptions end up in the task, so they do not end this loop
        foreach (var task in _queue.GetConsumingEnumerable())
            TryExecuteTask(task);
    }

    /// <inheritdoc />
    protected override void QueueTask(Task task)
    {
        _queue.Add(task);
    }

    /// <inheritdoc />
    /// <remarks>
    /// Refuses all other threads. Otherwise somebody who blocks until an evaluation has finished would run it on their own thread, and that
    /// is what this class is there to prevent.
    /// </remarks>
    protected override bool TryExecuteTaskInline(Task task, bool taskWasPreviouslyQueued)
    {
        return Thread.CurrentThread == _thread && TryExecuteTask(task);
    }

    /// <inheritdoc />
    /// <remarks>Only used by debuggers.</remarks>
    protected override IEnumerable<Task> GetScheduledTasks()
    {
        return _queue.ToArray();
    }
}
