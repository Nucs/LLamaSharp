using LLama.Abstractions;
using LLama.Common;
using System;
using System.Collections.Generic;
using System.Linq;
using System.Runtime.CompilerServices;
using System.Threading;
using LLama.Exceptions;
using LLama.Extensions;
using LLama.Native;
using LLama.Transformers;
using Microsoft.Extensions.Logging;

namespace LLama
{
    /// <summary>
    /// This executor infer the input as one-time job. Previous inputs won't impact on the 
    /// response to current input.
    /// </summary>
    /// <remarks>
    /// Every call needs an empty context. Unless it is kept alive a new one is created for every call (and one more for every executor, so
    /// do not create an executor for every call). With a short prompt that takes longer than everything else before the first token: about
    /// 0.1s for a 1B model and 0.2s for a 3B model on a desktop GPU.
    /// </remarks>
    public class StatelessExecutor
        : ILLamaExecutor, IDisposable
    {
        private readonly LLamaWeights _weights;
        private readonly IContextParams _params;
        private readonly ILogger? _logger;
        private readonly bool _keepContextAlive;

        /// <summary>
        /// The context which the next call can use, always null unless contexts are kept alive. A call takes it out of here while it is
        /// running, so calls which overlap never share a context.
        /// </summary>
        private LLamaContext? _idleContext;

        /// <summary>
        /// One if this executor has been disposed, otherwise zero.
        /// </summary>
        private int _disposed;

        /// <inheritdoc />
        public bool IsMultiModal => false;

        /// <inheritdoc />
        public MtmdWeights? ClipModel => default;

        /// <inheritdoc />
        public List<SafeMtmdEmbed> Embeds { get; }

        /// <summary>
        /// The context used by the executor when running the inference.
        /// </summary>
        /// <remarks>
        /// This is the context of the call which was started last. It belongs to the executor: do not dispose it, and do not rely on it
        /// after the call has finished, because that either disposes it or makes it available to the next call.
        /// </remarks>
        public LLamaContext Context { get; private set; }

        /// <summary>
        /// If true, applies the default template to the prompt as defined in the rules for <a href="https://github.com/ggerganov/llama.cpp/wiki/Templates-supported-by-llama_chat_apply_template">llama_chat_apply_template</a> template.  
        /// </summary>
        public bool ApplyTemplate { get; init; }
        
        /// <summary>
        /// The system message to use with the prompt. Only used when <see cref="ApplyTemplate" /> is true.
        /// </summary>
        public string? SystemMessage { get; init; }

        
        /// <summary>
        /// Create a new stateless executor which will use the given model.
        /// The underlying <see cref="LLamaContext"/> is disposed between calls to reduce memory usage.
        /// </summary>
        /// <param name="weights">The model to use, it has to stay loaded for as long as this executor is used.</param>
        /// <param name="params">The parameters of the context for every call.</param>
        /// <param name="logger">Logger for this executor and its contexts.</param>
        /// <exception cref="ObjectDisposedException">Thrown if the weights have been disposed.</exception>
        /// <exception cref="RuntimeError">Thrown if a context cannot be created with these parameters.</exception>
        public StatelessExecutor(LLamaWeights weights, IContextParams @params, ILogger? logger = null)
            : this(weights, @params, keepContextAlive: false, logger)
        {
        }

        /// <summary>
        /// Create a new stateless executor which will use the given model
        /// </summary>
        /// <param name="weights">The model to use, it has to stay loaded for as long as this executor is used.</param>
        /// <param name="params">The parameters of the context for every call.</param>
        /// <param name="keepContextAlive">
        /// If <c>true</c>, keeps one <see cref="LLamaContext"/> allocated for the lifetime of this executor, so that calls do not have to
        /// create one before they can start. The responses are the same, but the memory is only released by disposing this executor.
        /// If <c>false</c>, disposes the context between calls to reduce memory usage.
        /// </param>
        /// <param name="logger">Logger for this executor and its contexts.</param>
        /// <exception cref="ObjectDisposedException">Thrown if the weights have been disposed.</exception>
        /// <exception cref="RuntimeError">Thrown if a context cannot be created with these parameters.</exception>
        public StatelessExecutor(LLamaWeights weights, IContextParams @params, bool keepContextAlive, ILogger? logger = null)
        {
            Embeds = [ ];
            _weights = weights;
            _params = @params;
            _logger = logger;
            _keepContextAlive = keepContextAlive;

            // Creating a context now reports invalid parameters or a lack of memory here, instead of in the middle of the first call
            Context = CreateContext();
            if (_keepContextAlive)
                _idleContext = Context;
            else
                Context.Dispose();
        }

        /// <summary>
        /// Release the context which was kept alive. This is not needed if contexts are not kept alive, because every call disposes its own.
        /// </summary>
        /// <remarks>A call which is still running is not interrupted, it disposes its context when it finishes.</remarks>
        public void Dispose()
        {
            // The order matters: a call which finishes from now on sees that nobody will come back for its context
            Volatile.Write(ref _disposed, 1);
            Interlocked.Exchange(ref _idleContext, null)?.Dispose();
        }

        /// <summary>
        /// Create a context which is good for what this executor does, but not for every use of a context.
        /// </summary>
        /// <returns>A new context with an empty memory.</returns>
        /// <exception cref="ObjectDisposedException">Thrown if the weights have been disposed.</exception>
        /// <exception cref="RuntimeError">Thrown if llama.cpp cannot create the context.</exception>
        private LLamaContext CreateContext()
        {
            _params.ToLlamaContextParams(out var nativeParams);

            // This executor only ever samples from the last token of a batch. By default a context reserves memory for the logits of every
            // token in a batch, which is 200MB for a vocabulary of 128k tokens. On a GPU it takes about 0.1s to create that, to use it for
            // the first time and to free it again. With embeddings enabled every token is an output, so there cannot be a limit then.
            if (nativeParams.n_outputs_max == 0 && !nativeParams.embeddings)
                nativeParams.n_outputs_max = Math.Max(nativeParams.n_seq_max, 1u);

            return new LLamaContext(_weights, _params, nativeParams, _logger);
        }

        /// <summary>
        /// Keep a context for the next call.
        /// </summary>
        /// <param name="context">A context which nobody is using any more.</param>
        /// <returns>False if the context is not needed, and the caller has to dispose it.</returns>
        private bool TryKeepContext(LLamaContext context)
        {
            // Calls which overlap each have a context, but there is only room for one
            if (Interlocked.CompareExchange(ref _idleContext, context, null) != null)
                return false;

            // This executor may have been disposed before the context was put back, and then nobody else is going to dispose it. If both
            // happen at the same time then only one of them gets the context.
            if (Volatile.Read(ref _disposed) != 0)
                Interlocked.Exchange(ref _idleContext, null)?.Dispose();

            return true;
        }

        /// <summary>
        /// Gives a single call the use of a context, and decides what happens to it when the call ends.
        /// </summary>
        private sealed class ContextLease
            : IDisposable
        {
            private readonly StatelessExecutor _executor;

            /// <summary>
            /// The context for this call. Its memory is empty, no matter whether it has been used before.
            /// </summary>
            public LLamaContext Context { get; }

            /// <summary>
            /// Whether the context may be used by another call. This is false unless it is set, so that a context is thrown away after any
            /// kind of error (the GPU may have been lost for example, and then every later call would fail as well).
            /// </summary>
            public bool IsReusable { get; set; }

            /// <summary>
            /// Take the context which was kept alive, or create one.
            /// </summary>
            /// <param name="executor">The executor to take the context from.</param>
            /// <exception cref="ObjectDisposedException">Thrown if the weights have been disposed.</exception>
            /// <exception cref="RuntimeError">Thrown if llama.cpp cannot create the context.</exception>
            public ContextLease(StatelessExecutor executor)
            {
                _executor = executor;

                var idle = Interlocked.Exchange(ref executor._idleContext, null);
                if (idle is { NativeHandle.IsClosed: false })
                {
                    // Forget the previous call. Wiping the data as well would be slow, and is not needed (see Dispose).
                    idle.NativeHandle.MemoryClear(false);
                    Context = idle;
                }
                else
                {
                    Context = executor.CreateContext();
                }
            }

            /// <summary>
            /// Keep the context for the next call if that is wanted and possible, otherwise dispose it.
            /// </summary>
            /// <exception cref="GetLogitsInvalidIndexException">
            /// Thrown if there are no logits, which takes a sampling pipeline that uses the context for something else. The context is disposed.
            /// </exception>
            public void Dispose()
            {
                var kept = false;
                try
                {
                    kept = _executor._keepContextAlive && IsReusable && !HasOverflowed() && _executor.TryKeepContext(Context);
                }
                finally
                {
                    // Also if looking at the context failed, because nobody else is going to dispose it
                    if (!kept)
                        Context.Dispose();
                }
            }

            /// <summary>
            /// Check for a numeric overflow, which leaves NaN in the memory. Cells which are not in use are masked by adding negative
            /// infinity, and that does not hide NaN, so one bad response would ruin all of the following ones.
            /// </summary>
            /// <returns>True if the last token has NaN logits, which is what NaN anywhere in the memory leads to.</returns>
            /// <exception cref="GetLogitsInvalidIndexException">Thrown if there are no logits.</exception>
            private bool HasOverflowed()
            {
                return float.IsNaN(Context.NativeHandle.GetLogitsIth(-1)[0]);
            }
        }


        /// <inheritdoc />
        /// <remarks>
        /// Stopping the enumeration early is fine, the context is released (or kept for the next call) as usual. Calls should only overlap if
        /// contexts are kept alive: every call then gets its own context, and only one of them is kept. Otherwise starting a call disposes
        /// the context of the previous one.
        /// </remarks>
        /// <exception cref="ObjectDisposedException">Thrown if this executor or the weights have been disposed.</exception>
        /// <exception cref="ArgumentException">Thrown if there are no tokens in the prompt.</exception>
        /// <exception cref="ArgumentOutOfRangeException">Thrown if TokensKeep does not fit into the context.</exception>
        /// <exception cref="ContextOverflowException">Thrown if the context is full and the overflow strategy is to throw an exception.</exception>
        /// <exception cref="LLamaDecodeError">Thrown if llama.cpp fails to evaluate the prompt or a token.</exception>
        /// <exception cref="RuntimeError">Thrown if a context cannot be created.</exception>
        public async IAsyncEnumerable<string> InferAsync(string prompt, IInferenceParams? inferenceParams = null, [EnumeratorCancellation] CancellationToken cancellationToken = default)
        {
            if (Volatile.Read(ref _disposed) != 0)
                throw new ObjectDisposedException(nameof(StatelessExecutor));

            // Ensure the context from last time is disposed (it always should be)
            if (!_keepContextAlive && !Context.NativeHandle.IsClosed)
                Context.Dispose();

            // Get an inference context which will be disposed or kept for the next call when this method exits. From here on use this and not
            // the property, which another call can replace.
            using var lease = new ContextLease(this);
            var context = lease.Context;
            Context = context;

            // Reset the sampling pipeline (if there is one)
            inferenceParams?.SamplingPipeline.Reset();

            // Sanity check inference params
            inferenceParams ??= new InferenceParams();
            if (inferenceParams.TokensKeep > context.ContextSize)
                throw new ArgumentOutOfRangeException(nameof(inferenceParams), $"TokensKeep ({inferenceParams.TokensKeep}) cannot be larger than ContextSize ({context.ContextSize})");

            // Create decoders for the token stream
            var decoder = new StreamingTokenDecoder(context)
            {
                DecodeSpecialTokens = inferenceParams.DecodeSpecialTokens,
            };
            var antiprocessor = new AntipromptProcessor(inferenceParams.AntiPrompts);

            if (ApplyTemplate)
            {
                var template = new LLamaTemplate(_weights.NativeHandle) { AddAssistant = true };
                if (SystemMessage != null) template.Add("system", SystemMessage);

                template.Add("user", prompt);
                prompt = PromptTemplateTransformer.ToModelPrompt(template);
            }
            
            // Tokenize the prompt
            var tokens = context.Tokenize(prompt, special: true).ToList();

            // There would be nothing to sample from. A new context has no logits at all, and one which was kept alive still has the logits of
            // the previous call.
            if (tokens.Count == 0)
                throw new ArgumentException("The prompt does not contain any tokens", nameof(prompt));

            // Capture the initial prompt length
            var initialPromptLength = tokens.Count;

            // We must track the history of all tokens in this session in case we need to re-prefill the context
            var all_tokens = new List<LLamaToken>(tokens);

            // Evaluate the prompt, in chunks smaller than the max batch size
            var n_past = 0;
            var batch = new LLamaBatch();
            var (r, _, past) = await context.DecodeAsync(tokens, LLamaSeqId.Zero, batch, n_past);
            n_past = past;

            if (r != DecodeResult.Ok)
                throw new LLamaDecodeError(r);

            // Begin loop, evaluating one token at a time
            var maxTokens = inferenceParams.MaxTokens < 0 ? int.MaxValue : inferenceParams.MaxTokens;
            for(var i = 0; i < maxTokens && !cancellationToken.IsCancellationRequested; i++)
            {
                // Sample with the pipeline
                var id = inferenceParams.SamplingPipeline.Sample(context.NativeHandle, batch.TokenCount - 1);

                // Check if this token should end generation
                if (id.IsEndOfGeneration(_weights.Vocab))
                    break;

                // Decode this token into text
                decoder.Add(id);
                var decoded = decoder.Read();

                // The caller may stop here, which ends this method without an error
                lease.IsReusable = true;
                yield return decoded;
                lease.IsReusable = false;

                // Check if any of the antiprompts have been generated
                if (antiprocessor.Add(decoded))
                    break;

                // Evaluating the last token would only be needed to sample another one, so save the time (and do not run out of context for it)
                if (i == maxTokens - 1)
                    break;

                tokens.Clear();
                tokens.Add(id);

                // when run out of context
                if (n_past + tokens.Count >= context.ContextSize)
                {
                    if (inferenceParams.OverflowStrategy == ContextOverflowStrategy.ThrowException)
                    {
                        throw new ContextOverflowException();
                    }

                    var canAddBos = context.Vocab.ShouldAddBOS;
                    var tokensKeep = inferenceParams.TokensKeep;

                    // number of tokens to keep when resetting context
                    if (tokensKeep < 0 || tokensKeep > initialPromptLength)
                    {
                        tokensKeep = initialPromptLength;
                    }
                    else
                    {
                        tokensKeep += Convert.ToInt32(canAddBos);
                    }

                    var n_left = n_past - tokensKeep;

                    if (n_left <= 0)
                    {
                        throw new ArgumentOutOfRangeException(nameof(inferenceParams), "Cannot truncate context: TokensKeep exceeds or equals the current context size.");
                    }

                    // Safely calculate discard amount using our configured percentage
                    var percentage = Math.Max(0.01f, Math.Min(0.99f, inferenceParams.ContextTruncationPercentage));
                    var n_discard = (int)(n_left * percentage);

                    // Clamp between 1 and n_left
                    n_discard = Math.Max(1, Math.Min(n_discard, n_left));

                    if (context.NativeHandle.MemoryCanShift)
                    {
                        // Fast path: Attempt the fast native memory shift (works for standard models like Llama 2/3)
                        context.NativeHandle.MemorySequenceRemove(LLamaSeqId.Zero, tokensKeep, tokensKeep + n_discard);
                        context.NativeHandle.MemorySequenceAdd(LLamaSeqId.Zero, tokensKeep + n_discard, n_past, -n_discard);
                        n_past -= n_discard;
                        all_tokens.RemoveRange(tokensKeep, n_discard);
                    }
                    else
                    {
                        // Fallback: The model does not support native shifting (e.g., 2D RoPE models).
                        // We must clear the cache and perform a full context re-prefill.
                        _logger?.LogInformation("Model does not support native memory shifting. Falling back to context re-prefill.");

                        all_tokens.RemoveRange(tokensKeep, n_discard);

                        batch.Clear();
                        context.NativeHandle.MemoryClear();

                        var (rReprefill, _, pastReprefill) = await context.DecodeAsync(all_tokens, LLamaSeqId.Zero, batch, 0);
                        if (rReprefill != DecodeResult.Ok)
                            throw new LLamaDecodeError(rReprefill);

                        n_past = pastReprefill;
                    }
                }

                // Add the new token to our historical tracker
                all_tokens.Add(id);

                // Evaluate with this new token
                batch.Clear();
                batch.Add(id, n_past++, LLamaSeqId.Zero, true);
                var returnCode = await context.DecodeAsync(batch, cancellationToken);
                if (returnCode != 0)
                    throw new LLamaDecodeError(returnCode);
            }

            lease.IsReusable = true;
        }
    }
}
