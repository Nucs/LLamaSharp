using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.IO.MemoryMappedFiles;
using System.Text;
using System.Threading;
using System.Threading.Tasks;
using LLama.Abstractions;
using LLama.Native;
using Microsoft.Extensions.Logging;

namespace LLama
{
    /// <summary>
    /// A llama_context, which holds all the context required to interact with a model
    /// </summary>
    public sealed class LLamaContext
        : IDisposable
    {
        private readonly ILogger? _logger;

        // Decides where evaluations run. Never changes, and unlike the model it can be read after this context has been disposed.
        private readonly bool _runsOnCpu;

        /// <summary>
        /// Total number of tokens in the context
        /// </summary>
        public uint ContextSize => NativeHandle.ContextSize;

        /// <summary>
        /// Dimension of embedding vectors
        /// </summary>
        public int EmbeddingSize => NativeHandle.EmbeddingSize;

        /// <summary>
        /// The context params set for this context
        /// </summary>
        public IContextParams Params { get; }

        /// <summary>
        /// The native handle, which is used to be passed to the native APIs
        /// </summary>
        /// <remarks>Be careful how you use this!</remarks>
        public SafeLLamaContextHandle NativeHandle { get; }

        /// <summary>
        /// The encoding set for this model to deal with text input.
        /// </summary>
        public Encoding Encoding { get; }

        /// <summary>
        /// Get or set the number of threads to use for generation
        /// </summary>
        public int GenerationThreads
        {
            get => NativeHandle.GenerationThreads;
            set => NativeHandle.GenerationThreads = value;
        }

        /// <summary>
        /// Get or set the number of threads to use for batch processing
        /// </summary>
        public int BatchThreads
        {
            get => NativeHandle.BatchThreads;
            set => NativeHandle.BatchThreads = value;
        }

        /// <summary>
        /// Get the maximum batch size for this context
        /// </summary>
        public uint BatchSize => NativeHandle.BatchSize;

        /// <summary>
        /// Get the special tokens for the model associated with this context
        /// </summary>
        public SafeLlamaModelHandle.Vocabulary Vocab { get; }

        /// <summary>
        /// Create a new LLamaContext for the given LLamaWeights
        /// </summary>
        /// <param name="model">The weights to create a context for.</param>
        /// <param name="params">The parameters for the context. The context size and <see cref="IContextParams.OutputsMax"/> decide how much memory it takes.</param>
        /// <param name="logger">Logger for this context.</param>
        /// <exception cref="ObjectDisposedException">Thrown if the weights have been disposed.</exception>
        /// <exception cref="LLama.Exceptions.RuntimeError">Thrown if llama.cpp cannot create the context, usually because there is not enough memory.</exception>
        public LLamaContext(LLamaWeights model, IContextParams @params, ILogger? logger = null)
            : this(model, @params, ToNativeParams(@params), logger)
        {
        }

        /// <summary>
        /// Create a new LLamaContext for a single purpose, which allows it to use native parameters that would not suit every use of a
        /// context (for example reserving memory for fewer outputs).
        /// </summary>
        /// <param name="model">The weights to create a context for.</param>
        /// <param name="params">The parameters which were asked for. <see cref="Params"/> returns these, not the adjusted ones.</param>
        /// <param name="nativeParams">The parameters which llama.cpp gets, normally <paramref name="params"/> with a few changes.</param>
        /// <param name="logger">Logger for this context.</param>
        /// <exception cref="ObjectDisposedException">Thrown if the weights have been disposed.</exception>
        /// <exception cref="LLama.Exceptions.RuntimeError">Thrown if llama.cpp cannot create the context, usually because there is not enough memory.</exception>
        internal LLamaContext(LLamaWeights model, IContextParams @params, LLamaContextParams nativeParams, ILogger? logger)
        {
            if (model.NativeHandle.IsClosed)
                throw new ObjectDisposedException("Cannot create context, model weights have been disposed");

            Params = @params;

            _logger = logger;
            Encoding = @params.Encoding;

            NativeHandle = SafeLLamaContextHandle.Create(model.NativeHandle, nativeParams);
            _runsOnCpu = model.NativeHandle.RunsOnCpu;

            Vocab = model.Vocab;
        }

        /// <summary>
        /// Convert the parameters inside of an expression, which a constructor initializer needs.
        /// </summary>
        /// <param name="params">The parameters to convert.</param>
        /// <returns>The equivalent parameters for llama.cpp.</returns>
        private static LLamaContextParams ToNativeParams(IContextParams @params)
        {
            @params.ToLlamaContextParams(out var result);
            return result;
        }

        /// <summary>
        /// Tokenize a string.
        /// </summary>
        /// <param name="text"></param>
        /// <param name="addBos">Whether to add a bos to the text.</param>
        /// <param name="special">Allow tokenizing special and/or control tokens which otherwise are not exposed and treated as plaintext.</param>
        /// <returns></returns>
        public LLamaToken[] Tokenize(string text, bool addBos = true, bool special = false)
        {
            return NativeHandle.Tokenize(text, addBos, special, Encoding);
        }

        /// <summary>
        /// Detokenize the tokens to text.
        /// </summary>
        /// <param name="tokens"></param>
        /// <returns></returns>
        [Obsolete("Use a `StreamingTokenDecoder` instead")]
        public string DeTokenize(IReadOnlyList<LLamaToken> tokens)
        {
            // Do **not** use this method as an example of how to correctly use the StreamingTokenDecoder!
            // It should be kept around for the entire time you are decoding one stream of tokens.

            var decoder = new StreamingTokenDecoder(this);
            decoder.AddRange(tokens);
            return decoder.Read();
        }

        #region state load/save
        /// <summary>
        /// Save the state to specified path.
        /// </summary>
        /// <param name="filename"></param>
        public void SaveState(string filename)
        {
            // Delete that file before overwriting it
            if (File.Exists(filename))
                File.Delete(filename);

            // Get the exact size of the state
            var stateSize = NativeHandle.GetStateSize();

            // Map the file and write the bytes directly to it. This saves copying the bytes into a C# array
            nuint writtenBytes;
            using (var file = MemoryMappedFile.CreateFromFile(filename, FileMode.Create, null, checked((long)stateSize)))
            using (var view = file.CreateViewAccessor(0, checked((long)stateSize)))
            {
                unsafe
                {
                    byte* ptr = null;
                    view.SafeMemoryMappedViewHandle.AcquirePointer(ref ptr);
                    try
                    {
                        writtenBytes = NativeHandle.GetState(ptr, stateSize);
                    }
                    finally
                    {
                        view.SafeMemoryMappedViewHandle.ReleasePointer();
                    }
                }
            }

            Debug.Assert(stateSize == writtenBytes, $"Expected to write {stateSize} bytes, but actually wrote {writtenBytes}");
        }

        /// <summary>
        /// Save the state of a particular sequence to specified path.
        /// </summary>
        /// <param name="filename"></param>
        /// <param name="sequence"></param>
        public void SaveState(string filename, LLamaSeqId sequence)
        {
            // Delete that file before overwriting it
            if (File.Exists(filename))
                File.Delete(filename);

            // Get the exact size of the state
            var stateSize = NativeHandle.GetStateSize(sequence);

            // Map the file and write the bytes directly to it. This saves copying the bytes into a C# array
            nuint writtenBytes;
            using (var file = MemoryMappedFile.CreateFromFile(filename, FileMode.Create, null, checked((long)stateSize)))
            using (var view = file.CreateViewAccessor(0, checked((long)stateSize)))
            {
                unsafe
                {
                    byte* ptr = null;
                    view.SafeMemoryMappedViewHandle.AcquirePointer(ref ptr);
                    try
                    {
                        writtenBytes = NativeHandle.GetState(ptr, stateSize, sequence);
                    }
                    finally
                    {
                        view.SafeMemoryMappedViewHandle.ReleasePointer();
                    }
                }
            }

            Debug.Assert(stateSize == writtenBytes, $"Expected to write {stateSize} bytes, but actually wrote {writtenBytes}");
        }

        /// <summary>
        /// Get the state data as an opaque handle, which can be loaded later using <see cref="LoadState(State)"/>
        /// </summary>
        /// <remarks>Use <see cref="SaveState(string)"/> if you intend to save this state to disk.</remarks>
        /// <returns></returns>
        public State GetState()
        {
            var stateSize = NativeHandle.GetStateSize();

            // Allocate a chunk of memory large enough to hold the entire state
            var memory = Marshal.AllocHGlobal((nint)stateSize);
            try
            {
                // Copy the state data into memory
                nuint actualSize;
                unsafe
                {
                    actualSize = NativeHandle.GetState((byte*)memory, stateSize);
                }

                Debug.Assert(actualSize == stateSize);

                // Wrap memory in a "state"
                var state = new State(memory, actualSize);

                // Set memory to zero, to prevent it being freed in finally block
                memory = IntPtr.Zero;

                return state;
            }
            finally
            {
                if (memory != IntPtr.Zero)
                    Marshal.FreeHGlobal(memory);
            }
        }

        /// <summary>
        /// Get the state data as an opaque handle, which can be loaded later using <see cref="LoadState(State)"/>
        /// </summary>
        /// <remarks>Use <see cref="SaveState(string, LLamaSeqId)"/> if you intend to save this state to disk.</remarks>
        /// <returns></returns>
        public SequenceState GetState(LLamaSeqId sequence)
        {
            var stateSize = NativeHandle.GetStateSize(sequence);

            // Allocate a chunk of memory large enough to hold the entire state
            var memory = Marshal.AllocHGlobal((nint)stateSize);
            try
            {
                // Copy the state data into memory, discover the actual size required
                nuint actualSize;
                unsafe
                {
                    actualSize = NativeHandle.GetState((byte*)memory, stateSize, sequence);
                }

                Debug.Assert(actualSize == stateSize);

                // Wrap memory in a "state"
                var state = new SequenceState(memory, actualSize);

                // Set memory to zero, to prevent it being freed in finally block
                memory = IntPtr.Zero;

                return state;
            }
            finally
            {
                if (memory != IntPtr.Zero)
                    Marshal.FreeHGlobal(memory);
            }
        }

        /// <summary>
        /// Load the state from specified path.
        /// </summary>
        /// <param name="filename"></param>
        public void LoadState(string filename)
        {
            // Map state file into memory and pass that pointer directly to `llama_set_state_data` to load from
            using (var file = MemoryMappedFile.CreateFromFile(filename, FileMode.Open, null))
            using (var view = file.CreateViewAccessor())
            {
                unsafe
                {
                    byte* ptr = null;
                    view.SafeMemoryMappedViewHandle.AcquirePointer(ref ptr);
                    try
                    {
                        NativeHandle.SetState(ptr, (nuint)view.SafeMemoryMappedViewHandle.ByteLength);
                    }
                    finally
                    {
                        view.SafeMemoryMappedViewHandle.ReleasePointer();
                    }
                }
            }
        }

        /// <summary>
        /// Load the state from specified path into a particular sequence
        /// </summary>
        /// <param name="filename"></param>
        /// <param name="sequence"></param>
        public void LoadState(string filename, LLamaSeqId sequence)
        {
            // Map state file into memory and pass that pointer directly to `llama_set_state_data` to load from
            using (var file = MemoryMappedFile.CreateFromFile(filename, FileMode.Open, null))
            using (var view = file.CreateViewAccessor())
            {
                unsafe
                {
                    byte* ptr = null;
                    view.SafeMemoryMappedViewHandle.AcquirePointer(ref ptr);
                    try
                    {
                        NativeHandle.SetState(ptr, (nuint)view.SafeMemoryMappedViewHandle.ByteLength, sequence);
                    }
                    finally
                    {
                        view.SafeMemoryMappedViewHandle.ReleasePointer();
                    }
                }
            }
        }

        /// <summary>
        /// Load the state from memory.
        /// </summary>
        /// <param name="state"></param>
        public void LoadState(State state)
        {
            unsafe
            {
                NativeHandle.SetState((byte*)state.DangerousGetHandle(), state.Size);
            }
        }

        /// <summary>
        /// Load the state from memory into a particular sequence
        /// </summary>
        /// <param name="state"></param>
        /// <param name="sequence"></param>
        public void LoadState(SequenceState state, LLamaSeqId sequence)
        {
            unsafe
            {
                NativeHandle.SetState((byte*)state.DangerousGetHandle(), state.Size, sequence);
            }
        }
        #endregion

        #region eval overloads
        /// <summary>
        /// </summary>
        /// <param name="batch"></param>
        public EncodeResult Encode(LLamaBatch batch)
        {
            if (batch.TokenCount == 0)
                return 0;
            if (batch.TokenCount > BatchSize)
                throw new ArgumentException("Input contains more tokens than configured batch size", nameof(batch));

            return (EncodeResult)NativeHandle.Encode(batch);
        }

        /// <summary>
        /// Run the encoder on another thread.
        /// </summary>
        /// <remarks>
        /// The task completes when the outputs can be read. A GPU only starts its work here, and whoever reads an output first has to
        /// wait for the rest. That wait takes most of the time, so it also happens on the other thread instead of blocking the caller
        /// (which may be a UI thread).
        /// </remarks>
        /// <param name="batch">The tokens to encode. Do not modify this batch before the task has completed.</param>
        /// <param name="cancellationToken">Can only prevent the work from starting, it does not interrupt it.</param>
        /// <returns>A task with the result, anything but <see cref="EncodeResult.Ok"/> means that there are no outputs.</returns>
        /// <exception cref="ArgumentException">Thrown if the batch is larger than <see cref="BatchSize"/>, or than <see cref="IContextParams.OutputsMax"/>.</exception>
        /// <exception cref="OperationCanceledException">Thrown if the operation was cancelled before it started.</exception>
        public Task<EncodeResult> EncodeAsync(LLamaBatch batch, CancellationToken cancellationToken = default)
        {
            return EvaluateAsync(() =>
            {
                var result = Encode(batch);
                if (result == EncodeResult.Ok)
                    NativeHandle.WaitForOutputs();

                return result;
            }, cancellationToken);
        }

        /// <summary>
        /// </summary>
        /// <param name="batch"></param>
        public DecodeResult Decode(LLamaBatch batch)
        {
            if (batch.TokenCount == 0)
                return 0;
            if (batch.TokenCount > BatchSize)
                throw new ArgumentException("Input contains more tokens than configured batch size", nameof(batch));

            return (DecodeResult)NativeHandle.Decode(batch);
        }

        /// <summary>
        /// Decode a batch of tokens on another thread.
        /// </summary>
        /// <remarks>
        /// The task completes when the outputs can be read. A GPU only starts its work here, and whoever reads an output first has to
        /// wait for the rest. That wait takes most of the time, so it also happens on the other thread instead of blocking the caller
        /// (which may be a UI thread).
        /// </remarks>
        /// <param name="batch">The tokens to decode. Do not modify this batch before the task has completed.</param>
        /// <param name="cancellationToken">Can only prevent the work from starting, it does not interrupt it.</param>
        /// <returns>A task with the result, anything but <see cref="DecodeResult.Ok"/> means that there are no outputs.</returns>
        /// <exception cref="ArgumentException">Thrown if the batch is larger than <see cref="BatchSize"/>, or asks for more logits than <see cref="IContextParams.OutputsMax"/> allows.</exception>
        /// <exception cref="OperationCanceledException">Thrown if the operation was cancelled before it started.</exception>
        public Task<DecodeResult> DecodeAsync(LLamaBatch batch, CancellationToken cancellationToken = default)
        {
            return EvaluateAsync(() =>
            {
                var result = Decode(batch);

                // If there is nothing to read then there is nothing to wait for. This is the case for all but the last batch of a long
                // prompt, and several GPUs can work on consecutive batches at the same time.
                if (result == DecodeResult.Ok && batch.OutputCount > 0)
                    NativeHandle.WaitForOutputs();

                return result;
            }, cancellationToken);
        }

        /// <summary>
        /// </summary>
        /// <param name="batch"></param>
        public DecodeResult Decode(LLamaBatchEmbeddings batch)
        {
            if (batch.EmbeddingsCount == 0)
                return 0;
            if (batch.EmbeddingsCount > BatchSize)
                throw new ArgumentException("Input contains more tokens than configured batch size", nameof(batch));

            return (DecodeResult)NativeHandle.Decode(batch);
        }

        /// <summary>
        /// Decode a batch of embeddings on another thread.
        /// </summary>
        /// <remarks>
        /// The task completes when the outputs can be read. A GPU only starts its work here, and whoever reads an output first has to
        /// wait for the rest. That wait takes most of the time, so it also happens on the other thread instead of blocking the caller
        /// (which may be a UI thread).
        /// </remarks>
        /// <param name="batch">The embeddings to decode. Do not modify this batch before the task has completed.</param>
        /// <param name="cancellationToken">Can only prevent the work from starting, it does not interrupt it.</param>
        /// <returns>A task with the result, anything but <see cref="DecodeResult.Ok"/> means that there are no outputs.</returns>
        /// <exception cref="ArgumentException">Thrown if the batch is larger than <see cref="BatchSize"/>, or asks for more logits than <see cref="IContextParams.OutputsMax"/> allows.</exception>
        /// <exception cref="OperationCanceledException">Thrown if the operation was cancelled before it started.</exception>
        public Task<DecodeResult> DecodeAsync(LLamaBatchEmbeddings batch, CancellationToken cancellationToken = default)
        {
            return EvaluateAsync(() =>
            {
                var result = Decode(batch);

                // If there is nothing to read then there is nothing to wait for
                if (result == DecodeResult.Ok && batch.OutputCount > 0)
                    NativeHandle.WaitForOutputs();

                return result;
            }, cancellationToken);
        }

        /// <summary>
        /// Decode any number of tokens on another thread, one <see cref="BatchSize"/> at a time. Only the last token gets logits.
        /// </summary>
        /// <remarks>
        /// The task completes when the outputs can be read. A GPU only starts its work here, and whoever reads an output first has to
        /// wait for the rest. That wait takes most of the time, so it also happens on the other thread instead of blocking the caller
        /// (which may be a UI thread).
        /// </remarks>
        /// <param name="tokens">The tokens to decode. Do not modify this list before the task has completed.</param>
        /// <param name="id">The sequence to add the tokens to.</param>
        /// <param name="batch">
        /// Batch to submit the tokens with, its contents are replaced. Afterwards it contains the last tokens, so the logits are at index
        /// <c>batch.TokenCount - 1</c>.
        /// </param>
        /// <param name="n_past">Position of the first token.</param>
        /// <param name="cancellationToken">Can only prevent the work from starting, it does not interrupt it.</param>
        /// <returns>A tuple, containing the decode result, the number of tokens that have <b>not</b> been decoded yet and the total number of tokens that have been decoded.</returns>
        /// <exception cref="OperationCanceledException">Thrown if the operation was cancelled before it started.</exception>
        public Task<(DecodeResult, int, int)> DecodeAsync(List<LLamaToken> tokens, LLamaSeqId id, LLamaBatch batch, int n_past, CancellationToken cancellationToken = default)
        {
            return DecodeAsync(tokens, id, batch, n_past, true, cancellationToken);
        }

        /// <summary>
        /// Decode any number of tokens on another thread, for a caller who already knows whether the logits are going to be read.
        /// </summary>
        /// <remarks>
        /// Not waiting matters to everybody who submits a long prompt in several calls. The next batch can then be prepared while a GPU still
        /// works on this one, otherwise the GPU has nothing to do in between.
        /// </remarks>
        /// <param name="tokens">The tokens to decode. Do not modify this list before the task has completed.</param>
        /// <param name="id">The sequence to add the tokens to.</param>
        /// <param name="batch">
        /// Batch to submit the tokens with, its contents are replaced. Afterwards it contains the last tokens, so the logits are at index
        /// <c>batch.TokenCount - 1</c>.
        /// </param>
        /// <param name="n_past">Position of the first token.</param>
        /// <param name="waitForOutputs">
        /// Whether the task only completes when the logits can be read. Without it they can still be read, but the thread which does so has
        /// to wait for the GPU.
        /// </param>
        /// <param name="cancellationToken">Can only prevent the work from starting, it does not interrupt it.</param>
        /// <returns>A tuple, containing the decode result, the number of tokens that have <b>not</b> been decoded yet and the total number of tokens that have been decoded.</returns>
        /// <exception cref="OperationCanceledException">Thrown if the operation was cancelled before it started.</exception>
        internal Task<(DecodeResult, int, int)> DecodeAsync(List<LLamaToken> tokens, LLamaSeqId id, LLamaBatch batch, int n_past, bool waitForOutputs, CancellationToken cancellationToken)
        {
            return EvaluateAsync(() =>
            {
                var past = n_past;
                var res = NativeHandle.Decode(tokens, id, batch, ref past);

                // Without tokens nothing has been decoded, so there is nothing to wait for either
                if (waitForOutputs && res.Item1 == DecodeResult.Ok && tokens.Count > 0)
                    NativeHandle.WaitForOutputs();

                return (res.Item1, res.Item2, past);
            }, cancellationToken);
        }

        /// <summary>
        /// Run an evaluation on the thread which suits the model best, so that it never blocks the caller.
        /// </summary>
        /// <typeparam name="T">Type of the result.</typeparam>
        /// <param name="evaluation">Calls llama.cpp, and waits for the outputs if somebody is going to read them.</param>
        /// <param name="cancellationToken">Can only prevent the work from starting, it does not interrupt it.</param>
        /// <returns>A task with the result, or with the exception thrown by <paramref name="evaluation"/>.</returns>
        private Task<T> EvaluateAsync<T>(Func<T> evaluation, CancellationToken cancellationToken)
        {
            // Several evaluations at the same time are faster on the CPU if the same thread does all of them. A single conversation and
            // models on a GPU would only pay for the additional switch between threads.
            return _runsOnCpu && SafeLLamaContextHandle.IsEvaluating
                ? InferenceThread.Run(evaluation, cancellationToken)
                : Task.Run(evaluation, cancellationToken);
        }
        #endregion

        /// <inheritdoc />
        public void Dispose()
        {
            NativeHandle.Dispose();
        }

        /// <summary>
        /// The state of this context, which can be reloaded later
        /// </summary>
        public class State
            : SafeLLamaHandleBase
        {
            /// <summary>
            /// Get the size in bytes of this state object
            /// </summary>
            public nuint Size { get; }

            internal State(IntPtr memory, nuint size)
                : base(memory, true)
            {
                Size = size;
            }

            /// <inheritdoc />
            protected override bool ReleaseHandle()
            {
                Marshal.FreeHGlobal(handle);
                return true;
            }

            /// <summary>
            /// Write all the bytes of this state to the given stream
            /// </summary>
            /// <param name="stream"></param>
            public async Task SaveAsync(Stream stream)
            {
                UnmanagedMemoryStream from;
                unsafe
                {
                    var length = (long)Size;
                    from = new UnmanagedMemoryStream((byte*)handle.ToPointer(), length, length, FileAccess.Read);
                }
                await from.CopyToAsync(stream);
            }

            /// <summary>
            /// Write all the bytes of this state to the given stream
            /// </summary>
            /// <param name="stream"></param>
            public void Save(Stream stream)
            {
                UnmanagedMemoryStream from;
                unsafe
                {
                    var length = (long)Size;
                    from = new UnmanagedMemoryStream((byte*)handle.ToPointer(), length, length, FileAccess.Read);
                }
                from.CopyTo(stream);
            }

            /// <summary>
            /// Load a state from a stream
            /// </summary>
            /// <param name="stream"></param>
            /// <returns></returns>
            public static async Task<State> LoadAsync(Stream stream)
            {
                var memory = Marshal.AllocHGlobal((nint)stream.Length);
                var state = new State(memory, (nuint)stream.Length);

                UnmanagedMemoryStream dest;
                unsafe
                {
                    var length = stream.Length;
                    dest = new UnmanagedMemoryStream((byte*)memory.ToPointer(), length, length, FileAccess.Write);
                }
                await stream.CopyToAsync(dest);

                return state;
            }

            /// <summary>
            /// Load a state from a stream
            /// </summary>
            /// <param name="stream"></param>
            /// <returns></returns>
            public static State Load(Stream stream)
            {
                var memory = Marshal.AllocHGlobal((nint)stream.Length);
                var state = new State(memory, (nuint)stream.Length);

                UnmanagedMemoryStream dest;
                unsafe
                {
                    var length = stream.Length;
                    dest = new UnmanagedMemoryStream((byte*)memory.ToPointer(), length, length, FileAccess.Write);
                }
                stream.CopyTo(dest);

                return state;
            }
        }

        /// <summary>
        /// The state of a single sequence, which can be reloaded later
        /// </summary>
        public class SequenceState
            : SafeLLamaHandleBase
        {
            private readonly nuint _size;
            /// <summary>
            /// Get the size in bytes of this state object
            /// </summary>
            public nuint Size => _size;

            internal SequenceState(IntPtr memory, nuint size)
                : base(memory, true)
            {
                _size = size;
            }

            /// <inheritdoc />
            protected override bool ReleaseHandle()
            {
                Marshal.FreeHGlobal(handle);
                return true;
            }

            /// <summary>
            /// Copy bytes to a destination pointer.
            /// </summary>
            /// <param name="dst">Destination to write to</param>
            /// <param name="length">Length of the destination buffer</param>
            /// <param name="offset">Offset from start of src to start copying from</param>
            /// <returns>Number of bytes written to destination</returns>
            public unsafe ulong CopyTo(byte* dst, ulong length, ulong offset = 0)
            {
                var copy = Math.Min(length, _size - offset);

                var src = (byte*)DangerousGetHandle();
                src += offset;

                Buffer.MemoryCopy(src, dst, length, copy);
                return copy;
            }
        }
    }
}
