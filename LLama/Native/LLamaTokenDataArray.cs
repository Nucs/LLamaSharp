using System;
using System.Collections.Generic;
using System.Numerics.Tensors;
using System.Runtime.CompilerServices;
using CommunityToolkit.HighPerformance.Buffers;

namespace LLama.Native
{
    /// <summary>
    /// Contains an array of LLamaTokenData, potentially sorted.
    /// </summary>
    public struct LLamaTokenDataArray
    {
        /// <summary>
        /// The LLamaTokenData
        /// </summary>
        public readonly Memory<LLamaTokenData> Data;

        /// <summary>
        /// Indicates if `data` is sorted by logits in descending order. If this is false the token data is in _no particular order_.
        /// </summary>
        public bool Sorted;

        /// <summary>
        /// Create a new LLamaTokenDataArray
        /// </summary>
        /// <param name="tokens"></param>
        /// <param name="isSorted"></param>
        public LLamaTokenDataArray(Memory<LLamaTokenData> tokens, bool isSorted = false)
        {
            Data = tokens;
            Sorted = isSorted;
        }

        /// <summary>
        /// Create a new LLamaTokenDataArray, copying the data from the given logits
        /// </summary>
        /// <param name="logits"></param>
        /// <returns></returns>
        public static LLamaTokenDataArray Create(ReadOnlySpan<float> logits)
        {
            return Create(logits, new LLamaTokenData[logits.Length]);
        }

        /// <summary>
        /// Create a new LLamaTokenDataArray, copying the data from the given logits into temporary memory. Use the same memory for every token,
        /// because a candidate takes 12 bytes and that is 1.5MB for a vocabulary of 128k tokens.
        /// </summary>
        /// <remarks>
        /// The memory must not be modified while this <see cref="LLamaTokenDataArray"/> is in use.
        /// <para>
        /// This is optimized before its first call, because it looks at the whole vocabulary for a single token. That saves up to a quarter of
        /// the time for the first calls of a process, and does not make later calls slower.
        /// </para>
        /// </remarks>
        /// <param name="logits">One logit for every token in the vocabulary, indexed by token ID.</param>
        /// <param name="buffer">Temporary memory which will be used to work on these logits. Must be at least as large as logits array</param>
        /// <returns>One candidate for every logit in the order of their token IDs, stored at the start of <paramref name="buffer"/>.</returns>
        /// <exception cref="ArgumentException">Thrown if <paramref name="buffer"/> is shorter than <paramref name="logits"/>.</exception>
        [MethodImpl(MethodImplOptionsConstants.Optimize)]
        public static LLamaTokenDataArray Create(ReadOnlySpan<float> logits, Memory<LLamaTokenData> buffer)
        {
            if (buffer.Length < logits.Length)
                throw new ArgumentException("temporary memory is shorter than logits span");

            // take a slice of the output buffer which is exactly the size we need.
            var candidates = buffer.Slice(0, logits.Length);
            var candidatesSpan = candidates.Span;

            for (var token = 0; token < logits.Length; token++)
                candidatesSpan[token] = new LLamaTokenData(token, logits[token], 0.0f);

            return new LLamaTokenDataArray(candidates);
        }

        /// <summary>
        /// Overwrite the logit values for all given tokens
        /// </summary>
        /// <param name="values">tuples of token and logit value to overwrite</param>
        public void OverwriteLogits(ReadOnlySpan<(LLamaToken token, float logit)> values)
        {
            if (values.Length == 0)
                return;

            var dataSpan = Data.Span;
            foreach (var (token, value) in values)
            {
                for (var i = 0; i < Data.Length; i++)
                {
                    if (dataSpan[i].ID == token)
                    {
                        dataSpan[i].Logit = value;
                        break;
                    }
                }
            }

            Sorted = false;
        }

        /// <summary>
        /// Sorts candidate tokens by their logits in descending order and calculate probabilities based on logits.
        /// </summary>
        public void Softmax()
        {
            var data = Data.Span;

            // Sort logits **descending**
            data.Sort(new LLamaTokenDataLogitComparerDescending());
            Sorted = true;

            // Calculate softmax. Using TensorPrimitives is very fast (it uses SIMD etc) and is
            // definitely correct! So just copy to a temp and use that.
            using var tempLogitsSpan = SpanOwner<float>.Allocate(data.Length);

            // Copy to temporary
            for (var i = 0; i < data.Length; i++)
                tempLogitsSpan.Span[i] = data[i].Logit;

            // Softmax
            TensorPrimitives.SoftMax(tempLogitsSpan.Span, tempLogitsSpan.Span);

            // Copy back
            for (var i = 0; i < data.Length; i++)
                data[i].Probability = tempLogitsSpan.Span[i];

        }

        private struct LLamaTokenDataLogitComparerDescending
            : IComparer<LLamaTokenData>
        {
            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public int Compare(LLamaTokenData x, LLamaTokenData y)
            {
                return y.Logit.CompareTo(x.Logit);
            }
        }
    }

    /// <summary>
    /// Contains a pointer to an array of LLamaTokenData which is pinned in memory.
    /// </summary>
    /// <remarks>C# equivalent of llama_token_data_array</remarks>
    [StructLayout(LayoutKind.Sequential)]
    public struct LLamaTokenDataArrayNative
    {
        /// <summary>
        /// A pointer to an array of LlamaTokenData
        /// </summary>
        /// <remarks>Memory must be pinned in place for all the time this LLamaTokenDataArrayNative is in use (i.e. `fixed` or `.Pin()`)</remarks>
        private unsafe LLamaTokenData* _data;

        /// <summary>
        /// Number of LLamaTokenData in the array
        /// </summary>
        private ulong _size;

        /// <summary>
        /// The index in the array (i.e. not the token id)
        /// </summary>
        private long _selected;

        private sbyte _sorted;

        /// <summary>
        /// A pointer to an array of LlamaTokenData
        /// </summary>
        public Span<LLamaTokenData> Data
        {
            get
            {
                unsafe
                {
                    return new Span<LLamaTokenData>(_data, checked((int)Size));
                }
            }
        }
        
        /// <summary>
        /// Indicates if the items in the array are sorted, so the most likely token is first
        /// </summary>
        public bool Sorted
        {
            get => Convert.ToBoolean(_sorted);
            set => _sorted = Convert.ToSByte(value);
        }

        /// <summary>
        /// The index of the selected token (i.e. <b>not the token id</b>)
        /// </summary>
        public long Selected
        {
            get => _selected;
            set => _selected = value;
        }

        /// <summary>
        /// Number of LLamaTokenData in the array. Set this to shrink the array
        /// </summary>
        public ulong Size
        {
            get => _size;
            set
            {
                if (value > _size)
                    throw new ArgumentOutOfRangeException(nameof(value), "Cannot set Size property to a larger value");
                _size = value;
            }
        }

        /// <summary>
        /// Create a new LLamaTokenDataArrayNative around the data in the LLamaTokenDataArray 
        /// </summary>
        /// <param name="array">Data source</param>
        /// <param name="native">Created native array</param>
        /// <returns>A memory handle, pinning the data in place until disposed</returns>
        public static MemoryHandle Create(LLamaTokenDataArray array, out LLamaTokenDataArrayNative native)
        {
            var handle = array.Data.Pin();

            unsafe
            {
                native = new LLamaTokenDataArrayNative
                {
                    _data = (LLamaTokenData*)handle.Pointer,
                    _size = (ulong)array.Data.Length,
                    Sorted = array.Sorted
                };
            }

            return handle;
        }

        /// <summary>
        /// Create a view over candidates which do not live on the GC heap or are already pinned, for example a <c>stackalloc</c> buffer.
        /// This takes no GC handle, but nothing keeps the memory alive: the view must not outlive it.
        /// </summary>
        /// <param name="data">First candidate.</param>
        /// <param name="count">Number of candidates.</param>
        /// <param name="sorted">
        /// Whether the most likely candidate comes first. Samplers trust this blindly, so passing true for unsorted candidates makes them
        /// keep the wrong tokens.
        /// </param>
        /// <returns>A view in which no token has been selected yet.</returns>
        internal static unsafe LLamaTokenDataArrayNative Create(LLamaTokenData* data, int count, bool sorted)
        {
            return new LLamaTokenDataArrayNative
            {
                _data = data,
                _size = (ulong)count,

                // The same starting point as llama_sampler_sample. If no sampler selects a token this is not a valid index, instead of
                // looking as if the first token had been selected.
                _selected = -1,
                Sorted = sorted
            };
        }
    }
}
