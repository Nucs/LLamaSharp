using System;
using System.Numerics;
using LLama.Native;

namespace LLama.Sampling;

/// <summary>
/// Finds the most likely tokens without copying the whole vocabulary first, which is what <c>llama_sampler_sample</c> does for every token.
/// </summary>
internal static class TopLogits
{
    /// <summary>
    /// Find the highest logits, most likely token first. For up to 128 tokens this is exactly the list of llama.cpp's top-k sampler.
    /// </summary>
    /// <remarks>
    /// Equal logits are common on some GPU backends, and their order decides which token a seed selects. So this is the algorithm of
    /// <c>std::partial_sort</c> (MSVC and libstdc++), which llama.cpp uses.
    /// </remarks>
    /// <param name="logits">One logit for every token of the vocabulary.</param>
    /// <param name="top">Receives the candidates. Must not be longer than <paramref name="logits"/>.</param>
    /// <exception cref="IndexOutOfRangeException">Thrown if there are fewer logits than candidates.</exception>
    public static void Select(ReadOnlySpan<float> logits, Span<LLamaTokenData> top)
    {
        // The least likely candidate is at the root of the heap, because that is the one to beat
        for (var i = 0; i < top.Length; i++)
            top[i] = new LLamaTokenData(i, logits[i], 0);
        for (var i = top.Length / 2 - 1; i >= 0; i--)
            Insert(top, i, top[i]);

        // Hardly any token beats it, so look at whole vectors and only check the tokens of those in which one does
        var vectors = MemoryMarshal.Cast<float, Vector<float>>(logits.Slice(top.Length));
        for (var v = 0; v <= vectors.Length; v++)
        {
            if (v < vectors.Length && Vector.LessThanOrEqualAll(vectors[v], new Vector<float>(top[0].Logit)))
                continue;

            // The last round is for the tokens which do not fill a vector
            var start = top.Length + v * Vector<float>.Count;
            for (var i = start; i < Math.Min(start + Vector<float>.Count, logits.Length); i++)
            {
                if (logits[i] > top[0].Logit)
                    Insert(top, 0, new LLamaTokenData(i, logits[i], 0));
            }
        }

        // Taking the root off the heap yields the candidates from least to most likely
        for (var end = top.Length - 1; end > 0; end--)
        {
            var last = top[end];
            top[end] = top[0];
            Insert(top.Slice(0, end), 0, last);
        }
    }

    /// <summary>
    /// Replace a candidate and restore the heap below it. Every comparison decides where equal logits end up, so keep them as they are.
    /// </summary>
    /// <param name="heap">Heap with the least likely candidate at the root.</param>
    /// <param name="index">The candidate to replace.</param>
    /// <param name="item">The new candidate.</param>
    private static void Insert(Span<LLamaTokenData> heap, int index, LLamaTokenData item)
    {
        // The free place moves all the way down along the least likely children
        var hole = index;
        for (var child = 2 * hole + 2; child <= heap.Length; child = 2 * hole + 2)
        {
            if (child == heap.Length || heap[child].Logit > heap[child - 1].Logit)
                child--;
            heap[hole] = heap[child];
            hole = child;
        }

        // Then the new candidate moves up from there
        for (var parent = (hole - 1) / 2; hole > index && heap[parent].Logit > item.Logit; parent = (hole - 1) / 2)
        {
            heap[hole] = heap[parent];
            hole = parent;
        }

        heap[hole] = item;
    }
}
