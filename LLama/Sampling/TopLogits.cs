using System;
using System.Numerics;
using System.Runtime.CompilerServices;
using LLama.Native;

namespace LLama.Sampling;

/// <summary>
/// Picks the most likely tokens straight out of the logits, so that a sampler chain only has to look at a short list of
/// candidates instead of the whole vocabulary.
/// </summary>
/// <remarks>
/// <c>llama_sampler_sample</c> starts by copying every logit into a 12 byte candidate, which is 1.5MB per token for a 128k
/// vocabulary, and a top-k stage then throws nearly all of them away. That was the largest per-token cost outside of the model
/// itself, and because sampling uses one core for one sequence at a time it grows with the number of sequences in a batch.
/// Scanning the logits in place avoids the copy.
/// </remarks>
internal static class TopLogits
{
    /// <summary>
    /// Longest list which should be selected. The list has to stay sorted while the vocabulary is scanned, so a longer one gains
    /// less, and callers keep the list on the stack (this is 6KB).
    /// </summary>
    public const int MaxCount = 512;

    /// <summary>
    /// <c>MethodImplOptions.AggressiveOptimization</c>, which has no name in netstandard2.0. Without it the first few dozen tokens
    /// of every process are scanned by code which has not been optimized yet, and that takes several times as long. Runtimes which
    /// do not know this flag ignore it.
    /// </summary>
    private const MethodImplOptions FullyOptimized = (MethodImplOptions)512;

    /// <summary>
    /// Find the highest logits and write them to <paramref name="top"/>, most likely token first.
    /// </summary>
    /// <remarks>
    /// This gives the same list as the top-k sampler of llama.cpp. For up to 128 tokens that includes the order of tokens with equal logits,
    /// and which of them get the last places. It is worth taking care of: some GPU backends calculate with so little precision that most
    /// lists of 40 tokens contain equal logits, and any other order would change the response to a given seed. llama.cpp uses
    /// <c>std::partial_sort</c>, so this is the algorithm of MSVC and libstdc++. On macOS and for longer lists the order of equal logits can
    /// differ. NaN is never selected.
    /// </remarks>
    /// <param name="logits">One logit for every token in the vocabulary, indexed by token ID.</param>
    /// <param name="top">Receives the candidates, its length is the number of tokens to look for.</param>
    /// <returns>
    /// The number of candidates written. This is less than the length of <paramref name="top"/> only if there are not enough logits
    /// which are not NaN, so zero means that the logits are unusable.
    /// </returns>
    public static int Select(ReadOnlySpan<float> logits, Span<LLamaTokenData> top)
    {
        // Start with whatever comes first. NaN compares false with everything, which would silently break the order of the heap.
        var count = 0;
        var next = 0;
        for (; next < logits.Length && count < top.Length; next++)
        {
            if (!float.IsNaN(logits[next]))
                top[count++] = new LLamaTokenData(next, logits[next], 0);
        }

        if (count == 0)
            return 0;
        top = top.Slice(0, count);

        // Keep the candidates in a heap with the _least_ likely one at the root, because that is the one which has to be compared with
        // every other logit, and the one to replace when a better token turns up.
        for (var i = count / 2 - 1; i >= 0; i--)
            Insert(top, i, top[i]);

        ReplaceWithBetter(logits, next, top);

        // Taking the root off the heap yields the candidates from least to most likely, so fill the list from the back
        for (var end = count - 1; end > 0; end--)
        {
            var last = top[end];
            top[end] = top[0];
            Insert(top.Slice(0, end), 0, last);
        }

        return count;
    }

    /// <summary>
    /// Offer all logits from <paramref name="start"/> onwards to the heap.
    /// </summary>
    /// <param name="logits">One logit for every token in the vocabulary.</param>
    /// <param name="start">First token which has not been offered to the heap yet.</param>
    /// <param name="heap">Heap of the best candidates so far, with the least likely one at the root. Must not be empty.</param>
    [MethodImpl(FullyOptimized)]
    private static void ReplaceWithBetter(ReadOnlySpan<float> logits, int start, Span<LLamaTokenData> heap)
    {
        // Once the heap holds a few good candidates almost nothing beats the worst of them. So test several vectors with a single
        // branch, and only look at individual logits when there is something to find.
        const int vectorsPerBlock = 4;
        var blockLength = vectorsPerBlock * Vector<float>.Count;

        var vectors = MemoryMarshal.Cast<float, Vector<float>>(logits.Slice(start));
        var worst = new Vector<float>(heap[0].Logit);
        for (var i = 0; i + vectorsPerBlock <= vectors.Length; i += vectorsPerBlock)
        {
            var better = Vector.GreaterThan(vectors[i], worst)
                       | Vector.GreaterThan(vectors[i + 1], worst)
                       | Vector.GreaterThan(vectors[i + 2], worst)
                       | Vector.GreaterThan(vectors[i + 3], worst);

            if (!Vector.EqualsAll(better, Vector<int>.Zero))
            {
                OfferEach(logits, start, start + blockLength, heap);
                worst = new Vector<float>(heap[0].Logit);
            }

            start += blockLength;
        }

        // Whatever did not fill a whole block
        OfferEach(logits, start, logits.Length, heap);
    }

    /// <summary>
    /// Offer a range of logits to the heap one at a time.
    /// </summary>
    /// <param name="logits">One logit for every token in the vocabulary.</param>
    /// <param name="start">First token to offer.</param>
    /// <param name="end">One past the last token to offer.</param>
    /// <param name="heap">Heap of the best candidates so far, with the least likely one at the root. Must not be empty.</param>
    [MethodImpl(FullyOptimized)]
    private static void OfferEach(ReadOnlySpan<float> logits, int start, int end, Span<LLamaTokenData> heap)
    {
        for (var token = start; token < end; token++)
        {
            // Merely being equal to the worst candidate is not enough to replace it, and NaN never is
            if (logits[token] > heap[0].Logit)
                Insert(heap, 0, new LLamaTokenData(token, logits[token], 0));
        }
    }

    /// <summary>
    /// Replace a candidate and restore the heap below it.
    /// </summary>
    /// <remarks>
    /// Every comparison here decides where equal logits end up, so keep them as they are: the second child is preferred over the first one,
    /// and a candidate moves up past its parent only if it is less likely.
    /// </remarks>
    /// <param name="heap">Heap with the least likely candidate at the root.</param>
    /// <param name="index">The candidate to replace. Everything below it has to be a valid heap already.</param>
    /// <param name="item">The candidate to put into the heap instead.</param>
    [MethodImpl(FullyOptimized)]
    private static void Insert(Span<LLamaTokenData> heap, int index, LLamaTokenData item)
    {
        // The place which is free moves all the way down, along the least likely children
        var hole = index;
        while (true)
        {
            var child = 2 * hole + 2;
            if (child > heap.Length)
                break;

            // The very last item can be the only child of its parent
            if (child == heap.Length || heap[child].Logit > heap[child - 1].Logit)
                child--;

            heap[hole] = heap[child];
            hole = child;
        }

        // Then the new candidate moves up from there. It rarely gets far, because most of the heap is made of leaves.
        while (hole > index)
        {
            var parent = (hole - 1) / 2;
            if (!(heap[parent].Logit > item.Logit))
                break;

            heap[hole] = heap[parent];
            hole = parent;
        }

        heap[hole] = item;
    }
}
