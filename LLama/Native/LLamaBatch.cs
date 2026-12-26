using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Linq;
using CommunityToolkit.HighPerformance.Buffers;

namespace LLama.Native;

/// <summary>
/// A batch allows submitting multiple tokens to multiple sequences simultaneously
/// </summary>
public class LLamaBatch
{
    private byte[] _logits;

    private LLamaToken[] _tokens;
    private LLamaPos[] _positions;

    private int[] _sequenceIdCount;
    private LLamaSeqId[][] _sequenceIds;
    private IntPtr[] _sequenceIdsPtrs;

    /// <summary>
    /// Keep a list of where logits can be sampled from
    /// </summary>
    private readonly List<(LLamaSeqId, int)> _logitPositions = new();

    /// <summary>
    /// Get the number of logit positions that will be generated from this batch
    /// </summary>
    internal int LogitPositionCount => _logitPositions.Count;

    /// <summary>
    /// The number of tokens which ask for logits. Unlike <see cref="LogitPositionCount"/> this counts a token once if it belongs to
    /// several sequences, which makes it the number of rows llama.cpp needs memory for.
    /// </summary>
    internal int OutputCount { get; private set; }

    /// <summary>
    /// The number of tokens in this batch
    /// </summary>
    public int TokenCount { get; private set; }

    /// <summary>
    /// Maximum number of tokens that can be added to this batch (automatically grows if exceeded)
    /// </summary>
    private int TokenCapacity { get; set; }

    /// <summary>
    /// Maximum number of sequences a token can be assigned to (automatically grows if exceeded)
    /// </summary>
    public int SequenceCapacity { get; private set; }

    /// <summary>
    /// Create a new batch for submitting inputs to llama.cpp
    /// </summary>
    public LLamaBatch()
    {
        // These can both be grown later, start off with reasonable numbers.
        const int tokensCapacity = 128;
        const int seqCapacity = 1;

        SequenceCapacity = seqCapacity;
        TokenCapacity = tokensCapacity;

        _logits = new byte[tokensCapacity];
        _tokens = new LLamaToken[tokensCapacity];
        _positions = new LLamaPos[tokensCapacity];

        _sequenceIdCount = new int[tokensCapacity];
        _sequenceIdsPtrs = new IntPtr[_sequenceIdCount.Length];

        _sequenceIds = new LLamaSeqId[tokensCapacity][];
        for (var i = 0; i < _sequenceIds.Length; i++)
            _sequenceIds[i] = new LLamaSeqId[SequenceCapacity];
    }

    #region grow
    private void GrowTokenCapacity()
    {
        var tokenCapacity = TokenCount * 2;
        TokenCapacity = tokenCapacity;

        Array.Resize(ref _logits, tokenCapacity);
        Array.Resize(ref _tokens, tokenCapacity);
        Array.Resize(ref _positions, tokenCapacity);

        Array.Resize(ref _sequenceIdCount, tokenCapacity);
        Array.Resize(ref _sequenceIdsPtrs, tokenCapacity);

        Array.Resize(ref _sequenceIds, tokenCapacity);
        for (var i = 0; i < _sequenceIds.Length; i++)
        {
            // Growing the array filled elements with null, temporarily violating the nullability contract!
            // ReSharper disable once NullCoalescingConditionIsAlwaysNotNullAccordingToAPIContract
            _sequenceIds[i] ??= new LLamaSeqId[SequenceCapacity];
        }
    }

    private void GrowMaxSequences(int atLeast)
    {
        var seqCapacity = Math.Max(SequenceCapacity * 2, atLeast);
        SequenceCapacity = seqCapacity;

        for (var i = 0; i < _sequenceIds.Length; i++)
            Array.Resize(ref _sequenceIds[i], SequenceCapacity);
    }
    #endregion

    /// <summary>
    /// Expose this batch to llama.cpp without copying it. The native view points straight into the managed arrays, so it is
    /// only valid until the returned pins are disposed, and this batch must not be modified before then (growing it would
    /// replace the arrays which the view points at).
    /// </summary>
    /// <remarks>
    /// The cost depends on <see cref="TokenCount"/>, not on capacity: a batch which once held a long prompt stays cheap to
    /// submit when it is reused for single tokens.
    /// </remarks>
    /// <param name="batch">Native view of this batch.</param>
    /// <returns>The pins which keep the arrays in place, dispose this as soon as the native call returns.</returns>
    internal GroupDisposable ToNativeBatch(out LLamaNativeBatch batch)
    {
        // Sanity checking
#if DEBUG
        // Check every output logit position is generating logits for exactly one sequence
        foreach (var (seq, idx) in _logitPositions)
        {
            Debug.Assert(_logits[idx] != 0);
            Debug.Assert(_sequenceIdCount[idx] == 1);
            Debug.Assert(_sequenceIds[idx][0] == seq);
        }

        // Check every index, if it's generating logits it must be in the _logitPositions list. Otherwise it must not.
        for (var i = 0; i < _logits.Length; i++)
        {
            var actual = _logitPositions.Any(x => x.Item2 == i);
            var expected = _logits[i] != 0;
            Debug.Assert(actual == expected, $"Expected {actual} == {expected} @ index:{i}");
        }
#endif

        // This group holds all of the memory pins
        var group = new GroupDisposable();

        unsafe
        {
            batch = new LLamaNativeBatch
            {
                n_tokens = TokenCount,
                logits = (byte*)group.Add(_logits.AsMemory().Pin()).Pointer,

                n_seq_id = (int*)group.Add(_sequenceIdCount.AsMemory().Pin()).Pointer,
                pos = (LLamaPos*)group.Add(_positions.AsMemory().Pin()).Pointer,
                seq_id = (LLamaSeqId**)group.Add(_sequenceIdsPtrs.AsMemory().Pin()).Pointer,

                // embd is not currently supported, so this is always null!
                embd = null,

                // Note that if embd is **not null** then this will be null!
                tokens = (LLamaToken*)group.Add(_tokens.AsMemory().Pin()).Pointer,
            };

            // Create pointers to each of the arrays in turns. llama.cpp never looks past n_tokens, so the unused capacity is not
            // pinned. That matters because every pin is a GC handle: a batch grown by a 512 token prompt would otherwise take and
            // release 512 of them for every single token generated afterwards.
            for (var i = 0; i < TokenCount; i++)
                _sequenceIdsPtrs[i] = (IntPtr)group.Add(_sequenceIds[i].AsMemory().Pin()).Pointer;
        }

        return group;
    }

    #region add
    /// <summary>
    /// Add a single token to the batch at the same position in several sequences
    /// </summary>
    /// <remarks>https://github.com/ggerganov/llama.cpp/blob/ad939626577cd25b462e8026cc543efb71528472/common/common.cpp#L829C2-L829C2</remarks>
    /// <param name="token">The token to add</param>
    /// <param name="pos">The position to add it att</param>
    /// <param name="sequences">The set of sequences to add this token to</param>
    /// <param name="logits">Whether logits should be generated for this token</param>
    /// <returns>The index that the token was added at. Use this for GetLogitsIth</returns>
    public int Add(LLamaToken token, LLamaPos pos, ReadOnlySpan<LLamaSeqId> sequences, bool logits)
    {
        // Grow capacity as necessary
        if (TokenCount == TokenCapacity)
            GrowTokenCapacity();
        if (sequences.Length > SequenceCapacity)
            GrowMaxSequences(sequences.Length);

        // Add the items to the arrays
        _tokens[TokenCount] = token;
        _positions[TokenCount] = pos;
        _sequenceIdCount[TokenCount] = sequences.Length;
        for (var i = 0; i < sequences.Length; i++)
            _sequenceIds[TokenCount][i] = sequences[i];
        _logits[TokenCount] = Convert.ToByte(logits);

        // Store this position in the logits lookup if necessary
        if (logits)
        {
            OutputCount++;
            foreach (var sequence in sequences)
                _logitPositions.Add((sequence, TokenCount));
        }

        return TokenCount++;
    }

    /// <summary>
    /// Add a single token to the batch at the same position in several sequences
    /// </summary>
    /// <remarks>https://github.com/ggerganov/llama.cpp/blob/ad939626577cd25b462e8026cc543efb71528472/common/common.cpp#L829C2-L829C2</remarks>
    /// <param name="token">The token to add</param>
    /// <param name="pos">The position to add it att</param>
    /// <param name="sequences">The set of sequences to add this token to</param>
    /// <param name="logits"></param>
    /// <returns>The index that the token was added at. Use this for GetLogitsIth</returns>
    public int Add(LLamaToken token, LLamaPos pos, List<LLamaSeqId> sequences, bool logits)
    {
#if NET5_0_OR_GREATER
        var seqSpan = CollectionsMarshal.AsSpan(sequences);
        return Add(token, pos, seqSpan, logits);
#else
        // on netstandard2.0 we can't use CollectionsMarshal to get directly at the internal memory of
        // the list. Instead rent an array and copy the data into it. This avoids an allocation, but can't
        // avoid the copying.

        using var rented = SpanOwner<LLamaSeqId>.Allocate(sequences.Count);
        sequences.CopyTo(rented.Span);
        return Add(token, pos, rented.Span, logits);

#endif
    }

    /// <summary>
    /// Add a single token to the batch at a certain position for a single sequences
    /// </summary>
    /// <remarks>https://github.com/ggerganov/llama.cpp/blob/ad939626577cd25b462e8026cc543efb71528472/common/common.cpp#L829C2-L829C2</remarks>
    /// <param name="token">The token to add</param>
    /// <param name="pos">The position to add it att</param>
    /// <param name="sequence">The sequence to add this token to</param>
    /// <param name="logits"></param>
    /// <returns>The index that the token was added at. Use this for GetLogitsIth</returns>
    public int Add(LLamaToken token, LLamaPos pos, LLamaSeqId sequence, bool logits)
    {
        // Create a temporary span to contain 1 item without allocating
        Span<LLamaSeqId> sequences = stackalloc LLamaSeqId[1];
        sequences[0] = sequence;

        // Add it
        return Add(token, pos, sequences, logits);
    }

    /// <summary>
    /// Add a range of tokens to a single sequence, start at the given position.
    /// </summary>
    /// <param name="tokens">The tokens to add</param>
    /// <param name="start">The starting position to add tokens at</param>
    /// <param name="sequence">The sequence to add this token to</param>
    /// <param name="logitsLast">Whether the final token should generate logits</param>
    /// <returns>The index that the final token was added at. Use this for GetLogitsIth</returns>
    public int AddRange(ReadOnlySpan<LLamaToken> tokens, LLamaPos start, LLamaSeqId sequence, bool logitsLast)
    {
        var last = -1;
        for (var i = 0; i < tokens.Length; i++)
        {
            var logits = (i == tokens.Length - 1) & logitsLast;
            last = Add(tokens[i], start.Value + i, sequence, logits);
        }

        return last;
    }
    #endregion

    /// <summary>
    /// Empty this batch so it can be filled again. The capacity is kept, so clearing and refilling one batch is cheaper than
    /// creating a new one for every decode.
    /// </summary>
    /// <remarks>The cost depends on the number of tokens in the batch, not on its capacity.</remarks>
    public void Clear()
    {
        // Slots past TokenCount have not been written since they were last cleared, so they are already zero
        var used = TokenCount;
        TokenCount = 0;
        OutputCount = 0;

        _logitPositions.Clear();

        Array.Clear(_logits, 0, used);
        Array.Clear(_tokens, 0, used);
        Array.Clear(_positions, 0, used);
        Array.Clear(_sequenceIdsPtrs, 0, used);

        for (var i = 0; i < used; i++)
            Array.Clear(_sequenceIds[i], 0, _sequenceIds[i].Length);
    }

    /// <summary>
    /// Get the positions where logits can be sampled from
    /// </summary>
    /// <returns></returns>
    internal IReadOnlyList<(LLamaSeqId, int)> GetLogitPositions()
    {
        return _logitPositions;
    }
}