using LLama.Native;

namespace LLama.Unittest;

/// <summary>
/// Checks what llama.cpp gets to see of a batch. Only the part of a batch which is in use is pinned and cleared, so the interesting cases are
/// batches which have grown and batches which contained something else before.
/// </summary>
public sealed class LLamaBatchTests
{
    /// <summary>
    /// Fill the same batch several times. A long batch leaves unused capacity behind, and tokens in several sequences leave behind sequence
    /// IDs which must not show up in the next batch.
    /// </summary>
    [Fact]
    public void NativeViewOfReusedTokenBatch()
    {
        var batch = new LLamaBatch();
        AssertNativeView(batch, Fill(batch, 3, sequences: 1, logitsEvery: 1));
        AssertNativeView(batch, Fill(batch, 1000, sequences: 1, logitsEvery: 7));
        AssertNativeView(batch, Fill(batch, 1, sequences: 1, logitsEvery: 1));
        AssertNativeView(batch, Fill(batch, 300, sequences: 5, logitsEvery: 100));
        AssertNativeView(batch, Fill(batch, 2, sequences: 1, logitsEvery: 2));

        // Growing the number of sequences replaces the arrays of every token, also of the ones which are already in the batch
        var expected = Fill(batch, 3, sequences: 1, logitsEvery: 1);
        LLamaSeqId[] many = Enumerable.Range(0, 40).Select(i => (LLamaSeqId)i).ToArray();
        batch.Add(77, 3, many, false);
        AssertNativeView(batch, [.. expected, new Item(77, 3, many, false)]);
    }

    /// <summary>
    /// The same for embeddings, where positions with logits also used to pile up when a batch was reused.
    /// </summary>
    [Fact]
    public void NativeViewOfReusedEmbeddingsBatch()
    {
        const int dimensions = 3;
        var batch = new LLamaBatchEmbeddings(dimensions);

        foreach (var (count, sequences) in new[] { (3, 1), (500, 1), (1, 1), (200, 4), (2, 1) })
        {
            batch.Clear();
            var expected = new List<Item>();
            for (var i = 0; i < count; i++)
            {
                var ids = Enumerable.Range(0, 1 + i % sequences).Select(s => (LLamaSeqId)s).ToArray();
                Assert.Equal(i, batch.Add([i, i + 0.25f, i + 0.5f], i, ids, i % 3 == 0));
                expected.Add(new Item(i, i, ids, i % 3 == 0));
            }

            Assert.Equal(expected.Count(x => x.Logits), batch.OutputCount);
            Assert.Equal(expected.Where(x => x.Logits).Sum(x => x.Sequences.Length), batch.LogitPositionCount);

            using (batch.ToNativeBatch(out var native))
            {
                unsafe
                {
                    AssertNativeView(native, expected, checkTokens: false);
                    for (var i = 0; i < count * dimensions; i++)
                        Assert.Equal(i / dimensions + i % dimensions * 0.25f, native.embd[i]);
                }
            }
        }
    }

    /// <summary>
    /// One token of a batch as it was added.
    /// </summary>
    /// <param name="Token">The token.</param>
    /// <param name="Position">Its position.</param>
    /// <param name="Sequences">All sequences it belongs to.</param>
    /// <param name="Logits">Whether it asks for logits.</param>
    private sealed record Item(LLamaToken Token, LLamaPos Position, LLamaSeqId[] Sequences, bool Logits);

    /// <summary>
    /// Clear a batch and fill it with new tokens.
    /// </summary>
    /// <param name="batch">The batch to replace the contents of.</param>
    /// <param name="count">Number of tokens to add.</param>
    /// <param name="sequences">Tokens belong to one up to this many sequences.</param>
    /// <param name="logitsEvery">Ask for logits once per this many tokens.</param>
    /// <returns>What the batch should contain.</returns>
    private static List<Item> Fill(LLamaBatch batch, int count, int sequences, int logitsEvery)
    {
        batch.Clear();
        Assert.Equal((0, 0, 0), (batch.TokenCount, batch.OutputCount, batch.LogitPositionCount));

        var items = new List<Item>();
        for (var i = 0; i < count; i++)
        {
            var ids = Enumerable.Range(0, 1 + i % sequences).Select(s => (LLamaSeqId)(s * 2)).ToArray();
            var item = new Item(count * 10 + i, i + 5, ids, i % logitsEvery == 0);
            Assert.Equal(i, batch.Add(item.Token, item.Position, item.Sequences, item.Logits));
            items.Add(item);
        }

        return items;
    }

    /// <summary>
    /// Compare a batch with what was added to it, by reading the memory which llama.cpp would read.
    /// </summary>
    /// <param name="batch">The batch to check.</param>
    /// <param name="expected">What was added to it.</param>
    private static void AssertNativeView(LLamaBatch batch, List<Item> expected)
    {
        Assert.Equal(expected.Count(x => x.Logits), batch.OutputCount);
        Assert.Equal(expected.Where(x => x.Logits).Sum(x => x.Sequences.Length), batch.LogitPositionCount);

        using (batch.ToNativeBatch(out var native))
            AssertNativeView(native, expected, checkTokens: true);
    }

    /// <summary>
    /// Compare the native view of a batch with what was added to it.
    /// </summary>
    /// <param name="native">The native view, which has to be pinned.</param>
    /// <param name="expected">What was added to the batch.</param>
    /// <param name="checkTokens">Whether this is a batch of tokens, a batch of embeddings has none.</param>
    private static unsafe void AssertNativeView(LLamaNativeBatch native, List<Item> expected, bool checkTokens)
    {
        Assert.Equal(expected.Count, native.n_tokens);
        for (var i = 0; i < expected.Count; i++)
        {
            if (checkTokens)
                Assert.Equal(expected[i].Token, native.tokens[i]);
            Assert.Equal(expected[i].Position, native.pos[i]);
            Assert.Equal(expected[i].Logits ? 1 : 0, native.logits[i]);
            Assert.Equal(expected[i].Sequences, new ReadOnlySpan<LLamaSeqId>(native.seq_id[i], native.n_seq_id[i]).ToArray());
        }
    }
}
