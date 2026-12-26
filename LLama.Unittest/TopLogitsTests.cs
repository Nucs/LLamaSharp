using System.Numerics;
using LLama.Native;
using LLama.Sampling;

namespace LLama.Unittest;

/// <summary>
/// Compares the scan which finds the most likely tokens with sorting the whole vocabulary, and with the top-k sampler of llama.cpp.
/// </summary>
public sealed class TopLogitsTests
{
    /// <summary>
    /// Load the native library. Samplers do not do that on their own, and nothing else in this class needs a model.
    /// </summary>
    static TopLogitsTests()
    {
        NativeApi.llama_empty_call();
    }

    /// <summary>
    /// Sizes around the boundaries of the vectorized loop are where such a loop goes wrong, the last one is a real vocabulary.
    /// </summary>
    public static TheoryData<int> VocabularySizes()
    {
        var block = 4 * Vector<float>.Count;
        return [1, 2, 7, block - 1, block, block + 1, 2 * block + 3, 1000, 128256];
    }

    /// <summary>
    /// Random logits, with every length of the list which is relevant in practice (greedy, the default top-k, the default with penalties,
    /// the maximum) and lists which are longer than the vocabulary.
    /// </summary>
    /// <param name="vocabulary">Number of logits.</param>
    [Theory]
    [MemberData(nameof(VocabularySizes))]
    public void SelectsSameLogitsAsSorting(int vocabulary)
    {
        var random = new Random(vocabulary);
        foreach (var length in new[] { 1, 2, 3, 40, 104, TopLogits.MaxCount })
        {
            var logits = new float[vocabulary];
            for (var i = 0; i < logits.Length; i++)
                logits[i] = (float)(random.NextDouble() * 40 - 20);

            AssertSameAsSorting(logits, length);
        }
    }

    /// <summary>
    /// The number of candidates which get replaced depends entirely on the order of the logits. Ascending is the worst case because every
    /// token is better than all of the ones before it, and with descending logits nothing is ever replaced.
    /// </summary>
    [Fact]
    public void OrderOfLogitsDoesNotMatter()
    {
        var ascending = Enumerable.Range(0, 5000).Select(i => (float)i).ToArray();

        AssertSameAsSorting(ascending, 40);
        AssertSameAsSorting(ascending.Reverse().ToArray(), 40);
    }

    /// <summary>
    /// Equal logits have to be in the same order as they are after the top-k sampler of llama.cpp, or a seed would no longer give the same
    /// response. With four different values nearly all decisions are about equal logits. Half precision is what a GPU can produce.
    /// </summary>
    /// <param name="vocabulary">Number of logits.</param>
    [Theory]
    [MemberData(nameof(VocabularySizes))]
    public void EqualLogitsAreInSameOrderAsNative(int vocabulary)
    {
        var random = new Random(vocabulary);
        var logits = new float[vocabulary];
        foreach (var length in new[] { 1, 2, 3, 4, 5, 40, 41, 104, 128 })
        {
            for (var i = 0; i < logits.Length; i++)
                logits[i] = random.Next(4);
            AssertSameAsNative(logits, length);

            for (var i = 0; i < logits.Length; i++)
                logits[i] = (float)(Half)(random.NextDouble() * 40 - 20);
            AssertSameAsNative(logits, length);

            AssertSameAsNative(new float[vocabulary], length);
        }
    }

    /// <summary>
    /// Logits which have been masked out are ordinary values, they are just less likely than everything else.
    /// </summary>
    [Fact]
    public void InfiniteLogitsAreOrdered()
    {
        var logits = Enumerable.Repeat(float.NegativeInfinity, 500).ToArray();
        logits[123] = 1;
        logits[321] = float.PositiveInfinity;

        AssertSameAsSorting(logits, 1);
        AssertSameAsSorting(logits, 10);
        AssertSameAsNative(logits, 10);
    }

    /// <summary>
    /// NaN compares false with everything, so a single one in the wrong place could hide the best token. It must be skipped at the start
    /// (where candidates are not compared), in a vector and in the rest which does not fill a vector.
    /// </summary>
    [Fact]
    public void NaNIsNeverSelected()
    {
        var random = new Random(2);
        var logits = new float[1003];
        for (var i = 0; i < logits.Length; i++)
            logits[i] = i % 3 == 0 || i > 990 ? float.NaN : (float)random.NextDouble();

        AssertSameAsSorting(logits, 1);
        AssertSameAsSorting(logits, 40);
        AssertSameAsSorting(logits, 512);
        AssertSameAsSorting(logits, 1000);
    }

    /// <summary>
    /// Without a usable logit there is nothing to select, which callers have to be able to detect.
    /// </summary>
    [Fact]
    public void NothingToSelect()
    {
        Assert.Equal(0, TopLogits.Select([], new LLamaTokenData[5]));
        Assert.Equal(0, TopLogits.Select([1, 2, 3], []));
        Assert.Equal(0, TopLogits.Select(Enumerable.Repeat(float.NaN, 100).ToArray(), new LLamaTokenData[5]));
    }

    /// <summary>
    /// Select tokens and compare them with what the top-k sampler of llama.cpp makes of the whole vocabulary.
    /// </summary>
    /// <param name="logits">One logit for every token.</param>
    /// <param name="length">Number of tokens to look for.</param>
    private static void AssertSameAsNative(float[] logits, int length)
    {
        using var chain = SafeLLamaSamplerChainHandle.Create(LLamaSamplerChainParams.Default());
        chain.AddTopK(length);
        using var pin = LLamaTokenDataArrayNative.Create(LLamaTokenDataArray.Create(logits), out var native);
        chain.Apply(ref native);
        var expected = native.Data.ToArray();

        var actual = Select(logits, length);

        Assert.Equal(expected.Select(x => x.Logit), actual.Select(x => x.Logit));

        // The standard library which comes with macOS has another algorithm, so equal logits are in another order there
        if (!OperatingSystem.IsMacOS())
            Assert.Equal(expected.Select(x => x.ID), actual.Select(x => x.ID));
    }

    /// <summary>
    /// Select tokens and compare their logits with the start of the sorted vocabulary.
    /// </summary>
    /// <param name="logits">One logit for every token.</param>
    /// <param name="length">Number of tokens to look for.</param>
    private static void AssertSameAsSorting(float[] logits, int length)
    {
        var expected = logits.Where(x => !float.IsNaN(x)).OrderByDescending(x => x).Take(length);

        var actual = Select(logits, length);

        // Which one of several tokens with the same logit gets selected is not for sorting to decide, but each of them only once
        Assert.Equal(expected, actual.Select(x => x.Logit));
        Assert.All(actual, x => Assert.Equal(logits[(int)x.ID], x.Logit));
        Assert.Equal(actual.Length, actual.Select(x => x.ID).Distinct().Count());
    }

    /// <summary>
    /// Run the code under test.
    /// </summary>
    /// <param name="logits">One logit for every token.</param>
    /// <param name="length">Number of tokens to look for.</param>
    /// <returns>The tokens which were found.</returns>
    private static LLamaTokenData[] Select(float[] logits, int length)
    {
        var top = new LLamaTokenData[length];
        return top[..TopLogits.Select(logits, top)];
    }
}
