using System;
using LLama.Native;

namespace LLama.Sampling;

/// <summary>
/// A sampling pipeline which always selects the most likely token
/// </summary>
public class GreedySamplingPipeline
    : BaseSamplingPipeline
{
    /// <summary>
    /// Grammar to apply to constrain possible tokens
    /// </summary>
    public Grammar? Grammar { get; init; }

    /// <inheritdoc />
    protected override SafeLLamaSamplerChainHandle CreateChain(SafeLLamaContextHandle context)
    {
        var chain = SafeLLamaSamplerChainHandle.Create(LLamaSamplerChainParams.Default());

        if (Grammar != null)
            chain.AddGrammar(context.ModelHandle, Grammar.Gbnf, Grammar.Root);

        chain.AddGreedySampler();

        return chain;
    }

    /// <summary>
    /// Select the most likely token, or the most likely one which the grammar allows, and accept it.
    /// </summary>
    /// <remarks>
    /// The grammar is only checked against the whole vocabulary if it rejects the most likely token, which is rare once a model has
    /// picked up the format. Checking every token takes tens of milliseconds for a large vocabulary.
    /// </remarks>
    /// <param name="ctx">The context being sampled from.</param>
    /// <param name="index">Index of the logits to use, see <see cref="SafeLLamaContextHandle.GetLogitsIth"/>.</param>
    /// <returns>The selected token.</returns>
    /// <exception cref="ObjectDisposedException">Thrown if the context or its model has been disposed.</exception>
    /// <exception cref="LLama.Exceptions.GetLogitsInvalidIndexException">Thrown if there are no logits at <paramref name="index"/>.</exception>
    public override LLamaToken Sample(SafeLLamaContextHandle ctx, int index)
    {
        // A derived class may have changed the chain so that it no longer picks the most likely token
        if (ctx.UsesBackendSampling || GetType() != typeof(GreedySamplingPipeline))
            return base.Sample(ctx, index);

        Span<LLamaTokenData> best = stackalloc LLamaTokenData[1];
        if (TopLogits.Select(ctx.GetLogitsIth(index), best) == 1)
        {
            var token = best[0].ID;
            if (Grammar == null)
                return token;

            // If the grammar allows the most likely token then no other token can win, so there is no need to check any of them
            unsafe
            {
                fixed (LLamaTokenData* data = best)
                {
                    var candidate = LLamaTokenDataArrayNative.Create(data, 1, true);
                    Apply(ctx, ref candidate);
                }
            }

            // The grammar rejects a token by setting its logit to negative infinity
            if (!float.IsNegativeInfinity(best[0].Logit))
            {
                Accept(token);
                return token;
            }
        }

        return base.Sample(ctx, index);
    }
}