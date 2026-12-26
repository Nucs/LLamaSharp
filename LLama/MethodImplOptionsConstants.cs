using System.Runtime.CompilerServices;

namespace LLama;

/// <summary>
/// Names for options of <see cref="MethodImplAttribute"/> which do not exist in netstandard2.0.
/// </summary>
internal static class MethodImplOptionsConstants
{
    /// <summary>
    /// <c>MethodImplOptions.AggressiveOptimization</c>: the method is fully optimized before its first call. Normally .NET starts with
    /// unoptimized code and only replaces it after 30 calls and a pause of 100ms, which is too late for the first tokens of a process.
    /// </summary>
    /// <remarks>
    /// Use this for loops over the whole vocabulary, and measure the first calls as well as the later ones, because it is not free. Compiling
    /// the method takes longer, and it is never compiled again with what .NET has learned from running it. Filling a
    /// <see cref="LLama.Native.LLamaBatch"/> takes up to 25% longer with this option once a process is warm, so it is not used there.
    /// <para>
    /// It has no effect if the library is built without optimizations, as in the Debug configuration. Runtimes which do not know the
    /// option ignore it.
    /// </para>
    /// </remarks>
    public const MethodImplOptions Optimize = (MethodImplOptions)512;
}
