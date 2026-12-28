namespace Glacier.LittleBit.Training;

using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Text.Json;
using Glacier.LittleBit.Gpu;
using Glacier.LittleBit.IO;
using Glacier.LittleBit.Runtime;
using Glacier.Quant.Evaluation;

public enum EvalSuiteKind
{
    All = 0,
    Perplexity = 1,
    Coding = 2,
    Instruct = 3
}

public sealed record EvalPromptCase(
    string Id,
    EvalSuiteKind Category,
    string Prompt,
    string? SystemPrompt,
    string[] ExpectedAnySubstrings,
    string[] ForbiddenSubstrings,
    bool RequireJsonObject = false,
    bool RequireCodeBlockOrSyntax = false);

public sealed record ModelEvalOptions
{
    public EvalSuiteKind Suite { get; init; } = EvalSuiteKind.All;
    public string? DeviceQuery { get; init; }
    public int MaxSeqLen { get; init; } = 2048;
    public KvCacheMode KvMode { get; init; } = KvCacheMode.Fp16;
    public int MaxEvalTokens { get; init; } = 512;
    public int MaxGenerateTokens { get; init; } = 128;
    public int Seed { get; init; } = 42;
    public IReadOnlyList<string>? CustomPerplexityTexts { get; init; }
    public IReadOnlyList<EvalPromptCase>? CustomPrompts { get; init; }
    public long MaxReferenceCacheBytes { get; init; } = 4_000_000_000L;
    public bool ComputeSourceComparison { get; init; } = true;
}

public sealed record PerplexityReport(
    double GltbPerplexity,
    double GltbMeanNll,
    int EvaluatedTokens,
    double? SourcePerplexity,
    double? SourceMeanNll,
    double? MeanLogitKl,
    double? Top1Agreement);

public sealed record PromptEvalItemResult(
    string Id,
    EvalSuiteKind Category,
    bool GltbPassed,
    double GltbScore,
    double GltbRepetitionRate,
    string GltbOutput,
    bool? SourcePassed,
    double? SourceScore,
    string? SourceOutput);

public sealed record ModelEvalReport(
    string GltbPath,
    string? SourcePath,
    PerplexityReport? Perplexity,
    IReadOnlyList<PromptEvalItemResult> PromptResults,
    double GltbPassRate,
    double? SourcePassRate,
    double ElapsedSeconds);

/// <summary>
/// Pure C# / Native-AOT quality evaluator measuring deterministic perplexity, token-level logit KL vs source,
/// and deterministic coding/instruct prompt adherence for <c>.gltb</c> models.
/// </summary>
public static class ModelQualityEvaluator
{
    private static readonly string[] DefaultPerplexityCorpus =
    [
        "public static int Gcd(int a, int b) { while (b != 0) { int t = a % b; a = b; b = t; } return Math.Abs(a); }",
        "def merge_intervals(intervals):\n    intervals.sort(key=lambda x: x[0])\n    merged = []\n    for start, end in intervals:\n        if not merged or merged[-1][1] < start:\n            merged.append([start, end])\n        else:\n            merged[-1][1] = max(merged[-1][1], end)\n    return merged",
        "In numerical linear algebra, the thin QR factorization of an m-by-n matrix A with m >= n expresses A = Q R where Q has orthonormal columns and R is upper triangular."
    ];

    private static readonly EvalPromptCase[] DefaultPromptSuite =
    [
        new("code_csharp_palindrome", EvalSuiteKind.Coding,
            "Write a C# static method `bool IsPalindrome(string s)` that ignores case and checks whether `s` reads the same forward and backward.",
            "You are a concise coding assistant. Reply with code.",
            ["bool", "IsPalindrome", "return"],
            [],
            RequireCodeBlockOrSyntax: true),

        new("code_python_fibonacci", EvalSuiteKind.Coding,
            "Write a Python function `fib(n)` returning the n-th Fibonacci number iteratively in O(n) time and O(1) space.",
            "You are a concise coding assistant.",
            ["def fib", "return"],
            [],
            RequireCodeBlockOrSyntax: true),

        new("code_bugfix_binary_search", EvalSuiteKind.Coding,
            "Fix the infinite loop bug in: `while (lo < hi) { int mid = (lo + hi) / 2; if (arr[mid] < target) lo = mid; else hi = mid; }`",
            "You are a concise coding assistant.",
            ["mid + 1", "mid+1", "lo = mid + 1"],
            []),

        new("code_sql_group_by", EvalSuiteKind.Coding,
            "Write a SQL query returning each `department` and count of employees from table `employees` having more than 5 employees.",
            null,
            ["SELECT", "GROUP BY", "HAVING"],
            []),

        new("instruct_json_extract", EvalSuiteKind.Instruct,
            "Return ONLY a valid JSON object with keys \"language\" set to \"csharp\" and \"version\" set to 10.",
            "Respond strictly with valid JSON only.",
            ["\"language\"", "\"csharp\"", "\"version\"", "10"],
            [],
            RequireJsonObject: true),

        new("instruct_math_logic", EvalSuiteKind.Instruct,
            "A bat and a ball cost $1.10 in total. The bat costs $1.00 more than the ball. How much does the ball cost? Give the final amount in cents or dollars.",
            "Be concise and accurate.",
            ["0.05", "5 cent", "5¢", "$0.05"],
            []),

        new("instruct_constraint_list", EvalSuiteKind.Instruct,
            "List exactly 3 primary colors of additive RGB light, one per line.",
            null,
            ["Red", "Green", "Blue"],
            []),

        new("instruct_algo_complexity", EvalSuiteKind.Instruct,
            "What is the worst-case time complexity of quicksort and mergesort? Answer concisely in Big-O notation.",
            null,
            ["O(n^2)", "O(n²)", "O(n log n)"],
            [])
    ];

    public static ModelEvalReport Evaluate(
        string gltbPath,
        string? sourceModelPath = null,
        ModelEvalOptions? options = null,
        Action<string>? onProgress = null)
    {
        ArgumentException.ThrowIfNullOrEmpty(gltbPath);
        var opts = options ?? new ModelEvalOptions();

        using var runner = GltbGpuRunner.Load(gltbPath, opts.DeviceQuery, opts.MaxSeqLen, opts.KvMode);
        IModelSource? source = null;
        try
        {
            if (!string.IsNullOrEmpty(sourceModelPath) && opts.ComputeSourceComparison)
                source = ModelSourceFactory.Open(sourceModelPath);

            var report = Evaluate(runner, source, opts, refBackend: null, onProgress);
            return report with { GltbPath = gltbPath, SourcePath = sourceModelPath };
        }
        finally
        {
            source?.Dispose();
        }
    }

    public static ModelEvalReport Evaluate(
        GltbGpuRunner gltbRunner,
        IModelSource? sourceModel = null,
        ModelEvalOptions? options = null,
        ILittleBitBackend? refBackend = null,
        Action<string>? onProgress = null)
    {
        ArgumentNullException.ThrowIfNull(gltbRunner);
        var opts = options ?? new ModelEvalOptions();
        var sw = Stopwatch.StartNew();

        using ReferenceTransformerEvaluator? refEval = (sourceModel != null && opts.ComputeSourceComparison)
            ? new ReferenceTransformerEvaluator(sourceModel, refBackend, ownsSource: false)
            : null;

        PerplexityReport? pplReport = null;
        if (opts.Suite is EvalSuiteKind.All or EvalSuiteKind.Perplexity)
        {
            pplReport = EvaluatePerplexity(gltbRunner, refEval, opts, onProgress);
        }

        var promptResults = new List<PromptEvalItemResult>();
        if (opts.Suite is EvalSuiteKind.All or EvalSuiteKind.Coding or EvalSuiteKind.Instruct)
        {
            IReadOnlyList<EvalPromptCase> cases = opts.CustomPrompts ?? DefaultPromptSuite;
            var genOpts = new GenerationOptions
            {
                MaxTokens = opts.MaxGenerateTokens,
                Temperature = 0.0f,
                Seed = opts.Seed
            };

            foreach (var c in cases)
            {
                if (opts.Suite != EvalSuiteKind.All && c.Category != opts.Suite)
                    continue;

                onProgress?.Invoke($"[Eval] Prompt '{c.Id}' ({c.Category})...");
                string formatted = gltbRunner.Tokenizer.FormatChatPrompt(c.Prompt, c.SystemPrompt);
                var (gltbOutput, _) = gltbRunner.Generate(formatted, genOpts);
                var (gltbPassed, gltbScore, gltbRep) = ScorePromptOutput(c, gltbOutput);

                bool? srcPassed = null;
                double? srcScore = null;
                string? srcOutput = null;
                if (refEval != null)
                {
                    srcOutput = refEval.GenerateGreedy(formatted, gltbRunner.Tokenizer, opts.MaxGenerateTokens, opts.MaxReferenceCacheBytes);
                    var (sp, ss, _) = ScorePromptOutput(c, srcOutput);
                    srcPassed = sp;
                    srcScore = ss;
                }

                promptResults.Add(new PromptEvalItemResult(
                    c.Id,
                    c.Category,
                    gltbPassed,
                    gltbScore,
                    gltbRep,
                    gltbOutput,
                    srcPassed,
                    srcScore,
                    srcOutput));
            }
        }

        int totalPrompts = promptResults.Count;
        double gltbPassRate = totalPrompts > 0
            ? (double)CountPassed(promptResults, isSource: false) / totalPrompts
            : 0.0;
        double? srcPassRate = (totalPrompts > 0 && refEval != null)
            ? (double)CountPassed(promptResults, isSource: true) / totalPrompts
            : null;

        sw.Stop();
        return new ModelEvalReport(
            GltbPath: gltbRunner.Config.ModelName,
            SourcePath: sourceModel?.Config.ModelName,
            Perplexity: pplReport,
            PromptResults: promptResults,
            GltbPassRate: gltbPassRate,
            SourcePassRate: srcPassRate,
            ElapsedSeconds: sw.Elapsed.TotalSeconds);
    }

    public static (double Perplexity, double MeanNll) ComputePerplexityFromLogits(
        ReadOnlySpan<float> logitsByStep,
        ReadOnlySpan<int> targetTokens,
        int vocabSize)
    {
        if (targetTokens.IsEmpty)
            throw new ArgumentException("Target tokens cannot be empty.", nameof(targetTokens));
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(vocabSize);

        int steps = targetTokens.Length;
        if (logitsByStep.Length < checked(steps * vocabSize))
            throw new ArgumentException($"Logits length ({logitsByStep.Length}) < steps*vocabSize ({steps * vocabSize}).", nameof(logitsByStep));

        double sumNll = 0.0;
        for (int t = 0; t < steps; t++)
        {
            int target = targetTokens[t];
            if ((uint)target >= (uint)vocabSize)
                throw new ArgumentOutOfRangeException(nameof(targetTokens), target, $"Target token at step {t} out of range [0, {vocabSize - 1}].");

            ReadOnlySpan<float> logits = logitsByStep.Slice(t * vocabSize, vocabSize);
            double maxLogit = double.NegativeInfinity;
            for (int v = 0; v < vocabSize; v++)
            {
                if (logits[v] > maxLogit) maxLogit = logits[v];
            }

            double sumExp = 0.0;
            for (int v = 0; v < vocabSize; v++)
                sumExp += Math.Exp(logits[v] - maxLogit);

            double lse = maxLogit + Math.Log(sumExp);
            sumNll += lse - logits[target];
        }

        double meanNll = sumNll / steps;
        return (Math.Exp(meanNll), meanNll);
    }

    public static (bool Passed, double Score, double RepetitionRate) ScorePromptOutput(EvalPromptCase testCase, string output)
    {
        ArgumentNullException.ThrowIfNull(testCase);
        output ??= string.Empty;

        double repRate = ComputeNgramRepetitionRate(output, 4);
        if (output.Trim().Length == 0)
            return (false, 0.0, repRate);

        foreach (string forbidden in testCase.ForbiddenSubstrings)
        {
            if (!string.IsNullOrEmpty(forbidden) && output.Contains(forbidden, StringComparison.OrdinalIgnoreCase))
                return (false, 0.0, repRate);
        }

        if (output.Length >= 32 && repRate > 0.45)
            return (false, 0.0, repRate);

        bool hasExpected = testCase.ExpectedAnySubstrings.Length == 0;
        int matched = 0;
        foreach (string exp in testCase.ExpectedAnySubstrings)
        {
            if (!string.IsNullOrEmpty(exp) && output.Contains(exp, StringComparison.OrdinalIgnoreCase))
            {
                hasExpected = true;
                matched++;
            }
        }

        bool jsonOk = true;
        if (testCase.RequireJsonObject)
            jsonOk = TryFindValidJsonObject(output);

        bool syntaxOk = true;
        if (testCase.RequireCodeBlockOrSyntax)
        {
            syntaxOk = output.Contains("```", StringComparison.Ordinal) ||
                       output.Contains('{') ||
                       output.Contains("def ", StringComparison.Ordinal) ||
                       output.Contains("return", StringComparison.Ordinal);
        }

        bool passed = hasExpected && jsonOk && syntaxOk;
        double matchFrac = testCase.ExpectedAnySubstrings.Length > 0
            ? (double)matched / testCase.ExpectedAnySubstrings.Length
            : 1.0;
        double score = passed ? Math.Clamp(0.5 + 0.5 * matchFrac - 0.3 * repRate, 0.0, 1.0) : 0.0;
        return (passed, score, repRate);
    }

    private static PerplexityReport EvaluatePerplexity(
        GltbGpuRunner runner,
        ReferenceTransformerEvaluator? refEval,
        ModelEvalOptions opts,
        Action<string>? onProgress)
    {
        IReadOnlyList<string> texts = opts.CustomPerplexityTexts is { Count: > 0 }
            ? opts.CustomPerplexityTexts
            : DefaultPerplexityCorpus;

        int vocab = runner.Config.VocabSize;
        int maxSeq = Math.Min(runner.MaxSeqLen, Math.Max(4, opts.MaxSeqLen));
        int tokenBudget = Math.Max(2, opts.MaxEvalTokens);

        double gltbNllSum = 0.0;
        double srcNllSum = 0.0;
        double klSum = 0.0;
        int top1Matches = 0;
        int evalTokens = 0;

        float[] gltbLogits = new float[vocab];

        foreach (string text in texts)
        {
            if (evalTokens >= tokenBudget) break;

            int[] ids = runner.Tokenizer.Encode(text);
            if (ids.Length < 2) continue;

            int usable = Math.Min(ids.Length, Math.Min(maxSeq, (tokenBudget - evalTokens) + 1));
            if (usable < 2) break;

            int steps = usable - 1;
            onProgress?.Invoke($"[Eval] Perplexity passage ({steps} prediction steps)...");

            float[]? srcSeqLogits = refEval != null
                ? refEval.ComputeSequenceLogits(ids.AsSpan(0, steps))
                : null;

            for (int pos = 0; pos < steps; pos++)
            {
                int target = ids[pos + 1];
                int gltbArgmax = runner.ForwardToken(ids[pos], pos, gltbLogits, computeLogits: true);
                var (_, nll) = ComputePerplexityFromLogits(gltbLogits, [target], vocab);
                gltbNllSum += nll;

                if (srcSeqLogits != null)
                {
                    ReadOnlySpan<float> srcStep = srcSeqLogits.AsSpan(pos * vocab, vocab);
                    var (_, srcNll) = ComputePerplexityFromLogits(srcStep, [target], vocab);
                    srcNllSum += srcNll;
                    klSum += KlDivergenceEvaluator.ComputeTokenKlDivergence(srcStep, gltbLogits);

                    int srcArgmax = KlDivergenceEvaluator.ArgMax(srcStep);
                    if (srcArgmax == gltbArgmax)
                        top1Matches++;
                }

                evalTokens++;
            }
        }

        double meanGltbNll = evalTokens > 0 ? gltbNllSum / evalTokens : 0.0;
        double gltbPpl = evalTokens > 0 ? Math.Exp(meanGltbNll) : double.NaN;

        double? srcMeanNll = (refEval != null && evalTokens > 0) ? srcNllSum / evalTokens : null;
        double? srcPpl = srcMeanNll.HasValue ? Math.Exp(srcMeanNll.Value) : null;
        double? meanKl = (refEval != null && evalTokens > 0) ? klSum / evalTokens : null;
        double? top1Agree = (refEval != null && evalTokens > 0) ? (double)top1Matches / evalTokens : null;

        return new PerplexityReport(gltbPpl, meanGltbNll, evalTokens, srcPpl, srcMeanNll, meanKl, top1Agree);
    }

    private static double ComputeNgramRepetitionRate(string text, int n)
    {
        if (string.IsNullOrWhiteSpace(text)) return 0.0;
        string[] words = text.Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries);
        if (words.Length < n + 1) return 0.0;

        int total = words.Length - n + 1;
        var seen = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        for (int i = 0; i < total; i++)
            seen.Add(string.Join(' ', words, i, n));

        return 1.0 - (double)seen.Count / total;
    }

    private static bool TryFindValidJsonObject(string output)
    {
        int start = output.IndexOf('{');
        int end = output.LastIndexOf('}');
        if (start < 0 || end <= start) return false;
        string slice = output.Substring(start, end - start + 1);
        try
        {
            using var doc = JsonDocument.Parse(slice);
            return doc.RootElement.ValueKind == JsonValueKind.Object;
        }
        catch (JsonException)
        {
            return false;
        }
    }

    private static int CountPassed(List<PromptEvalItemResult> results, bool isSource)
    {
        int c = 0;
        foreach (var r in results)
        {
            if (isSource ? (r.SourcePassed ?? false) : r.GltbPassed)
                c++;
        }
        return c;
    }
}
