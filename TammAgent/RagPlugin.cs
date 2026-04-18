using System.ComponentModel;
using Microsoft.Extensions.AI;
using Microsoft.SemanticKernel;

public class RagPlugin
{
    private readonly List<ServiceRequestDocument> _store;
    private readonly IEmbeddingGenerator<string, Embedding<float>> _embedder;
    private readonly Kernel _kernel;

    public RagPlugin(
        List<ServiceRequestDocument> store,
        IEmbeddingGenerator<string, Embedding<float>> embedder,
        Kernel kernel)
    {
        _store = store;
        _embedder = embedder;
        _kernel = kernel;
    }

    [KernelFunction]
    [Description("Searches service requests by meaning and content. " +
        "Use for questions about WHAT happened, descriptions, " +
        "locations, or types of issues. NOT for counting or listing all.")]
    public async Task<string> SearchRequests(
        [Description("The search question or topic")]
        string query,
        [Description("Maximum results to return. Default 3.")]
        int topK = 3)
    {
        var result = await _embedder.GenerateAsync([query]);
        var queryVector = result[0].Vector.ToArray();

        var scored = _store
            .Select(doc => new {
                Document = doc,
                Score = CosineSimilarity(queryVector, doc.Embedding)
            })
            .Where(x => x.Score >= 0.45)
            .OrderByDescending(x => x.Score)
            .Take(topK)
            .ToList();

        if (!scored.Any())
            return "No relevant service requests found.";

        var sb = new System.Text.StringBuilder();
        foreach (var item in scored)
        {
            var d = item.Document;
            sb.AppendLine($"[{d.Id}] {d.Description} | " +
                $"{d.Category} | {d.Status} | " +
                $"{d.SubmittedDate:dd MMM yyyy} | " +
                $"Relevance:{item.Score:F3}");
        }
        return sb.ToString();
    }

    private static double CosineSimilarity(float[] a, float[] b)
    {
        var dot = a.Zip(b, (x, y) => x * y).Sum();
        var magA = Math.Sqrt(a.Sum(x => x * x));
        var magB = Math.Sqrt(b.Sum(x => x * x));
        return magA == 0 || magB == 0 ? 0 : dot / (magA * magB);
    }
}