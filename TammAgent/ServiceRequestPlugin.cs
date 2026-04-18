using System.ComponentModel;
using Microsoft.SemanticKernel;
using Microsoft.SemanticKernel.ChatCompletion;

public class ServiceRequestPlugin
{
    private readonly List<ServiceRequestDocument> _requests;

    // Inject the shared document list — same data as the vector store
    public ServiceRequestPlugin(List<ServiceRequestDocument> requests,Kernel kernel)
    {
        _requests = requests;
        _kernel = kernel;
    }
     private readonly Kernel _kernel;

  [KernelFunction]
[Description("Classifies a citizen complaint into a service category.")]
public async Task<string> ClassifyComplaint(
    [Description("The citizen's raw complaint text")]
    string complaint)
{
    var chat = _kernel.GetRequiredService<IChatCompletionService>();
    var history = new ChatHistory();
    history.AddSystemMessage("""
        Classify this citizen complaint into exactly one category.
        Categories: PestControl, WasteRemoval, UtilityConnection, 
        BuildingPermit, ParkingFines, Other.
        
        PestControl includes any animals, insects, rodents, 
        or creatures found in residential or community areas.
        
        Reply with the category name only. No explanation.
        """);
    history.AddUserMessage(complaint);

    var result = await chat.GetChatMessageContentAsync(history);
    return result.Content?.Trim() ?? "Other";
}

    [KernelFunction]
    [Description("Gets all open service requests.")]
    public string GetOpenRequests()
    {
        var results = _requests.Where(r => r.Status == "Open").ToList();
        if (!results.Any()) return "No open requests found.";
        return string.Join("\n", results.Select(r =>
            $"[{r.Id}] {r.Description} | {r.Category} | {r.Status} | {r.SubmittedDate:dd MMM yyyy}"));
    }


    [KernelFunction]
    [Description("Gets service requests by category. " +
        "Valid categories: PestControl, WasteRemoval, " +
        "BuildingPermit, UtilityConnection, ParkingFines, Other")]
    public string GetRequestsByCategory(
        [Description("The category to filter by")]
        string category)
    {
        var results = _requests
       .Where(r => r.Category == category).ToList();
        if (!results.Any()) return $"No requests found for category: {category}";
        return string.Join("\n", results.Select(r =>
            $"[{r.Id}] {r.Description} | {r.Category} | {r.Status} | {r.SubmittedDate:dd MMM yyyy}"));
    }



    [KernelFunction]
    [Description("Gets the COUNT of open requests for a specific category.")]
    public int GetOpenRequestCount(
        [Description("The category name: PestControl, WasteRemoval, " +
        "BuildingPermit, UtilityConnection, ParkingFines, Other")]
        string category) =>
        _requests.Count(r => r.Category == category && r.Status == "Open");

    [KernelFunction]
    [Description("Gets service requests by status. Valid statuses: Open, Resolved")]
    public string GetRequestsByStatus(
        [Description("The status: Open or Resolved")]
        string status)
    {

        var results = _requests.Where(r => r.Status == status).ToList();
        if (!results.Any()) return $"No requests found with status: {status}";
        return string.Join("\n", results.Select(r =>
            $"[{r.Id}] {r.Description} | {r.Category} | {r.Status} | {r.SubmittedDate:dd MMM yyyy}"));
    }


    [KernelFunction]
    [Description("Returns a full breakdown of all service requests grouped by status. " +
        "Use for summary, breakdown, or grouping questions.")]
    public string GetStatusBreakdown()
    {
        var grouped = _requests
            .GroupBy(r => r.Status)
            .Select(g => $"{g.Key}: {g.Count()} request(s)\n" +
                string.Join("\n", g.Select(r =>
                    $"  - [{r.Id}] {r.Description} | {r.Category}")))
            .ToList();
        return string.Join("\n\n", grouped);
    }
}