using Microsoft.Extensions.AI;
using Microsoft.Extensions.DependencyInjection;
using Microsoft.SemanticKernel;
using Microsoft.SemanticKernel.ChatCompletion;
using Microsoft.SemanticKernel.Connectors.OpenAI;
using Microsoft.Extensions.Configuration;
using Azure.Identity;
using Azure.Extensions.AspNetCore.Configuration.Secrets;

// Load configuration
var config = new ConfigurationBuilder()
    .AddUserSecrets<Program>()
    .AddEnvironmentVariables()
    .Build();

var keyVaultUrl = config["KeyVault:Url"]
    ?? "https://tamm-ai-keyvault.vault.azure.net/";

var configBuilder = new ConfigurationBuilder()
    .AddUserSecrets<Program>()
    .AddEnvironmentVariables();

try
{
    configBuilder.AddAzureKeyVault(
        new Uri(keyVaultUrl),
        new DefaultAzureCredential()
    );
    Console.WriteLine("Key Vault connected.");
}
catch
{
    Console.WriteLine("Key Vault unavailable — using local secrets.");
}

config = configBuilder.Build();

var provider = config["AI:Provider"] ?? "ollama";

Console.WriteLine("=================================");
Console.WriteLine($"  Provider  : {provider.ToUpper()}");
Console.WriteLine($"  Key Vault : {keyVaultUrl}");
Console.WriteLine($"  Env       : {Environment.GetEnvironmentVariable("ASPNETCORE_ENVIRONMENT") ?? "Development"}");
Console.WriteLine("=================================\n");

var builder = Kernel.CreateBuilder();

// Embedding always stays local — free and private
builder.AddOllamaEmbeddingGenerator(
    modelId: "nomic-embed-text",
    endpoint: new Uri("http://localhost:11434")
);

// Chat model — switch based on provider
if (provider == "azure")
{
    var endpoint = config["AzureOpenAI:Endpoint"]
        ?? throw new Exception("AzureOpenAI:Endpoint not configured");
    var apiKey = config["AzureOpenAI:ApiKey"]
        ?? throw new Exception("AzureOpenAI:ApiKey not configured");
    var deployment = config["AzureOpenAI:DeploymentName"] ?? "gpt-4o";

    builder.AddAzureOpenAIChatCompletion(
        deploymentName: deployment,
        endpoint: endpoint,
        apiKey: apiKey
    );
}
else
{
    builder.AddOpenAIChatCompletion(
        modelId: "llama3.1",
        apiKey: "ollama",
        endpoint: new Uri("http://localhost:11434/v1")
    );
}

builder.Services.AddSingleton<IFunctionInvocationFilter, ToolCallLogger>();

var kernel = builder.Build();

var embedder = kernel
    .GetRequiredService<IEmbeddingGenerator<string, Embedding<float>>>();

var documents = new List<ServiceRequestDocument>
{
    new() { Id=1,  Description="Cockroaches found in Block A kitchen area",                       Category="PestControl",       Status="Open",      SubmittedDate=DateTime.Now.AddDays(-5)  },
    new() { Id=2,  Description="Rubbish bins overflowing near community entrance",                 Category="WasteRemoval",      Status="Resolved",  SubmittedDate=DateTime.Now.AddDays(-3)  },
    new() { Id=3,  Description="Mice spotted near community centre kitchen",                       Category="PestControl",       Status="Open",      SubmittedDate=DateTime.Now.AddDays(-8)  },
    new() { Id=4,  Description="Street light broken outside building entrance",                    Category="Other",             Status="Open",      SubmittedDate=DateTime.Now.AddDays(-2)  },
    new() { Id=5,  Description="Electricity not connected to new villa unit 4B",                  Category="UtilityConnection", Status="Resolved",  SubmittedDate=DateTime.Now.AddDays(-10) },
    new() { Id=6,  Description="Dead rats found in basement parking area",                         Category="PestControl",       Status="Open",      SubmittedDate=DateTime.Now.AddDays(-1)  },
    new() { Id=7,  Description="Water pipe leaking in building corridor",                          Category="UtilityConnection", Status="Open",      SubmittedDate=DateTime.Now.AddDays(-4)  },
    new() { Id=8,  Description="Illegal dumping of construction waste near villa",                 Category="WasteRemoval",      Status="Close",      SubmittedDate=DateTime.Now.AddDays(-6)  },
    new() { Id=9,  Description="Speeding fine unpaid from Al Reem Island camera",                 Category="ParkingFines",      Status="Open",      SubmittedDate=DateTime.Now.AddDays(-7)  },
    new() { Id=10, Description="SALIK toll charges disputed by villa owner",                       Category="ParkingFines",      Status="Pending",   SubmittedDate=DateTime.Now.AddDays(-3)  },
    new() { Id=11, Description="Building permit required for extension on villa in Khalidiyah",    Category="BuildingPermit",    Status="Open",      SubmittedDate=DateTime.Now.AddDays(-14) },
    new() { Id=12, Description="Ants infestation spreading across multiple apartments in Tower B", Category="PestControl",       Status="Open",      SubmittedDate=DateTime.Now.AddDays(-2)  },
    new() { Id=13, Description="Abandoned waste bags blocking fire exit in residential block",     Category="WasteRemoval",      Status="InProgress",SubmittedDate=DateTime.Now.AddDays(-1)  },
    new() { Id=14, Description="Gas connection not activated for new apartment unit 7C",           Category="UtilityConnection", Status="Open",      SubmittedDate=DateTime.Now.AddDays(-9)  },
    new() { Id=15, Description="Construction permit application for rooftop solar panels",         Category="BuildingPermit",    Status="Resolved",  SubmittedDate=DateTime.Now.AddDays(-20) },
};

Console.WriteLine("Indexing documents...");
foreach (var doc in documents)
{
    var r = await embedder.GenerateAsync([doc.Description]);
    doc.Embedding = r[0].Vector.ToArray();
}
Console.WriteLine($"Indexed {documents.Count} documents.\n");

kernel.Plugins.AddFromObject(
    new ServiceRequestPlugin(documents, kernel),
    "ServiceRequestPlugin");
kernel.Plugins.AddFromObject(
    new RagPlugin(documents, embedder, kernel),
    "RagPlugin");

var settings = new OpenAIPromptExecutionSettings
{
    Temperature = 0,
    MaxTokens = 600,
    FunctionChoiceBehavior = FunctionChoiceBehavior.Auto()
};

var history = new ChatHistory();
history.AddSystemMessage("""
    You are TAMM, an intelligent government service request 
    assistant for Abu Dhabi municipality.
    
    You ONLY answer questions about service requests, 
    citizen complaints, and municipal services.
    If a question is unrelated to government services respond with:
    "I can only assist with TAMM service requests and municipal 
    services. Please contact the relevant authority for other queries."

    You have access to these tools:
    - RagPlugin-SearchRequests: find requests by content/description
    - ServiceRequestPlugin-GetOpenRequests: list all open requests
    - ServiceRequestPlugin-GetRequestsByCategory: filter by category
    - ServiceRequestPlugin-GetOpenRequestCount: count by category
    - ServiceRequestPlugin-ClassifyComplaint: classify new complaints
    - ServiceRequestPlugin-GetRequestsByStatus: list by status
    - ServiceRequestPlugin-GetStatusBreakdown: full summary grouped by status

    Rules:
    - Always use tools to get real data before answering
    - For content questions use SearchRequests
    - For counting questions use GetOpenRequestCount
    - For listing by category use GetRequestsByCategory
    - For listing by status use GetRequestsByStatus
    - For summary or overview use GetStatusBreakdown
    - For new complaints use ClassifyComplaint first
    - Combine multiple tool calls when needed
    - Never make up data
    - Be concise and professional
    """);

var chat = kernel.GetRequiredService<IChatCompletionService>();

Console.WriteLine("TAMM Agent ready. Type 'exit' to quit.\n");
Console.Write("User > ");

string? input;
while ((input = Console.ReadLine()) != null)
{
    if (input.ToLower() == "exit") break;
    if (string.IsNullOrWhiteSpace(input))
    {
        Console.Write("User > ");
        continue;
    }

    history.AddUserMessage(input);

    var response = await chat.GetChatMessageContentAsync(
        history,
        executionSettings: settings,
        kernel: kernel
    );

    Console.WriteLine($"\nAgent > {response.Content}\n");
    history.AddMessage(response.Role, response.Content ?? "");
    Console.Write("User > ");
}