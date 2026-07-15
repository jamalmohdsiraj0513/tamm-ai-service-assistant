# TAMM AI Service Assistant

An enterprise-grade AI agent for Abu Dhabi government citizen service request management — built on Azure OpenAI, Semantic Kernel, and a hand-rolled RAG pipeline in .NET 10.

> **Stack:** .NET 10 · C# · Azure OpenAI (GPT-4o) · Semantic Kernel · Ollama · nomic-embed-text · Azure Key Vault · GitHub Actions

---

## What This System Does

Citizens submit service requests to Abu Dhabi's TAMM platform across categories including Pest Control, Waste Removal, Utility Connections, Building Permits, and Parking Fines. This AI agent classifies incoming complaints, retrieves semantically similar historical requests, and answers natural language queries — without a single hardcoded routing rule.

```
Citizen: "there are cockroaches in my building"

  [AGENT CALLED] ServiceRequestPlugin-ClassifyComplaint
    complaint → PestControl

  [AGENT CALLED] RagPlugin-SearchRequests
    query → cockroaches building
    [1] Cockroaches found in Block A kitchen area | PestControl | Open | Relevance: 0.689
    [6] Dead rats found in basement parking area  | PestControl | Open | Relevance: 0.612
    [3] Mice spotted near community centre kitchen | PestControl | Open | Relevance: 0.573

Agent → Based on service request data, there are 3 open pest control cases in your area...
```

---

## Architecture

```
Citizen Question
      │
      ▼
┌─────────────────────────────────────┐
│         TAMM AI Agent               │
│   FunctionChoiceBehavior.Auto()     │  ← ReAct reasoning loop
│   GPT-4o via Azure OpenAI           │
└──────────┬──────────────────────────┘
           │ reasons about which tool to call
           ▼
    ┌──────┴────────────────────────────────┐
    │                                       │
    ▼                                       ▼
┌───────────────────┐         ┌─────────────────────────┐
│  ServiceRequest   │         │       RagPlugin          │
│     Plugin        │         │                          │
│                   │         │  1. Embed query          │
│ • ClassifyComplaint│        │     (nomic-embed-text)   │
│ • GetOpenRequests │         │  2. Cosine similarity    │
│ • GetByCategory   │         │     against 768-dim      │
│ • GetByStatus     │         │     vector store         │
│ • GetStatusBreakdown│       │  3. Threshold filter     │
│ • GetOpenCount    │         │     (score ≥ 0.45)       │
└───────────────────┘         │  4. Return top-K docs    │
         │                    └─────────────────────────┘
         │                               │
         └──────────────┬────────────────┘
                        ▼
              Grounded LLM Response
              (tool results injected
               into context window)
```

---

## Key Design Decisions

### 1. Hand-rolled vector store over prerelease packages

The Semantic Kernel vector store connectors (v1.74.x) had unstable APIs at time of build. Rather than depend on prerelease packages with breaking changes, the vector store is a `List<ServiceRequestDocument>` with manual cosine similarity search:

```csharp
static double CosineSimilarity(float[] a, float[] b)
{
    var dot  = a.Zip(b, (x, y) => x * y).Sum();
    var magA = Math.Sqrt(a.Sum(x => x * x));
    var magB = Math.Sqrt(b.Sum(x => x * x));
    return magA == 0 || magB == 0 ? 0 : dot / (magA * magB);
}
```

This is what every vector database does internally. Building it by hand means understanding what's actually happening — and zero dependency on prerelease APIs.

### 2. Embeddings are wrong tool for discrete lookup fields

`Status` (Open/Resolved) and `Category` (PestControl/WasteRemoval) are controlled vocabulary fields. Embedding them and doing cosine similarity is architecturally wrong — equivalent to running full-text search on a foreign key column.

**Correct approach:** Pre-filter by metadata using direct equality checks, then run semantic search only on the filtered pool:

```csharp
// Filter first — no embedding needed
var searchPool = store
    .Where(d => matchedStatus == null || d.Status == matchedStatus)
    .Where(d => matchedCategory == null || d.Category == matchedCategory)
    .ToList();

// Semantic search only on filtered results
var scored = searchPool
    .Select(doc => new { Document = doc, Score = CosineSimilarity(questionVector, doc.Embedding) })
    .Where(x => x.Score >= 0.45)
    .OrderByDescending(x => x.Score)
    .Take(topK)
    .ToList();
```

### 3. Query routing — metadata vs semantic

Not all questions need semantic search. "How many open requests?" is a counting question about metadata — running it through embedding + cosine similarity is wasteful and inaccurate.

```csharp
// Metadata queries skip embedding entirely
var isCountQuery = lowerQ.Contains("how many") || lowerQ.Contains("count");
var isListQuery  = lowerQ.Contains("list") || lowerQ.Contains("show me all");

if (isCountQuery || isListQuery)
    return HandleMetadataQuery(store, matchedStatus, matchedCategory);

// Content queries go through RAG
return await HandleSemanticSearch(questionVector, searchPool, topK);
```

### 4. LLM-powered classification over keyword matching

The initial classifier used keyword matching — "cockroach", "rat", "pest" → PestControl. This fails on synonyms and novel inputs:

```
"there are black mamba in my washroom" → Other  // keyword miss
```

Replacing with an LLM classifier fixes this:

```csharp
[KernelFunction]
public async Task<string> ClassifyComplaint(string complaint)
{
    // GPT-4o understands black mamba = snake = pest
    var history = new ChatHistory();
    history.AddSystemMessage("Classify into: PestControl, WasteRemoval, " +
        "UtilityConnection, BuildingPermit, ParkingFines, Other. Reply with category only.");
    history.AddUserMessage(complaint);
    var result = await _chat.GetChatMessageContentAsync(history);
    return result.Content?.Trim() ?? "Other";
}
```

Result: "black mamba and cobra mating in my washroom" → `PestControl` ✓

### 5. Never return raw objects with embeddings to the LLM

Early iteration returned `List<ServiceRequestDocument>` directly from KernelFunctions. Each document contains a 768-float embedding array. The LLM received thousands of numbers, lost coherence, and hallucinated about data visualisation tools.

**Fix:** Always project to clean strings before returning from any KernelFunction:

```csharp
// WRONG — passes 768 floats per document to the LLM
public List<ServiceRequestDocument> GetRequestsByCategory(string category) { ... }

// CORRECT — clean string the LLM can reason about
public string GetRequestsByCategory(string category)
{
    var results = _requests.Where(r => r.Category == category).ToList();
    return string.Join("\n", results.Select(r =>
        $"[{r.Id}] {r.Description} | {r.Category} | {r.Status} | {r.SubmittedDate:dd MMM yyyy}"));
}
```

### 6. Separate embedding text from source data

In production, source data in Oracle/SQL Server is never modified for AI purposes. A separate `ServiceRequestSearchIndex` table holds enriched embedding text generated from source records:

```sql
CREATE TABLE ServiceRequestSearchIndex (
    ServiceRequestId  INT REFERENCES ServiceRequests(Id),
    EmbeddingText     VARCHAR(2000),   -- AI-friendly enriched text
    Embedding         VECTOR(768),     -- generated vector
    LastIndexed       TIMESTAMP,
    ModelVersion      VARCHAR(50)      -- track which model generated this
);
```

The enriched text adds category and status context to improve semantic matching without touching production data:

```csharp
var embeddingText = $"{doc.Description}. " +
    $"This is a {doc.Category} issue. Status: {doc.Status}.";
```

---

## Production Architecture

```
Oracle / SQL Server          Source of truth — never modified by AI pipeline
        ↓
Nightly indexing job (.NET)  Reads source, builds enriched text, generates embeddings
        ↓
Azure AI Search              Stores EmbeddingText + vectors, handles similarity search
        ↓
TAMM AI Agent (.NET)         Queries Azure AI Search at runtime, orchestrates tools
        ↓
Azure OpenAI (GPT-4o)        Grounds responses in retrieved context
```

**Secrets:** Azure Key Vault — API keys never in code or config files  
**Local dev:** Ollama (llama3.1 + nomic-embed-text) — free, private, no API costs  
**Switch:** One config value `AI:Provider = azure|ollama` — no code changes needed

---

## Tool Observability

Every agent tool call is logged via `IFunctionInvocationFilter`:

```
User > classify this complaint and find similar existing requests: insects in my kitchen

  [AGENT CALLED] ServiceRequestPlugin-ClassifyComplaint
    arg: complaint = insects in my kitchen
  [TOOL RETURNED] PestControl

  [AGENT CALLED] RagPlugin-SearchRequests
    arg: query = insects in kitchen
    arg: topK = 3
  [TOOL RETURNED]
    [1] Cockroaches found in Block A kitchen area | PestControl | Open | Relevance:0.689
    [12] Ants infestation spreading across Tower B | PestControl | Open | Relevance:0.626
    [3] Mice spotted near community centre kitchen | PestControl | Open | Relevance:0.573

Agent > The complaint is classified as PestControl. Similar existing requests...
```

This makes the agent's reasoning transparent — critical for government system auditability.

---

## Running Locally

**Prerequisites:**
- .NET 10 SDK
- Ollama with `llama3.1` and `nomic-embed-text` pulled
- Azure OpenAI resource (optional — Ollama works offline)

```bash
# Pull models
ollama pull llama3.1
ollama pull nomic-embed-text

# Clone and run
git clone https://github.com/jamalmohdsiraj0513/tamm-ai-service-assistant
cd tamm-ai-service-assistant/TammAgent/TammAgent

# Use Ollama (free, local)
dotnet user-secrets set "AI:Provider" "ollama"

# Or use Azure OpenAI
dotnet user-secrets set "AI:Provider" "azure"
dotnet user-secrets set "AzureOpenAI:Endpoint" "https://your-resource.cognitiveservices.azure.com/"
dotnet user-secrets set "AzureOpenAI:ApiKey" "your-key"
dotnet user-secrets set "AzureOpenAI:DeploymentName" "gpt-4o"

dotnet run
```

---

## CI/CD

GitHub Actions pipeline runs on every push to `main`:

- Checkout → Setup .NET 10 → Restore → Build (Release) → Publish → Upload artifact

```yaml
on:
  push:
    branches: [ main ]
```

---

## Lessons Learned

**The ant problem — query-document asymmetry**

Short conversational queries ("any ant problems?") don't always score well against longer document descriptions even when semantically related. "Ants infestation spreading across multiple apartments in Tower B" scored 0.443 against "any ant problems?" — below the 0.45 threshold.

Production solutions: query expansion via LLM, enriched embedding text, or lower threshold with re-ranking. Accepted as known limitation in local development; Azure AI Search handles this natively in production via hybrid search.

**Model quality vs architecture quality**

The agent architecture is correct regardless of model. With Llama 3.1 locally, the agent sometimes described tool calls instead of executing them, second-guessed correct answers, and failed on novel inputs like "black mamba." With GPT-4o on Azure OpenAI, the same code routes correctly, executes tool chains cleanly, and classifies novel inputs accurately.

**Prerelease package risk**

Semantic Kernel's vector store API changed significantly between versions during development — `VectorStoreRecordKey` became `VectorStoreKey`, `IVectorStore` disappeared, `VectorSearchOptions` gained a generic type parameter then lost it. Building the vector store by hand eliminated this dependency entirely.

---

## Author

**Jamal Mohammad Siraj** — Tech Lead, AI & Enterprise Systems  
15 years delivering enterprise software across UAE government, Oil & Gas, and real estate.  
[LinkedIn](https://linkedin.com/in/jamalsiraj) · [GitHub](https://github.com/jamalmohdsiraj0513)

*Microsoft Certified: Azure AI Apps and Agents Developer Associate (AI-103)*
