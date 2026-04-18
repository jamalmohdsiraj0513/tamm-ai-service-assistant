public class ServiceRequestDocument
{
    public int Id { get; set; }
    public string Description { get; set; } = "";
    public string Category { get; set; } = "";
    public string Status { get; set; } = "";
    public DateTime SubmittedDate { get; set; }

    // The embedding — stored as a plain float array
    // No special attributes needed — just a regular property
    public float[] Embedding { get; set; } = Array.Empty<float>();
}