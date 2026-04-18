using Microsoft.SemanticKernel;

public class ToolCallLogger : IFunctionInvocationFilter
{
    public async Task OnFunctionInvocationAsync(
        FunctionInvocationContext context,
        Func<FunctionInvocationContext, Task> next)
    {
        var plugin = context.Function.PluginName;
        var function = context.Function.Name;

        Console.ForegroundColor = ConsoleColor.Cyan;
        Console.WriteLine($"\n  [AGENT CALLED] {plugin}-{function}");

        // Show what arguments the agent passed
        foreach (var arg in context.Arguments)
            Console.WriteLine($"    arg: {arg.Key} = {arg.Value}");

        Console.ResetColor();

        // Execute the actual tool
        await next(context);

        // Show what the tool returned
        Console.ForegroundColor = ConsoleColor.DarkCyan;
        Console.WriteLine($"  [TOOL RETURNED] {context.Result}");
        Console.ResetColor();
    }
}