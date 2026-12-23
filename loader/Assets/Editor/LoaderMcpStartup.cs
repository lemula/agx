#if UNITY_EDITOR
using System;
using System.Reflection;
using UnityEditor;

// Enable this project's installed MCP bridge for the configured Codex stdio client.
[InitializeOnLoad]
internal static class LoaderMcpStartup
{
    private static double nextAttempt;

    static LoaderMcpStartup()
    {
        EditorApplication.update += StartWhenReady;
    }

    private static void StartWhenReady()
    {
        if (EditorApplication.isCompiling || EditorApplication.isUpdating ||
            EditorApplication.timeSinceStartup < nextAttempt)
            return;
        nextAttempt = EditorApplication.timeSinceStartup + 5.0;
        var host = Type.GetType(
            "MCPForUnity.Editor.Services.Transport.Transports.StdioBridgeHost, MCPForUnity.Editor");
        if (host == null)
            return;
        var configuration = Type.GetType(
            "MCPForUnity.Editor.Services.EditorConfigurationCache, MCPForUnity.Editor");
        var instance = configuration.GetProperty("Instance").GetValue(null);
        configuration.GetMethod("PinStdioForSession").Invoke(instance, null);
        if (!(bool)host.GetProperty("IsRunning", BindingFlags.Public | BindingFlags.Static).GetValue(null))
            host.GetMethod("StartAutoConnect", BindingFlags.Public | BindingFlags.Static).Invoke(null, null);
        EditorApplication.update -= StartWhenReady;
    }
}
#endif
