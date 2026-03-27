using System.Diagnostics;
using Microsoft.ML.OnnxRuntime;
using Microsoft.Windows.AI.MachineLearning;

namespace WinMLObjectDetection.Services;

/// <summary>
/// Manages Windows ML execution provider discovery, download, and registration.
/// Uses EnsureAndRegisterCertifiedAsync to download and register all compatible EPs.
/// </summary>
public sealed class ExecutionProviderService
{
    private static ExecutionProviderService? _instance;
    private static readonly object _lock = new();

    private OrtEnv? _ortEnv;
    private bool _initialized;
    private List<OrtEpDevice> _epDevices = [];

    public static ExecutionProviderService Instance
    {
        get
        {
            if (_instance == null)
            {
                lock (_lock)
                {
                    _instance ??= new ExecutionProviderService();
                }
            }
            return _instance;
        }
    }

    public OrtEnv? OrtEnvironment => _ortEnv;
    public bool IsInitialized => _initialized;
    public IReadOnlyList<OrtEpDevice> AvailableDevices => _epDevices;

    /// <summary>
    /// Initializes the ONNX Runtime environment and downloads/registers all
    /// compatible execution providers via Windows ML.
    /// </summary>
    public async Task InitializeAsync(IProgress<string>? progress = null)
    {
        if (_initialized) return;

        progress?.Report("Creating ONNX Runtime environment...");

        EnvironmentCreationOptions envOptions = new()
        {
            logId = "WinMLObjectDetection",
            logLevel = OrtLoggingLevel.ORT_LOGGING_LEVEL_ERROR
        };

        _ortEnv = OrtEnv.CreateInstanceWithOptions(ref envOptions);

        progress?.Report("Downloading and registering execution providers...");

        try
        {
            var catalog = ExecutionProviderCatalog.GetDefault();
            await catalog.EnsureAndRegisterCertifiedAsync();

            progress?.Report("Execution providers registered.");
        }
        catch (Exception ex)
        {
            Debug.WriteLine($"EP registration warning: {ex.Message}");
            progress?.Report($"EP download/register issue: {ex.Message}");
            // CPU and DML are always included; continue even if dynamic EPs fail
        }

        // Enumerate all registered EP devices
        _epDevices = [.. _ortEnv.GetEpDevices()];

        Debug.WriteLine($"Available EP devices ({_epDevices.Count}):");
        foreach (var d in _epDevices)
        {
            Debug.WriteLine($"  {d.EpName} (DeviceType: {d.HardwareDevice.Type})");
        }

        _initialized = true;
        progress?.Report("Ready.");
    }

    /// <summary>
    /// Returns the registered EP devices suitable for display in a combo box.
    /// Each entry is (display name, OrtEpDevice).
    /// </summary>
    public List<(string DisplayName, OrtEpDevice Device)> GetDeviceChoices()
    {
        var choices = new List<(string, OrtEpDevice)>();
        foreach (var d in _epDevices)
        {
            string display = $"{d.EpName} ({d.HardwareDevice.Type})";
            choices.Add((display, d));
        }
        return choices;
    }
}
