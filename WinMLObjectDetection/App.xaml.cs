using Microsoft.UI.Xaml;

namespace WinMLObjectDetection;

public partial class App : Application
{
    private Window? _window;

    public App()
    {
        InitializeComponent();
    }

    protected override void OnLaunched(LaunchActivatedEventArgs args)
    {
        // EP initialization (EnsureAndRegisterCertifiedAsync) happens in MainWindow
        // on first Activated, so the UI can show progress to the user.
        _window = new MainWindow();
        _window.Activate();
    }
}
