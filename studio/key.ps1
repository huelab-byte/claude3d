# The small window that asks for the ElevenLabs key.      .\studio key       in Claude:  /set-api-key
#
# The key goes from this window straight into the file .env.local, and once to ElevenLabs to see whether it works.
# It is never printed and never part of a command. Claude, who may have opened the window, only reads the one line at the end:
# works, saved, or closed without a key.
param([string]$File = (Join-Path (Split-Path $PSScriptRoot) ".env.local"))
$ErrorActionPreference = "Stop"
$NAME = "ELEVENLABS_API_KEY"
$PAGE = "https://elevenlabs.io/app/developers/api-keys"
$ASK = "https://api.elevenlabs.io/v1/user/subscription"
$script:end = "Nothing was changed: the window was closed without a key."

# what people really paste: spaces, a line end, quotes, sometimes the whole line of the file
function Get-Clean($text) { (($text -replace '[\s\u200b-\u200f\u2060\ufeff"''`]', '') -replace '^(export)?(ELEVEN\w*|xi-api-key)[=:]', '') }

function Save-Key($key) {
    $example = Join-Path (Split-Path $File) ".env.example"
    $text = if (Test-Path -LiteralPath $File) { [IO.File]::ReadAllText($File) } elseif (Test-Path -LiteralPath $example) { [IO.File]::ReadAllText($example) } else { "" }
    $end = if ($text -and -not $text.Contains("`r`n")) { "`n" } else { "`r`n" }
    $line = [regex]"(?m)^[ \t]*(?:export[ \t]+)?$NAME[ \t]*=[^\r\n]*"
    if ($line.IsMatch($text)) { $at = $line.Match($text); $text = $text.Substring(0, $at.Index) + "$NAME=$key" + $text.Substring($at.Index + $at.Length) }
    else { if ($text -and -not $text.EndsWith("`n")) { $text += $end }; $text += "$NAME=$key$end" }
    [IO.File]::WriteAllText($File, $text, (New-Object Text.UTF8Encoding $false))
}

# good: ElevenLabs knows the key. wrong: it does not. unsure: it did not answer, or something else is the matter
function Get-Verdict($code, $text) {
    if ($code -eq 200) {
        $left = ""; try { $j = $text | ConvertFrom-Json; $left = ([long]$j.character_limit - [long]$j.character_count).ToString("N0", [Globalization.CultureInfo]::InvariantCulture) + " credits left" } catch { }
        return "good", $left
    }
    if ($text -match "permission") { return "good", "" }                     # a real key that may not look at the account
    if ($text -match "unusual_activity") { return "wrong", "ElevenLabs has stopped the free account here. Is a VPN on?" }
    if ($code -eq 401 -or $text -match "invalid_api_key") { return "wrong", "ElevenLabs does not know this key. Please copy it again." }
    if ($code -eq 403) { return "wrong", "ElevenLabs refuses this key. Please make a new one." }
    return "unsure", ""
}

try {
    if (-not [Environment]::UserInteractive) { throw "no desktop" }
    Add-Type -AssemblyName PresentationFramework, System.Net.Http
    [Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12
    $one = New-Object Threading.Mutex $false, "Local\CartoonStudioKey"
    $free = try { $one.WaitOne(0) } catch [Threading.AbandonedMutexException] { $true }
    if (-not $free) { "The window is already open. Please look at the screen."; exit 0 }

    $win = [Windows.Markup.XamlReader]::Parse(@'
<Window xmlns="http://schemas.microsoft.com/winfx/2006/xaml/presentation" xmlns:x="http://schemas.microsoft.com/winfx/2006/xaml"
        Title="Cartoon Studio" Width="520" SizeToContent="Height" ResizeMode="NoResize" WindowStartupLocation="CenterScreen" Topmost="True"
        Background="#FFFCF7" FontFamily="Segoe UI" FontSize="15" Foreground="#2B2722" UseLayoutRounding="True">
  <Window.Resources>
    <Style TargetType="Button">
      <Setter Property="Height" Value="42"/><Setter Property="Padding" Value="20,0"/><Setter Property="FontSize" Value="15"/><Setter Property="Cursor" Value="Hand"/>
      <Setter Property="Background" Value="#EFE8DC"/><Setter Property="Foreground" Value="#2B2722"/>
      <Setter Property="Template"><Setter.Value>
        <ControlTemplate TargetType="Button">
          <Border x:Name="b" CornerRadius="10" Background="{TemplateBinding Background}" BorderBrush="#2B2722" BorderThickness="0">
            <ContentPresenter HorizontalAlignment="Center" VerticalAlignment="Center" Margin="{TemplateBinding Padding}"/>
          </Border>
          <ControlTemplate.Triggers>
            <Trigger Property="IsMouseOver" Value="True"><Setter TargetName="b" Property="Opacity" Value="0.86"/></Trigger>
            <Trigger Property="IsKeyboardFocused" Value="True"><Setter TargetName="b" Property="BorderThickness" Value="2"/></Trigger>
            <Trigger Property="IsEnabled" Value="False"><Setter TargetName="b" Property="Opacity" Value="0.45"/></Trigger>
          </ControlTemplate.Triggers>
        </ControlTemplate>
      </Setter.Value></Setter>
    </Style>
  </Window.Resources>
  <StackPanel Margin="32,26,32,28">
    <StackPanel Orientation="Horizontal">
      <Border x:Name="badge" Width="46" Height="46" CornerRadius="13" Background="#6D4AFF">
        <Path Width="29" Stretch="Uniform" Stroke="White" StrokeThickness="3.6" StrokeStartLineCap="Round" StrokeEndLineCap="Round" StrokeLineJoin="Round" Data="M49 50 H90 M72 50 V67 M88 50 V63 M11 50 A19 19 0 1 0 49 50 A19 19 0 1 0 11 50"/>
      </Border>
      <TextBlock Text="Your ElevenLabs key" FontSize="25" FontWeight="SemiBold" VerticalAlignment="Center" Margin="15,0,0,3"/>
    </StackPanel>
    <TextBlock x:Name="lead" Text="It gives your characters their voices. Paste it here:" Margin="0,18,0,10"/>
    <Border x:Name="ring" CornerRadius="10" BorderBrush="#CFC5B4" BorderThickness="2" Background="White" Padding="12,0">
      <PasswordBox x:Name="box" Height="44" BorderThickness="0" Background="Transparent" FontSize="19" VerticalContentAlignment="Center" AutomationProperties.Name="ElevenLabs key"/>
    </Border>
    <TextBlock FontSize="13.5" Foreground="#756C5F" Margin="2,9,0,0">It stays on this computer, in the file .env.local.<LineBreak/>Claude does not see it.</TextBlock>
    <TextBlock x:Name="say" FontSize="16" FontWeight="SemiBold" TextWrapping="Wrap" MinHeight="24" Margin="2,14,0,14" AutomationProperties.LiveSetting="Assertive"/>
    <Grid>
      <Button x:Name="get" Content="Get a free key" HorizontalAlignment="Left"/>
      <StackPanel Orientation="Horizontal" HorizontalAlignment="Right">
        <Button x:Name="later" Content="Later" IsCancel="True" Margin="0,0,10,0"/>
        <Button x:Name="save" Content="Save" IsDefault="True" Background="#6D4AFF" Foreground="White" FontWeight="SemiBold" Padding="30,0"/>
      </StackPanel>
    </Grid>
  </StackPanel>
</Window>
'@)
}
catch {
    "No window can be shown here. Please open the file .env.local yourself, in Notepad for example, paste the key behind $NAME= and save."
    exit 1
}
$box, $ring, $say, $get, $later, $save, $lead = "box", "ring", "say", "get", "later", "save", "lead" | ForEach-Object { $win.FindName($_) }
foreach ($f in $File, (Join-Path (Split-Path $File) ".env")) {
    if ((Test-Path -LiteralPath $f) -and [IO.File]::ReadAllText($f) -match '(?m)^[ \t]*(?:export[ \t]+)?ELEVEN\w*K\w*[ \t]*=[ \t]*[^\s#]') { $lead.Text = "There is a key already. A new one takes its place:"; break }
}
$net = New-Object Net.Http.HttpClient; $net.Timeout = [TimeSpan]::FromSeconds(20)
$wait = New-Object Windows.Threading.DispatcherTimer; $wait.Interval = [TimeSpan]::FromMilliseconds(150)
$gone = New-Object Windows.Threading.DispatcherTimer; $gone.Interval = [TimeSpan]::FromMinutes(45)

function Show-Text($text, $colour) { $say.Text = $text; $say.Foreground = $colour; $ring.BorderBrush = $colour }
function Set-Busy($yes) { $box.IsEnabled = $save.IsEnabled = $get.IsEnabled = -not $yes }

$get.Add_Click({                                                          # the page of ElevenLabs comes up; this window makes room and stays in sight
    Start-Process $PAGE
    $room = [Windows.SystemParameters]::WorkArea; $win.Left = $room.Right - $win.ActualWidth - 16; $win.Top = $room.Bottom - $win.ActualHeight - 16
    Show-Text "Sign in, press Create Key, copy it, paste it above." "#6D4AFF"; [void]$box.Focus()
})
$save.Add_Click({
    $script:key = Get-Clean $box.Password
    if (-not $script:key) { Show-Text "Paste the key first." "#B3261E"; [void]$box.Focus(); return }
    if ($script:key -notmatch '^[A-Za-z0-9_-]{20,200}$') { Show-Text "This does not look like a key. Please copy it again." "#B3261E"; $box.Clear(); [void]$box.Focus(); return }
    Set-Busy $true; Show-Text "Checking ..." "#756C5F"
    $q = New-Object Net.Http.HttpRequestMessage ([Net.Http.HttpMethod]::Get), $ASK; $q.Headers.Add("xi-api-key", $script:key)
    $script:task = $net.SendAsync($q); $wait.Start()
})
$wait.Add_Tick({
    if (-not $script:task.IsCompleted) { return }
    $wait.Stop()
    if ($script:task.IsFaulted -or $script:task.IsCanceled) { $what, $more = "unsure", "" }
    else { $a = $script:task.Result; $what, $more = Get-Verdict ([int]$a.StatusCode) $a.Content.ReadAsStringAsync().Result }
    if ($what -eq "wrong") { Set-Busy $false; Show-Text $more "#B3261E"; $box.Clear(); [void]$box.Focus(); return }
    try { Save-Key $script:key }
    catch { Set-Busy $false; Show-Text "The file .env.local could not be written. Is it open somewhere?" "#B3261E"; return }
    if ($what -eq "good") { $t = "The key works" + $(if ($more) { ": $more." } else { "." }); $script:end = "Saved. $t" }
    else { $t = "Saved. ElevenLabs could not be asked right now."; $script:end = "Saved, but not checked: ElevenLabs could not be reached. Look again later: .\studio doctor" }
    Show-Text $t "#1E7F43"; $box.Clear(); $later.Visibility = $get.Visibility = $save.Visibility = "Collapsed"
    $gone.Stop(); $gone.Interval = [TimeSpan]::FromSeconds(3); $gone.Start()
})
$gone.Add_Tick({ $gone.Stop(); $win.Close() })                            # after the good news it closes by itself, and when nobody comes
$win.Add_Loaded({
    [void]$win.Activate(); [void]$box.Focus(); $gone.Start()
    $v = New-Object Windows.Media.DrawingVisual; $c = $v.RenderOpen(); $c.DrawRectangle((New-Object Windows.Media.VisualBrush $win.FindName("badge")), $null, (New-Object Windows.Rect 0, 0, 64, 64)); $c.Close()
    $icon = New-Object Windows.Media.Imaging.RenderTargetBitmap 64, 64, 96, 96, ([Windows.Media.PixelFormats]::Pbgra32); $icon.Render($v); $win.Icon = $icon          # its own sign in the taskbar instead of that of PowerShell
})
$win.Add_Closed({ $wait.Stop(); $gone.Stop(); $net.Dispose() })
[void]$win.ShowDialog()
$script:key = $null; $one.ReleaseMutex()
$script:end
