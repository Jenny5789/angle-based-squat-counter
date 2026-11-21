# README diagram renderer: captures each <section id> in diagrams.html with Edge headless
# and saves it as ../images/<id>.png (relative to this script), 1500px wide, bottom whitespace trimmed.
# Usage (from repo root):
#   powershell -ExecutionPolicy Bypass -File docs\diagrams\render.ps1             # all sections
#   powershell -ExecutionPolicy Bypass -File docs\diagrams\render.ps1 -Only flow  # one section
param([string]$Only)
$ErrorActionPreference = 'Stop'

$here = Split-Path -Parent $MyInvocation.MyCommand.Path
$htmlPath = Join-Path $here 'diagrams.html'
$outDir = Join-Path (Split-Path -Parent $here) 'images'
if (-not (Test-Path $outDir)) { New-Item -ItemType Directory -Path $outDir | Out-Null }
$edge = 'C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe'

# section ids are read from the html, so new sections need no script change
$html = [System.IO.File]::ReadAllText($htmlPath, [System.Text.Encoding]::UTF8)
$html = [regex]::Replace($html, '(?s)<!--.*?-->', '')   # ignore section examples written inside comments
$sections = [regex]::Matches($html, '<section id="([^"]+)"') | ForEach-Object { $_.Groups[1].Value }
if ($Only) { $sections = @($Only) }

$src = ([System.Uri]$htmlPath).AbsoluteUri
$profileDir = Join-Path $env:TEMP 'readme-diagram-edge'
$scale = 1.5

Add-Type -AssemblyName System.Drawing
if (-not ('DiagramTrim' -as [type])) {
  Add-Type -ReferencedAssemblies System.Drawing -TypeDefinition @'
using System; using System.Drawing; using System.Drawing.Imaging; using System.Runtime.InteropServices;
public static class DiagramTrim {
  public static int LastContentRow(Bitmap b) {
    var d = b.LockBits(new Rectangle(0, 0, b.Width, b.Height), ImageLockMode.ReadOnly, PixelFormat.Format32bppArgb);
    byte[] buf = new byte[d.Stride * b.Height];
    Marshal.Copy(d.Scan0, buf, 0, buf.Length);
    b.UnlockBits(d);
    for (int y = b.Height - 1; y >= 0; y--) {
      int o = y * d.Stride;
      for (int x = 0; x < b.Width; x++) {
        int i = o + x * 4;
        if (buf[i] < 245 || buf[i + 1] < 245 || buf[i + 2] < 245) return y;
      }
    }
    return 0;
  }
}
'@
}

foreach ($s in $sections) {
  $raw = Join-Path $env:TEMP "readme-diagram-$s-raw.png"
  if (Test-Path $raw) { Remove-Item $raw }
  $edgeArgs = @('--headless=new', '--disable-gpu', '--hide-scrollbars', "--user-data-dir=`"$profileDir`"",
                "--force-device-scale-factor=$scale", '--window-size=1000,2600', '--virtual-time-budget=4000',
                "--screenshot=`"$raw`"", "`"$src#$s`"")
  Start-Process -FilePath $edge -ArgumentList $edgeArgs -Wait -WindowStyle Hidden
  if (-not (Test-Path $raw)) { throw "capture failed: $s" }

  $img = [System.Drawing.Bitmap]::FromFile($raw)
  $bottom = [DiagramTrim]::LastContentRow($img)
  $h = [Math]::Min($img.Height, $bottom + 1 + [int](28 * $scale))
  $crop = $img.Clone((New-Object System.Drawing.Rectangle 0, 0, $img.Width, $h), $img.PixelFormat)
  $img.Dispose()
  $out = Join-Path $outDir "$s.png"
  $crop.Save($out, [System.Drawing.Imaging.ImageFormat]::Png)
  "{0,-18} {1}x{2}  {3} KB" -f $s, $crop.Width, $crop.Height, [int]((Get-Item $out).Length / 1KB)
  $crop.Dispose()
  Remove-Item $raw
}
