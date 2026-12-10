param([string]$dir)
Add-Type -AssemblyName System.Speech
$s = New-Object System.Speech.Synthesis.SpeechSynthesizer
$fmt = New-Object System.Speech.AudioFormat.SpeechAudioFormatInfo(16000, [System.Speech.AudioFormat.AudioBitsPerSample]::Sixteen, [System.Speech.AudioFormat.AudioChannel]::Mono)
$i = 0
Get-Content -Encoding UTF8 (Join-Path $dir "commands.txt") | ForEach-Object {
  $p = $_.Split("|"); $s.SelectVoice($(if ($i % 2 -eq 0) { "Microsoft Zira Desktop" } else { "Microsoft David Desktop" }))
  $s.SetOutputToWaveFile((Join-Path $dir ("say-" + $p[0] + ".wav")), $fmt); $s.Speak($p[1]); $i++
}
$s.SetOutputToNull()
