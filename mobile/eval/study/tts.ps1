param($out)
Add-Type -AssemblyName System.Speech
$fmt = New-Object System.Speech.AudioFormat.SpeechAudioFormatInfo(16000, [System.Speech.AudioFormat.AudioBitsPerSample]::Sixteen, [System.Speech.AudioFormat.AudioChannel]::Mono)
function Say($file, $text, $rate) { $s = New-Object System.Speech.Synthesis.SpeechSynthesizer; $s.SelectVoice("Microsoft Zira Desktop"); $s.Rate = $rate; $s.SetOutputToWaveFile("$out\$file", $fmt); $s.Speak($text); $s.Dispose() }
Say "study_read.wav" "A triangle has three sides and three angles. The three angles of any triangle always add up to one hundred and eighty degrees." -1
Say "study_live.wav" "What is the capital of India?" -1
Say "study_live2.wav" "What does Ohm's law say?" -1
Say "study_live3.wav" "What is the formula for the nth term of an arithmetic progression?" -1
