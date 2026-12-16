# Study-feature check on the emulator (no camera, no microphone)

Debug builds take `--es study all`: `ChatViewModel.runStudy()` runs page scan, copy check, read-aloud,
hands-free voice turns and the animation questions through the same functions the buttons call, with
test files in place of the camera and the mic. Results: logcat `STUDY` lines and `files/study.out.txt`.

All inputs are our own: a printed page in Hindi and English, two handwritten copies of practice
question p02 (right / with a mistake), and clips from the Windows voice (read_v1 passage r05, two questions).

    python make_inputs.py <dir>                         # study_page.jpg, study_copy_ok.jpg, study_copy_bad.jpg
    powershell -File tts.ps1 -out <dir>                 # study_read.wav, study_live.wav, study_live2.wav
    adb push <dir>/study_* /sdcard/Android/data/ai.anulm.mobile/files/
    adb shell am start -n ai.anulm.mobile/.MainActivity --es study all

Not covered here: the real microphone loop (VAD, barge-in, echo canceller) and the camera hand-off;
those need the phone.
