# LinguaVoice AI v1.0.0-rc.1 — Final Manual Validation Checklist

Use this checklist when validating the packaged Windows application (`LinguaVoiceAI.exe` or installed via `LinguaVoiceAI-Setup-1.0.0-rc.1.exe`) with a real microphone:

- [ ] **Offline Startup**: Disconnect Wi-Fi/Ethernet and double-click `LinguaVoiceAI.exe`. Confirm status transitions (`Starting LinguaVoice AI` -> `Checking model files` -> `Loading speech recognition` -> `Loading translation engine` -> `Ready to use`) and browser opens automatically.
- [ ] **Microphone Permission Handling**: Test both granting and denying browser microphone access; verify clear UI feedback and recovery after granting permission.
- [ ] **English Microphone Input**: Speak a natural English sentence; verify live preview, final transcript, and immediate English output.
- [ ] **Tamil Microphone Input**: Speak a Tamil sentence; verify native Tamil script and final semantic English translation.
- [ ] **Telugu Microphone Input**: Speak a Telugu sentence; verify native Telugu script and final English output.
- [ ] **Malayalam Microphone Input**: Speak a Malayalam sentence; verify native Malayalam script and final English output.
- [ ] **Hindi Microphone Input**: Speak a Hindi sentence; verify native Devanagari script and final English output.
- [ ] **Mixed-Language Speech**: Speak intra-sentence code-switching (e.g., `"நான் tomorrow college போகிறேன்"`, `"मैं tomorrow office जाऊंगा"`).
- [ ] **Long Sentences**: Speak a 15–25 second continuous sentence without artificial truncation.
- [ ] **Five-Minute Continuous Conversation**: Run Conversation Mode continuously for 5 minutes; verify no missing sentences, no UI freeze, and clean final flush on Stop.
- [ ] **Performance Modes**: Switch between **Fast**, **Balanced**, **Accuracy**, and **Auto** modes in Settings; verify persistence across restarts.
- [ ] **Application Restart**: Click **Stop & Exit**, relaunch `LinguaVoiceAI.exe`, and confirm clean startup with no duplicate processes.
