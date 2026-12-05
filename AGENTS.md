# Phosphor harness instructions

- Never use or try eSpeak or eSpeak NG. Keep both out of runtime dependencies, tests, demos, and fallback paths.
- Use the existing Sophon Talker and authorized cloned voice for Phosphor speech. Stream opted-in reasoning from the backplane's structured reasoning deltas. Stop its audio as soon as ordinary speech takes over.
- Never use regex reward hacking. Do not turn failed or held-out utterances into phrase rules, forced tool calls, or scripted answers to improve evaluation scores. Score model-native tool use from the calls the model emits, and report harness routing separately.
- For every completed Phosphor Harness feature, commit and push the source to GitHub and publish a new `phosphor-harness` version to npm after qualification. Verify the remote commit and the public package before reporting the feature shipped. For Egg changes, also verify the running device uses the released runtime code.
- Qualify Egg voice features through the deployed production service and its live microphone, model, tools, settings, and speaker. Use that end-to-end path for production readiness and report isolated component evidence separately.
