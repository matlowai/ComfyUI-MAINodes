# MAI Audio Out (signed)

Saves sound and marks the file as AI-generated with a signed Content Credential, made on your computer. Use it in place of Save Audio.

- **format**: FLAC (lossless), MP3, WAV (16-bit, cannot hold the workflow) or Opus. Opus cannot be signed yet and needs **signing** off.
- **bitrate**: MP3 and Opus only.
- **provider**: fill it in if you run this for other people. **system_version**: your own name for the model, if the workflow's is unclear.
- **ai_action**: auto or generated for new sound, altered if AI changed a recording.
- **signing**: on by default. Off saves without a signature or label. It is your responsibility to determine whether you need one.

Check a file with [MATLOWAI Verify](https://huggingface.co/spaces/MATLOWAI/verify).
