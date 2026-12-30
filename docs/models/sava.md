# SAVA: speech and end-of-turn detection

SAVA scores mono 16 kHz audio every 640 samples (40 ms). Register a
`sava` model with task `turn`, mode `streaming` and the original
`sava-F16.gguf` or `sava-Q8_0.gguf`. This model detects activity and
the end of a conversational turn. It does not transcribe or label speakers.

Use `POST /v1/audio/vad` with the same multipart fields and stream lifecycle
as Silero. For example:

```sh
curl http://127.0.0.1:8080/v1/audio/vad -F model=sava -F stream_id=mic1 -F reset=true -F file=@start.wav
curl http://127.0.0.1:8080/v1/audio/vad -F model=sava -F stream_id=mic1 -F flush=true -F file=@end.wav
```

The `sava.v1` reply has two independent arrays. `turn[i]` refers to frame
`first_frame + i`. `speech[j]` refers to frame `speech_first_frame + j`.
Speech trails the turn head by `speech_lookahead_frames` (three frames).
Match by these absolute frame indices; do **not** shift the speech track again.
`input_samples` counts the real samples received so far. A flush emits one
last turn for a nonempty tail and drains outstanding speech scores. Do not
append synthetic silence or count padding as audio.

For offline use, register mode `offline` and call `/v1/tasks/run`. Both
tracks are in `custom_schema_output.data`. `probability` is the latest real
turn score. `complete` is true when it exceeds the optional `threshold`
(default 0.5). With no scores yet it is false. For custom pause policies,
use the frame tracks and keep the two clocks separate.

[Weights and license](https://huggingface.co/handy-computer/sava-gguf/tree/14148ff23a26fb049b8491388b9b23c3ddd05834).
