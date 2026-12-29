# Q221  Two-dimensional quantization for geometry-aware audio coding

table(7, "Table 2", [
    {"metric":"UTMOS","direction":"higher"},
    {"metric":"PESQ","direction":"higher"},
    {"metric":"STOI","direction":"higher"},
], [
    ({"method":"GT","model":"GT"}, "4.09 - -"),
    ({"method":"DAC","model":"DAC","format":"Nq=12, 600 token/s"}, "4.00 4.15 0.95"),
    ({"method":"Encodec","model":"Encodec","format":"Nq=8, 600 token/s"}, "3.09 3.18 0.94"),
    ({"method":"Q2D2","model":"Q2D2","format":"Nq=1, 333 token/s"}, "4.07 3.79 0.96"),
    ({"method":"Encodec","model":"Encodec","format":"Nq=2, 150 token/s"}, "1.58 1.94 0.85"),
    ({"method":"DAC","model":"DAC","format":"Nq=2, 100 token/s"}, "1.29 1.40 0.73"),
    ({"method":"SpeechTokenizer","model":"SpeechTokenizer","format":"Nq=2, 100 token/s"}, "2.28 1.59 0.77"),
    ({"method":"Mimi","model":"Mimi","format":"Nq=8, 100 token/s"}, "3.56 2.80 0.91"),
    ({"method":"X-codec","model":"X-codec","format":"Nq=2, 100 token/s"}, "4.21 2.88 0.86"),
    ({"method":"Q2D2","model":"Q2D2","format":"Nq=1, 166 token/s"}, "4.07 3.36 0.95"),
    ({"method":"BigCodec","model":"BigCodec","format":"Nq=1, 80 token/s"}, "4.11 3.27 0.93"),
    ({"method":"WavTokenizer","model":"WavTokenizer","format":"Nq=1, 75 token/s"}, "3.79 2.63 0.90"),
    ({"method":"Mimi","model":"Mimi","format":"Nq=6, 75 token/s"}, "3.38 2.51 0.89"),
    ({"method":"Encodec","model":"Encodec","format":"Nq=1, 75 token/s"}, "1.25 1.48 0.77"),
    ({"method":"DAC","model":"DAC","format":"Nq=1, 50 token/s"}, "1.25 1.20 0.62"),
    ({"method":"SpeechTokenizer","model":"SpeechTokenizer","format":"Nq=1, 50 token/s"}, "1.27 1.30 0.64"),
    ({"method":"Mimi","model":"Mimi","format":"Nq=4, 50 token/s"}, "3.03 2.09 0.85"),
    ({"method":"StableCodec","model":"StableCodec","format":"Nq=2, 50 token/s"}, "4.23 2.91 0.91"),
    ({"method":"SemantiCodec","model":"SemantiCodec","format":"Nq=2, 50 token/s"}, "2.71 2.18 0.84"),
    ({"method":"X-codec","model":"X-codec","format":"Nq=1, 50 token/s"}, "4.05 2.38 0.83"),
    ({"method":"X-codec2","model":"X-codec2","format":"Nq=1, 50 token/s"}, "4.13 3.04 0.92"),
    ({"method":"WavTokenizer","model":"WavTokenizer","format":"Nq=1, 40 token/s"}, "3.57 2.06 0.85"),
    ({"method":"Q2D2","model":"Q2D2","format":"Nq=1, 66 token/s"}, "4.04 2.50 0.92"),
],
    benchmark="LibriSpeech",
    split="test-clean",
    protocol="Objective waveform reconstruction")

coverage("Table 2 includes ground-truth waveforms and all codec configurations for LibriSpeech test-clean. Other environments, subjective evaluations, representation tasks and grid ablations remain untranscribed.")
