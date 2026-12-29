# Self-supervised learning with random-projection quantizer for speech recognition
splits=["dev","dev-other","test","test-other"]
table(4,"Table 1",[dict(split=k,protocol=f"Non-streaming, {lm}") for lm in ["No LM","With LM"] for k in splits],[
    (dict(method="wav2vec 2.0",model="wav2vec 2.0 0.3B"), "2.1 4.5 2.2 4.5 1.6 3.0 1.8 3.3"),
    (dict(method="HuBERT Large",model="HuBERT Large 0.3B"), "− − − − 1.5 3.0 1.9 3.3"),
    (dict(method="HuBERT X-Large",model="HuBERT X-Large 1.0B"), "− − − − 1.5 2.5 1.8 2.9"),
    (dict(method="w2v-Conformer XL",model="w2v-Conformer XL 0.6B"), "1.7 3.5 1.7 3.5 1.6 3.2 1.5 3.2"),
    (dict(method="w2v-BERT XL",model="w2v-BERT XL 0.6B"), "1.5 2.9 1.5 2.9 1.4 2.8 1.5 2.8"),
    (dict(method="BEST-RQ",model="BEST-RQ 0.6B"), "1.5 2.8 1.6 2.9 1.4 2.6 1.5 2.7"),
],benchmark="LibriSpeech",metric="WER",direction="lower",unit="%")
table(8,"Table 5",[dict(split=k,model=m) for m in ["Direct ASR 25M","Pretrain-finetune 0.6B"] for k in splits],[
    (dict(method="Random quantizer",protocol="Quantizer size 1M"), "58.8 78.8 57.9 72.8 1.5 2.8 1.6 2.9"),
    (dict(method="Projection VQ-VAE",protocol="Quantizer size 1M"), "61.4 74.8 60.9 75.2 1.5 2.8 1.6 2.9"),
    (dict(method="Transformer VQ-VAE",protocol="Quantizer size 10M"), "17.8 35.8 17.6 36.1 1.4 2.9 1.6 3.1"),
],benchmark="LibriSpeech",metric="WER",direction="lower",unit="%",notes="Quantization of speech representations.")
coverage("Non-streaming LibriSpeech and quantizer comparison in Tables 1 and 5. Omits streaming, multilingual and YT-U results.")
