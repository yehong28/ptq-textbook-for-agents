# ICLR | Vem6FQvRvq

table(
    8, "Table 2",
    [
        {"benchmark": "AIME-2024","metric": "pass@1","direction": "higher"},
        {"benchmark": "AIME-2024","metric": "Voting","direction": "higher"},
        {"benchmark": "AIME-2025","metric": "pass@1","direction": "higher"},
        {"benchmark": "AIME-2025","metric": "Voting","direction": "higher"},
        {"benchmark": "CMIMC-2024","metric": "pass@1","direction": "higher"},
        {"benchmark": "CMIMC-2024","metric": "Voting","direction": "higher"},
        {"benchmark": "LiveCode","metric": "pass@1","direction": "higher"},
    ],
    [
        ({"method": "Baseline","kv_bits": "16-16","model": "DeepSeek-Qwen-7B","hardware": "(1×4090-24G)"}, "41.04±6.74 63.33 30.00±3.33 36.67 27.29±5.17 43.33 26.29±1.34"),
        ({"method": "RotateKV (BS=32,40)","kv_bits": "2-2","model": "DeepSeek-Qwen-7B","hardware": "(1×4090-24G)"}, "0.00±0.00 0.00 0.00±0.00 0.00 0.00±0.00 0.00 0.00±0.00"),
        ({"method": "MiKV (BS=32)","kv_bits": "2/16-2/16","model": "DeepSeek-Qwen-7B","hardware": "(1×4090-24G)"}, "0.00±0.00 0.00 0.63±0.02 3.33 2.29±0.02 3.33 5.86±0.85"),
        ({"method": "MiKV (BS=40)","kv_bits": "2-2","model": "DeepSeek-Qwen-7B","hardware": "(1×4090-24G)"}, "0.00±0.00 0.00 0.00±0.00 0.00 0.00±0.00 0.00 0.00±0.00"),
        ({"method": "KIVI (BS=32,40)","kv_bits": "2-2","model": "DeepSeek-Qwen-7B","hardware": "(1×4090-24G)"}, "32.08±5.25 43.33 24.58±3.51 33.33 20.83±3.63 23.33 19.00±2.37"),
        ({"method": "PM-KVQ (BS=32)","kv_bits": "2/4-2/4","model": "DeepSeek-Qwen-7B","hardware": "(1×4090-24G)"}, "40.21±5.71 66.67 28.96±4.20 40.00 25.83±5.20 40.00 24.71±1.48"),
        ({"method": "PM-KVQ (BS=40)","kv_bits": "2-2","model": "DeepSeek-Qwen-7B","hardware": "(1×4090-24G)"}, "40.00±5.40 60.00 28.12±4.71 33.33 26.46±4.64 40.00 24.57±1.42"),
        ({"method": "Baseline","kv_bits": "16-16","model": "DeepSeek-LLaMA-8B","hardware": "(1×4090-24G)"}, "44.17±4.49 66.67 30.63±6.58 50.00 26.67±4.41 36.67 32.14±1.99"),
        ({"method": "RotateKV (BS=6,8)","kv_bits": "4-4","model": "DeepSeek-LLaMA-8B","hardware": "(1×4090-24G)"}, "42.92±3.89 66.67 27.29±6.48 40.00 26.46±5.33 30.00 32.00±1.56"),
        ({"method": "MiKV (BS=6)","kv_bits": "4/16-4/16","model": "DeepSeek-LLaMA-8B","hardware": "(1×4090-24G)"}, "35.63±7.14 66.67 24.79±3.72 36.67 25.21±3.53 33.33 27.00±1.30"),
        ({"method": "MiKV (BS=8)","kv_bits": "4-4","model": "DeepSeek-LLaMA-8B","hardware": "(1×4090-24G)"}, "41.67±6.56 60.00 26.46±7.02 43.33 22.92±4.84 26.67 29.71±1.67"),
        ({"method": "KIVI (BS=6,8)","kv_bits": "4-4","model": "DeepSeek-LLaMA-8B","hardware": "(1×4090-24G)"}, "41.25±6.65 60.00 27.92±4.70 46.67 26.25±4.98 36.67 30.29±1.76"),
        ({"method": "PM-KVQ (BS=6)","kv_bits": "4/8-4/8","model": "DeepSeek-LLaMA-8B","hardware": "(1×4090-24G)"}, "47.71±6.84 73.33 31.25±5.64 50.00 28.13±4.08 36.67 31.71±0.86"),
        ({"method": "PM-KVQ (BS=8)","kv_bits": "4-4","model": "DeepSeek-LLaMA-8B","hardware": "(1×4090-24G)"}, "43.33±5.57 63.33 31.25±5.64 50.00 28.96±5.10 40.00 31.57±1.17"),
        ({"method": "Baseline","kv_bits": "16-16","model": "DeepSeek-Qwen-14B","hardware": "(1×A100-40G)"}, "68.13±7.26 80.00 50.00±5.77 60.00 49.58±4.84 66.67 45.71±1.34"),
        ({"method": "KIVI (BS=12,16)","kv_bits": "2-2","model": "DeepSeek-Qwen-14B","hardware": "(1×A100-40G)"}, "48.13±4.85 70.00 33.96±3.17 43.33 27.71±3.67 33.33 34.43±3.11"),
        ({"method": "PM-KVQ (BS=12)","kv_bits": "2/4-2/4","model": "DeepSeek-Qwen-14B","hardware": "(1×A100-40G)"}, "67.71±6.94 80.00 46.67±7.36 60.00 47.71±4.20 60.00 42.14±0.95"),
        ({"method": "PM-KVQ (BS=16)","kv_bits": "2-2","model": "DeepSeek-Qwen-14B","hardware": "(1×A100-40G)"}, "63.33±4.08 83.33 42.08±6.55 60.00 46.67±5.27 70.00 41.86±1.78"),
        ({"method": "Baseline","kv_bits": "16-16","model": "DeepSeek-Qwen-32B","hardware": "(1×A100-80G)"}, "72.08±4.39 86.67 53.12±5.71 66.67 52.50±5.71 70.00 46.86±2.18"),
        ({"method": "KIVI (BS=12,16)","kv_bits": "2-2","model": "DeepSeek-Qwen-32B","hardware": "(1×A100-80G)"}, "63.96±6.89 83.33 45.42±5.38 60.00 40.63±5.17 56.67 40.43±1.10"),
        ({"method": "PM-KVQ (BS=12)","kv_bits": "2/4-2/4","model": "DeepSeek-Qwen-32B","hardware": "(1×A100-80G)"}, "69.17±5.95 83.33 48.54±5.89 60.00 51.25±4.70 66.67 43.57±1.64"),
        ({"method": "PM-KVQ (BS=16)","kv_bits": "2-2","model": "DeepSeek-Qwen-32B","hardware": "(1×A100-80G)"}, "67.29±4.89 83.33 48.96±7.33 63.33 50.42±7.16 73.33 43.57±0.62"),
        ({"method": "Baseline","kv_bits": "16-16","model": "QwQ-32B","hardware": "(1×A100-80G)"}, "78.54±4.85 86.67 67.71±3.48 76.67 71.25±3.51 80.00 54.71±0.74"),
        ({"method": "KIVI (BS=12,16)","kv_bits": "2-2","model": "QwQ-32B","hardware": "(1×A100-80G)"}, "61.25±5.51 76.67 51.67±5.27 63.33 48.33±5.77 63.33 41.86±1.21"),
        ({"method": "PM-KVQ (BS=12)","kv_bits": "2/4-2/4","model": "QwQ-32B","hardware": "(1×A100-80G)"}, "66.46±3.81 80.00 49.58±4.39 63.33 54.58±5.12 66.67 45.14±0.70"),
        ({"method": "PM-KVQ (BS=16)","kv_bits": "2-2","model": "QwQ-32B","hardware": "(1×A100-80G)"}, "67.29±3.38 76.67 49.79±6.29 70.00 56.67±3.91 73.33 44.57±0.40"),
    ],

)

coverage("Extracted Table 2 (p. 8). Bit width follows the K–V column, including mixed settings. The batch-size label remains part of the method. Ablation results are omitted. Other tables, figures and appendix results remain outside this extraction.")
