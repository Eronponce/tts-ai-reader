import os
os.environ.setdefault("COQUI_TOS_AGREED", "1")

import threading
import time

import torch
from TTS.api import TTS

TEXT_A = "Este e o primeiro texto de teste, falado pela thread numero um, com uma frase de tamanho razoavel para o teste."
TEXT_B = "Este e o segundo texto de teste, falado pela thread numero dois, tambem com uma frase de tamanho parecido para comparar direito."

print("Loading two separate XTTS instances...")
t0 = time.time()
tts_1 = TTS("tts_models/multilingual/multi-dataset/xtts_v2").to("cuda")
tts_2 = TTS("tts_models/multilingual/multi-dataset/xtts_v2").to("cuda")
print(f"Loaded both in {time.time()-t0:.1f}s")
print(f"GPU memory allocated: {torch.cuda.memory_allocated()/1024/1024:.0f} MB")

results = {}
errors = {}


def run(label, tts_instance, text, n_repeats=3):
    try:
        speaker = tts_instance.speakers[0]
        for i in range(n_repeats):
            t0 = time.time()
            wav = tts_instance.tts(text=text, speaker=speaker, language="pt", split_sentences=False)
            elapsed = time.time() - t0
            results.setdefault(label, []).append((len(wav) / tts_instance.synthesizer.output_sample_rate, elapsed))
    except Exception as e:
        errors[label] = e


# Concurrent run: each thread uses its OWN model instance
t0 = time.time()
t_a = threading.Thread(target=run, args=("conc_a", tts_1, TEXT_A))
t_b = threading.Thread(target=run, args=("conc_b", tts_2, TEXT_B))
t_a.start()
t_b.start()
t_a.join()
t_b.join()
concurrent_total = time.time() - t0

print(f"\nConcurrent total (2 instances, 3 generations each = 6 total): {concurrent_total:.1f}s")
if errors:
    print("ERRORS:", errors)
else:
    for label, runs in results.items():
        for dur, elapsed in runs:
            print(f"  {label}: generated {dur:.1f}s of audio in {elapsed:.1f}s")

print(f"\nFinal GPU memory allocated: {torch.cuda.memory_allocated()/1024/1024:.0f} MB")
