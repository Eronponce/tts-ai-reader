import threading
import time

import numpy as np
import soundfile as sf

from engines import xtts_engine

TEXT_A = "Este e o primeiro texto de teste, falado pela thread numero um, com uma frase de tamanho razoavel para o teste."
TEXT_B = "Este e o segundo texto de teste, falado pela thread numero dois, tambem com uma frase de tamanho parecido para comparar direito."

# Warm up the model once before timing/concurrency tests.
xtts_engine.load_model()

results = {}
errors = {}


def run(label, text):
    try:
        t0 = time.time()
        audio, sr = xtts_engine.synthesize(text)
        results[label] = (audio, sr, time.time() - t0)
    except Exception as e:
        errors[label] = e


# --- Baseline: sequential timing ---
t0 = time.time()
run("seq_a", TEXT_A)
run("seq_b", TEXT_B)
sequential_total = time.time() - t0
print(f"Sequential total: {sequential_total:.1f}s "
      f"(a={results['seq_a'][2]:.1f}s, b={results['seq_b'][2]:.1f}s)")

# --- Concurrent: two threads calling synthesize() truly at the same time ---
t0 = time.time()
t_a = threading.Thread(target=run, args=("conc_a", TEXT_A))
t_b = threading.Thread(target=run, args=("conc_b", TEXT_B))
t_a.start()
t_b.start()
t_a.join()
t_b.join()
concurrent_total = time.time() - t0

print(f"Concurrent total: {concurrent_total:.1f}s")
if errors:
    print("ERRORS DURING CONCURRENT RUN:", errors)
else:
    print(f"  a={results['conc_a'][2]:.1f}s, b={results['conc_b'][2]:.1f}s")

    # Sanity: compare concurrent output against sequential output for the same text.
    for label_seq, label_conc in [("seq_a", "conc_a"), ("seq_b", "conc_b")]:
        seq_audio, seq_sr, _ = results[label_seq]
        conc_audio, conc_sr, _ = results[label_conc]
        seq_dur = len(seq_audio) / seq_sr
        conc_dur = len(conc_audio) / conc_sr
        print(f"{label_conc}: seq_duration={seq_dur:.2f}s concurrent_duration={conc_dur:.2f}s "
              f"(non-deterministic model, some variance is expected)")
        sf.write(f"{label_conc}.wav", conc_audio, conc_sr)

print(f"\nSpeedup from concurrency: {sequential_total / concurrent_total:.2f}x")
