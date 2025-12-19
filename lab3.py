import numpy as np
import matplotlib.pyplot as plt
import time
import os
import math


output_dir = "lab3_results"
os.makedirs(output_dir, exist_ok=True)


n = 8
N = 10 + n       # 18
np.random.seed(0)
f = np.random.rand(N)  # випадковий сигнал



def DFT(x):
    """Пряма реалізація ДПФ (O(N^2)) з підрахунком операцій."""
    N = len(x)
    X = np.zeros(N, dtype=complex)
    start = time.perf_counter()

    mult_count = 0
    add_count = 0

    for k in range(N):
        s = 0 + 0j
        for n in range(N):
            angle = -2j * np.pi * k * n / N
            s += x[n] * np.exp(angle)
            mult_count += 1
            add_count += 1
        X[k] = s

    elapsed = time.perf_counter() - start
    return X, elapsed, mult_count, add_count




def FFT(x, depth=0, counters=None):
    """
    Рекурсивний алгоритм Cooley–Tukey.
    Підраховує операції множення та додавання.
    """
    N = len(x)

    # ініціалізація лічильників
    if counters is None:
        counters = {"mult": 0, "add": 0}

    # База рекурсії
    if N == 1:
        return x, counters

    # Парні та непарні індекси
    X_even, counters = FFT(x[::2], depth + 1, counters)
    X_odd, counters = FFT(x[1::2], depth + 1, counters)

    X = np.zeros(N, dtype=complex)

    for k in range(N // 2):
        w = np.exp(-2j * np.pi * k / N)   # множення на корінь
        counters["mult"] += 1

        t = w * X_odd[k]
        counters["mult"] += 1
        counters["add"] += 1

        X[k] = X_even[k] + t
        X[k + N // 2] = X_even[k] - t
        counters["add"] += 2

    return X, counters



# ---- Запуск DFT ----
X_dft, time_dft, mult_dft, add_dft = DFT(f)

# ---- Запуск FFT ----
start_fft = time.perf_counter()
X_fft, counters_fft = FFT(f)
time_fft = time.perf_counter() - start_fft

mult_fft = counters_fft["mult"]
add_fft = counters_fft["add"]



plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.stem(np.abs(X_dft))
plt.title("Амплітудний спектр DFT")
plt.xlabel("k")
plt.ylabel("|X[k]|")

plt.subplot(1, 2, 2)
plt.stem(np.abs(X_fft))
plt.title("Амплітудний спектр FFT")
plt.xlabel("k")
plt.ylabel("|X[k]|")

plt.tight_layout()
plt.savefig(os.path.join(output_dir, "spectra_comparison.png"))
plt.close()


report_path = os.path.join(output_dir, "report.txt")

with open(report_path, "w", encoding="utf-8") as fout:
    fout.write("Лабораторна робота №3 — Швидке перетворення Фур’є (ШПФ)\n")
    fout.write("="*70 + "\n\n")

    fout.write("Вхідні дані з роботи №2:\n")
    fout.write(f"Сигнал f[n]: {np.round(f, 4).tolist()}\n\n")

    fout.write("=== DFT (ручна реалізація) ===\n")
    fout.write(f"Час виконання: {time_dft:.6f} c\n")
    fout.write(f"Операцій множення: {mult_dft}\n")
    fout.write(f"Операцій додавання: {add_dft}\n\n")

    fout.write("=== FFT (Cooley–Tukey) ===\n")
    fout.write(f"Час виконання: {time_fft:.6f} c\n")
    fout.write(f"Операцій множення: {mult_fft}\n")
    fout.write(f"Операцій додавання: {add_fft}\n\n")

    fout.write("=== Висновки ===\n")
    fout.write("DFT працює зі складністю O(N^2), тоді як FFT — O(N log N).\n")
    fout.write("FFT значно швидший і потребує набагато менше арифметичних операцій.\n")

print("\nГотово. Файли створено у папці 'lab3_results'.")
print(os.listdir(output_dir))
