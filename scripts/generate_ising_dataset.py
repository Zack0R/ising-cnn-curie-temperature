import os
import numpy as np
import pandas as pd
from numba import njit

# ============================================================
# ------------------ N U M B A  C O R E ----------------------
# ============================================================

@njit
def inicializar_spins_2d(lado):
    spins = np.empty((lado, lado), dtype=np.int8)
    for i in range(lado):
        for j in range(lado):
            spins[i, j] = 1 if np.random.random() < 0.5 else -1
    return spins


@njit
def paso_metropolis_2d(spins, T, J=1.0):
    L = spins.shape[0]
    N = L * L

    p4 = np.exp(-4.0 * J / T)
    p8 = np.exp(-8.0 * J / T)

    for _ in range(N):
        i = np.random.randint(0, L)
        j = np.random.randint(0, L)

        s = spins[i, j]
        nn = (
            spins[(i + 1) % L, j]
            + spins[(i - 1) % L, j]
            + spins[i, (j + 1) % L]
            + spins[i, (j - 1) % L]
        )

        dE = 2.0 * J * s * nn

        if dE <= 0.0:
            spins[i, j] = -s
        else:
            r = np.random.random()
            if dE == 4.0 * J:
                if r < p4:
                    spins[i, j] = -s
            elif dE == 8.0 * J:
                if r < p8:
                    spins[i, j] = -s
            else:
                if r < np.exp(-dE / T):
                    spins[i, j] = -s

    return spins


@njit
def generar_configuraciones(
    spins, T, pasos_eq, n_confs, k_thin, J=1.0
):
    # Equilibración
    for _ in range(pasos_eq):
        paso_metropolis_2d(spins, T, J)

    L = spins.shape[0]
    confs = np.empty((n_confs, L, L), dtype=np.int8)

    for c in range(n_confs):
        for _ in range(k_thin):
            paso_metropolis_2d(spins, T, J)
        confs[c] = spins

    return confs, spins


# ============================================================
# ------------------ D A T A S E T ----------------------------
# ============================================================

def spins_to_cnn(spins):
    # {-1, +1} → {0, 1}
    return ((spins + 1) // 2).astype(np.uint8)


def generar_dataset(
    out_dir="dataset_ising",
    L_list=(8, 15, 20),
    T_ordenada=(1.5, 1.6, 1.7, 1.8, 1.9, 2.0),
    T_desordenada=(2.6, 2.8, 3.0, 3.2, 3.5),
    total_muestras=1000,
    J=1.0,
    seed=1234,
):
    np.random.seed(seed)
    os.makedirs(out_dir, exist_ok=True)

    muestras_por_L = total_muestras // len(L_list)
    muestras_por_fase = muestras_por_L // 2

    metadata = []
    global_id = 0

    for L in L_list:
        print(f"Generando L = {L}")
        spins = inicializar_spins_2d(L)

        # Parámetros MC dependientes de L
        if L == 8:
            pasos_eq, k_thin = 3000, 10
        elif L == 15:
            pasos_eq, k_thin = 5000, 20
        else:
            pasos_eq, k_thin = 8000, 30

        # -------- FASE ORDENADA --------
        n_T = len(T_ordenada)
        confs_por_T = muestras_por_fase // n_T

        for T in T_ordenada:
            confs, spins = generar_configuraciones(
                spins, T, pasos_eq, confs_por_T, k_thin, J
            )

            for c in range(confs.shape[0]):
                x = spins_to_cnn(confs[c])

                subdir = os.path.join(out_dir, f"L{L}", "ordenada")
                os.makedirs(subdir, exist_ok=True)

                fname = f"conf_{global_id:06d}.npy"
                path = os.path.join(subdir, fname)
                np.save(path, x)

                metadata.append({
                    "id": global_id,
                    "path": os.path.relpath(path, out_dir),
                    "L": L,
                    "T": T,
                    "label": 0
                })
                global_id += 1

        # -------- FASE DESORDENADA --------
        n_T = len(T_desordenada)
        confs_por_T = muestras_por_fase // n_T

        for T in T_desordenada:
            confs, spins = generar_configuraciones(
                spins, T, pasos_eq, confs_por_T, k_thin, J
            )

            for c in range(confs.shape[0]):
                x = spins_to_cnn(confs[c])

                subdir = os.path.join(out_dir, f"L{L}", "desordenada")
                os.makedirs(subdir, exist_ok=True)

                fname = f"conf_{global_id:06d}.npy"
                path = os.path.join(subdir, fname)
                np.save(path, x)

                metadata.append({
                    "id": global_id,
                    "path": os.path.relpath(path, out_dir),
                    "L": L,
                    "T": T,
                    "label": 1
                })
                global_id += 1

    df = pd.DataFrame(metadata)
    df.to_csv(os.path.join(out_dir, "metadata.csv"), index=False)
    print("Dataset generado correctamente.")
    print(f"Total muestras: {len(df)}")
    print("Archivo metadata.csv creado.")


# ============================================================
# ------------------ E J E C U C I Ó N ------------------------
# ============================================================

if __name__ == "__main__":
    generar_dataset()
