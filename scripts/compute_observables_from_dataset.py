import os
import numpy as np
import pandas as pd

def load_conf(path):
    """
    Carga una configuracion guardada como {0,1} y la convierte a spins {-1,+1}.
    """
    conf01 = np.load(path)  # uint8, shape (L,L), valores 0/1
    spins = (conf01.astype(np.int8) * 2) - 1  # 0->-1, 1->+1
    return spins

def energy_per_spin(spins, J=1.0, H=0.0):
    """
    Energia por spin (por sitio) para Ising 2D con frontera periodica.
    Cuenta cada enlace una sola vez sumando vecinos derecha y arriba.
    E = -J sum_<ij> s_i s_j - H sum_i s_i
    e = E/N
    """
    # vecinos derecha y arriba (evita doble conteo)
    right = np.roll(spins, shift=-1, axis=0)
    up    = np.roll(spins, shift=-1, axis=1)

    bond_sum = np.sum(spins * (right + up))  # cada enlace contado una vez
    field_sum = np.sum(spins)

    N = spins.size
    E = -J * bond_sum - H * field_sum
    return E / N

def magnetization(spins):
    return np.sum(spins) / spins.size

def compute_observables_from_dataset(dataset_dir="dataset_ising", J=1.0, H=0.0, out_csv="observables.csv"):
    meta_path = os.path.join(dataset_dir, "metadata.csv")
    df = pd.read_csv(meta_path)

    # Rutas absolutas a los .npy
    df["abs_path"] = df["path"].apply(lambda p: os.path.join(dataset_dir, p))

    rows = []
    for _, r in df.iterrows():
        spins = load_conf(r["abs_path"])
        m = magnetization(spins)
        e = energy_per_spin(spins, J=J, H=H)

        rows.append({
            "L": int(r["L"]),
            "T": float(r["T"]),
            "m": float(m),
            "abs_m": float(abs(m)),
            "m2": float(m*m),
            "m4": float(m*m*m*m),
            "e": float(e),
            "e2": float(e*e),
        })

    meas = pd.DataFrame(rows)

    # Promedios por (L, T)
    g = meas.groupby(["L", "T"], as_index=False).agg({
        "m": "mean",
        "abs_m": "mean",
        "m2": "mean",
        "m4": "mean",
        "e": "mean",
        "e2": "mean",
    })

    # Derivados termodinámicos
    # chi = beta N ( <m^2> - <|m|>^2 )
    # C = beta^2 N ( <e^2> - <e>^2 )  (ojo: e = E/N, entonces N*(var(e)) = var(E)/N)
    # Binder U4 = 1 - <m^4>/(3 <m^2>^2)
    g["beta"] = 1.0 / g["T"]
    g["N"] = g["L"] * g["L"]

    g["chi"] = g["beta"] * g["N"] * (g["m2"] - g["abs_m"]**2)
    g["C"] = (g["beta"]**2) * g["N"] * (g["e2"] - g["e"]**2)

    # Binder: cuida división por cero (no debería ocurrir si hay variación)
    denom = 3.0 * (g["m2"]**2)
    g["binder_U4"] = 1.0 - (g["m4"] / denom)

    out_path = os.path.join(dataset_dir, out_csv)
    g.to_csv(out_path, index=False)

    print("Listo.")
    print("Archivo guardado en:", out_path)
    print("Filas (L,T):", len(g))
    return g

if __name__ == "__main__":
    compute_observables_from_dataset(dataset_dir="dataset_ising_critico", J=1.0, H=0.0, out_csv="observables.csv")
