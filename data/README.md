# Data

Los datasets `dataset_ising/` y `dataset_ising_critico/` no se incluyen en el repositorio
porque contienen muchos archivos `.npy`.

Se pueden regenerar ejecutando:

```bash
python scripts/generate_ising_dataset.py
python scripts/generate_critical_configs.py
python scripts/compute_observables_from_dataset.py  
