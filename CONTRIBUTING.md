# Cómo trabajar en el repo (Equipo 3)

## Ramas

| Rama | Para qué |
|---|---|
| `main` | Versión estable que se entrega en Canvas. Nadie trabaja directo aquí. |
| `develop` | Integración: aquí se juntan los cambios de todos antes de pasar a `main`. |
| `int1-ud6-datos` | Integrante 1 · UD6 CNN propia y Capa 1 (datos, manifest) |
| `int2-ud7-transfer` | Integrante 2 · UD7 Transfer y LoRA |
| `int3-ud8-latente` | Integrante 3 · UD8 AE/CVAE y Manual de Usuario |
| `int4-ud9-secuencias` | Integrante 4 · UD9 RNN/LSTM/GRU |
| `int5-ud10-app` | Integrante 5 · UD10 orquestador y app Gradio |

## Flujo de trabajo

```bash
git clone <url-del-repo>
cd RNAP_Proyecto
git checkout int2-ud7-transfer        # tu rama
git pull origin develop               # traer lo último de los demás
# ... trabajar ...
git add .
git commit -m "UD7: descripción corta del cambio"
git push origin int2-ud7-transfer
```

Cuando tu parte funcione, abre un Pull Request de tu rama hacia `develop` en GitHub.
Para la entrega, `develop` se une a `main`.

## Datos

Los `.npz` de `data/` no se suben (pesan mucho). Después de clonar, genéralos con:

```bash
python data/get_data.py
```
