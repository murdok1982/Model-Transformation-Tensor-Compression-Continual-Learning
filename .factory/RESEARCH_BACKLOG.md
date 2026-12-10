# RESEARCH BACKLOG

- **Principio:** una hipótesis científica no es una característica terminada. Cada entrada tiene criterio de promoción a producto.

| ID | Línea | Hipótesis | Métrica de éxito | Estado |
| :--- | :--- | :--- | :--- | :--- |
| RB-01 | MPO adaptativo | Replanificar ranks durante la consolidación reduce parámetros sin degradar el gate | Reducción ≥ 20 % con ΔPPL ≤ 5 % en modelo 1B | IDEA |
| RB-02 | Rank allocation guiado por Fisher | La importancia Fisher predice la sensibilidad mejor que la flatness espectral | Correlación ρ ≥ 0.6 con degradación medida | IDEA |
| RB-03 | Compresión de adaptadores | Comprimir ΔW antes de fusionar reduce interferencia | Menor KL con misma reducción | IDEA |
| RB-04 | Selección automática de experiencias | Un clasificador de valor elige experiencias con mayor transferencia | Mejora en held-out sin subir olvido | IDEA |
| RB-05 | Currículo adaptativo | La frontera 30–70 % dinámica acelera la consolidación | Más tareas resueltas por ciclo | PROTOTIPO |
| RB-06 | Detección de olvido catastrófico | Un test de regresión multi-dominio detecta degradación temprana | AUROC ≥ 0.9 sobre degradaciones inducidas | IDEA |
| RB-07 | Grokking | El modelo aprende algoritmos en lugar de hechos bajo presión de compresión | Generalización OOD medible | IDEA |
| RB-08 | DoRA / GaLore / QLoRA | Mejor plasticidad o memoria que LoRA clásico | Menor VRAM/mejor loss con igual gate | IDEA |
| RB-09 | GRPO / RLVR | Recompensas verificables mejoran razonamiento sin colapso | Mejora en benchmark verificable + KL acotado | IDEA |
| RB-10 | MoE completo | Enrutamiento y expertos pueden comprimirse y consolidarse | Soporte de 2 arquitecturas MoE con tests | IDEA |
| RB-11 | Sandbox real | Aislar el verificador con bubblewrap/contenedor | Escape test falla; timeout y FS aislados | IDEA |
| RB-12 | Destilación entre versiones | El modelo consolidado puede enseñar al siguiente | Menor coste de recuperación con igual calidad | IDEA |

## Reglas de promoción

1. Test reproducible en CI con modelo de prueba.
2. Métrica primaria y secundaria definidas antes del experimento.
3. Comparación contra baseline y checkpoint consolidado.
4. Gate PASS/FAIL/INCONCLUSIVE; nunca promoción por narrativa.
5. Documentación de límites y riesgos.

## Descartado por ahora

- Autoentrenamiento sin verificador externo.
- Crecimiento indefinido de adaptadores.
- Prometer GGUF sin exportador validado.
- “Mejora infinita” o crecimiento cero de coste computacional.
