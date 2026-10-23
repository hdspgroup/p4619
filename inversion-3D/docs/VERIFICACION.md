# Verificación de publicación

## Comprobaciones incluidas

1. Los 43 notebooks se abren como JSON, sus salidas recuperadas cumplen el formato de Jupyter y las celdas Python pasan `ast.parse`.
2. Existen todos los archivos XYZ ABMN y CSV de electrodos de los cuatro Jobs.
3. Se incluyen los paquetes, parches y scripts que forman el backend.
4. El ZIP incluye una carpeta raíz `inversion-3D/`, con salidas de los notebooks conservadas, pero sin resultados exportados ni pesos externos previos.
5. Se eliminaron rutas absolutas personales conocidas y referencias visibles a la denominación anterior.

## Pendiente de ejecutar en el computador de destino

- Crear el entorno `ert3d` con GPU CUDA.
- Instalar el operador con respaldo y ejecutar la auditoría, smoke y validación numérica.
- Ejecutar `prepare`, `smoke` y `full` de cada Job.
- Probar los notebooks sintéticos y benchmarks restantes por separado.

**No debe interpretarse la verificación estática como evidencia de reproducibilidad científica end-to-end en un computador nuevo.**

## Evidencia guardada

- 35 de 43 notebooks tienen alguna salida de ejecución archivada.
- 740 salidas, 230 imágenes PNG incrustadas, 4 salidas de error históricas.
- No se generaron resultados nuevos. Las figuras originales son registros previos.
