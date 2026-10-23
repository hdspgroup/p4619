# Inventario de notebooks y archivos

El paquete conserva todos los notebooks de trabajo del ZIP fuente, **excepto el notebook 11**. Los checkpoints que duplicaban notebooks existentes se descartaron. Sin embargo, los experimentos cuyo **único archivo restante era un checkpoint** se recuperaron en `notebooks/recuperados/`. Se conservó también una variante anterior del experimento 06 por sus diferentes hiperparámetros. Los archivos de `.virtual_documents` eran duplicados automáticos.

## Notebooks preservados

| Categoría | Archivo actual | Celdas | Celdas de código | Ajuste de portabilidad |
|---|---|---:|---:|---|
| principal | `notebooks/01_compare_3d_torch_vs_vanilla.ipynb` | 25 | 13 | Rutas relativas / renombre |
| principal | `notebooks/02_compare_serpentine_pole_pole_96.ipynb` | 46 | 23 | Rutas relativas / renombre |
| principal | `notebooks/03_tensor_inversion_3d.ipynb` | 35 | 17 | Rutas relativas / renombre |
| principal | `notebooks/04_tensor_inversion_3d_layered_model.ipynb` | 40 | 20 | Rutas relativas / renombre |
| principal | `notebooks/05_tensor_inversion_3d_layered_block_model_aggressive_lr.ipynb` | 40 | 20 | Rutas relativas / renombre |
| principal | `notebooks/06_GPU_ERT_coordinate_neural_field_layered_decay_FULL_AUDITED.ipynb` | 40 | 20 | Rutas relativas / renombre |
| principal | `notebooks/07_GPU_ERT_coordinate_neural_field_layered_sphere_decay_FULL_AUDITED.ipynb` | 40 | 20 | Rutas relativas / renombre |
| principal | `notebooks/08_GPU_ERT_unet_gaussian_layered_96E_VTI_PARAVIEW_ACQ3D_SVG.ipynb` | 44 | 22 | Rutas relativas / renombre |
| principal | `notebooks/09_GPU_ERT_unet_gaussian_layered_sphere_96E_VTI_PARAVIEW_ACQ3D_SVG.ipynb` | 44 | 22 | Rutas relativas / renombre |
| principal | `notebooks/10_Job827_GPU_ERT_FULL_L2_GRADUAL_BARRA_CORTES_SUAVIZADOS.ipynb` | 19 | 19 | celda 0: raíz de proyecto portable; celda 10: raíz de visualización portable |
| principal | `notebooks/10_Job828_GPU_ERT_FULL_L2_GRADUAL_BARRA_CORTES_SUAVIZADOS.ipynb` | 17 | 17 | celda 0: raíz de proyecto portable; celda 10: raíz de visualización portable |
| principal | `notebooks/10_Job829_GPU_ERT_L2_GRADUAL_ANTISATURACION.ipynb` | 17 | 17 | celda 0: raíz de proyecto portable; celda 10: raíz de visualización portable |
| principal | `notebooks/10_Job830_GPU_ERT_L2_GRADUAL_ANTISATURACION.ipynb` | 17 | 17 | celda 0: raíz de proyecto portable; celda 10: raíz de visualización portable |
| benchmark | `notebooks/benchmarks/01_forward_gradient_ert_vs_fv.ipynb` | 17 | 9 | Rutas relativas / renombre |
| benchmark | `notebooks/benchmarks/02_diagnose_forward_ert_vs_fv.ipynb` | 21 | 12 | Rutas relativas / renombre |
| benchmark | `notebooks/benchmarks/03_domain_and_mesh_convergence_ert_vs_fv.ipynb` | 23 | 14 | Rutas relativas / renombre |
| benchmark | `notebooks/benchmarks/04_analytic_halfspace_ert_vs_fv.ipynb` | 20 | 11 | Rutas relativas / renombre |
| benchmark | `notebooks/benchmarks/05_fv_robin_match_ert.ipynb` | 19 | 10 | Rutas relativas / renombre |
| benchmark | `notebooks/benchmarks/06_fv_vertex_match_ert.ipynb` | 21 | 11 | Rutas relativas / renombre |
| benchmark | `notebooks/benchmarks/07_fv_vertex_robustness_vs_ert.ipynb` | 25 | 15 | Rutas relativas / renombre |
| experimento_gpu | `notebooks/experimentos_gpu/06_GPU_ERT_coordinate_neural_field_layered_decay.ipynb` | 40 | 20 | Rutas relativas / renombre |
| experimento_gpu | `notebooks/experimentos_gpu/07_GPU_ERT_coordinate_neural_field_layered_sphere_decay.ipynb` | 40 | 20 | Rutas relativas / renombre |
| recuperado | `notebooks/recuperados/06_GPU_ERT_coordinate_neural_field_layered_decay_FULL_AUDITED_VERSION_PREVIA.ipynb` | 40 | 20 | Recuperado desde checkpoint |
| recuperado | `notebooks/recuperados/08_GPU_ERT_unet_gaussian_dip_layered_FULL_AUDITED.ipynb` | 40 | 20 | Recuperado desde checkpoint |
| recuperado | `notebooks/recuperados/08_GPU_ERT_unet_gaussian_layered_RANDN_EACH_EPOCH_FULL_AUDITED.ipynb` | 40 | 20 | Recuperado desde checkpoint |
| recuperado | `notebooks/recuperados/08_GPU_ERT_unet_gaussian_layered_RANDN_EACH_EPOCH_FULL_AUDITED_3D_REPORT.ipynb` | 42 | 21 | Recuperado desde checkpoint |
| recuperado | `notebooks/recuperados/08_GPU_ERT_unet_gaussian_layered_RANDN_EACH_EPOCH_FULL_AUDITED_CUTAWAY_3D.ipynb` | 42 | 21 | Recuperado desde checkpoint |
| recuperado | `notebooks/recuperados/08_GPU_ERT_unet_gaussian_layered_RANDN_EACH_EPOCH_FULL_AUDITED_CUTAWAY_3D_96E_VISFIX.ipynb` | 42 | 21 | Recuperado desde checkpoint |
| recuperado | `notebooks/recuperados/09_GPU_ERT_unet_gaussian_dip_layered_sphere_FULL_AUDITED.ipynb` | 40 | 20 | Recuperado desde checkpoint |
| recuperado | `notebooks/recuperados/09_GPU_ERT_unet_gaussian_layered_sphere_RANDN_EACH_EPOCH_FULL_AUDITED.ipynb` | 40 | 20 | Recuperado desde checkpoint |
| recuperado | `notebooks/recuperados/09_GPU_ERT_unet_gaussian_layered_sphere_RANDN_EACH_EPOCH_FULL_AUDITED_3D_REPORT.ipynb` | 43 | 22 | Recuperado desde checkpoint |
| recuperado | `notebooks/recuperados/09_GPU_ERT_unet_gaussian_layered_sphere_RANDN_EACH_EPOCH_FULL_AUDITED_CUTAWAY_3D.ipynb` | 43 | 22 | Recuperado desde checkpoint |
| recuperado | `notebooks/recuperados/09_GPU_ERT_unet_gaussian_layered_sphere_RANDN_EACH_EPOCH_FULL_AUDITED_CUTAWAY_3D_96E_VISFIX.ipynb` | 43 | 22 | Recuperado desde checkpoint |
| recuperado | `notebooks/recuperados/10_Diagnostico_Cierre_Kernel_Full_Job827_ert3d.ipynb` | 8 | 3 | Recuperado desde checkpoint |
| recuperado | `notebooks/recuperados/10_Inversion_Real_Job827_ERT3D_LOCAL.ipynb` | 20 | 9 | Recuperado desde checkpoint |
| recuperado | `notebooks/recuperados/10_Inversion_Real_Job827_ERT3D_LOCAL_DIAGNOSTICO.ipynb` | 21 | 9 | Recuperado desde checkpoint |
| recuperado | `notebooks/recuperados/10_Inversion_Real_Job827_GPU_ERT_MALLA_FLASHRES_COMPARABLE.ipynb` | 26 | 10 | celda 4: ruta portable |
| recuperado | `notebooks/recuperados/10_Job827_GPU_ERT_FULL_L2_FUERTE_LR_PESOS_UNET.ipynb` | 39 | 16 | celda 4: ruta portable; celda 26: visualización portable |
| recuperado | `notebooks/recuperados/10_Job827_GPU_ERT_FULL_L2_GRADUAL_CONVERGENCIA_PESOS.ipynb` | 41 | 17 | celda 5: ruta portable; celda 27: visualización portable |
| recuperado | `notebooks/recuperados/10_Job827_GPU_ERT_FULL_L2_SUAVIDAD_CORTES.ipynb` | 36 | 15 | celda 4: ruta portable; celda 26: visualización portable |
| recuperado | `notebooks/recuperados/10_Job829_GPU_ERT_FULL_L2_GRADUAL_BARRA_CORTES_SUAVIZADOS.ipynb` | 16 | 16 | celda 0: ruta portable; celda 10: visualización portable |
| recuperado | `notebooks/recuperados/10_Job830_GPU_ERT_FULL_L2_GRADUAL_BARRA_CORTES_SUAVIZADOS.ipynb` | 16 | 16 | celda 0: ruta portable; celda 10: visualización portable |
| referencia | `notebooks/referencias/Notebook_operador_TRE3D_Serpentina_original.ipynb` | 13 | 13 | Rutas relativas / renombre |

## Elementos intencionalmente excluidos

| Elemento o grupo | Motivo |
|---|---|
| Notebook `11_Diagnostico_Cierre_Kernel_Full_Job827_ert3d.ipynb` | Exclusión expresamente solicitada |
| `.ipynb_checkpoints/`, `.virtual_documents/` | Caché o duplicados automáticos |
| `results/`, `*.pt`, `*.vti` previos | Salidas regenerables y archivos pesados |
| `datos/Job-*/...html` | Gráficos Plotly exportados, no entradas de inversión |
| `backend/GPU_ERT/backups*/` | Backups locales del entorno anterior |
| `.pyc`, `__pycache__`, logs | Cachés o archivos temporales |
| Instaladores antiguos dependientes de `e2e` / rutas locales | Reemplazados por `install_backend.py` verificado estructuralmente |

## Notas

El modelo físico, datos ABMN y parámetros científicos en los notebooks originales se conservaron. Se adaptaron únicamente nombres visibles, rutas al repositorio y nombres del entorno, sin alterar expresamente los hiperparámetros. Los outputs de Jupyter fueron vaciados para la publicación. El código aún requiere ejecución y validación real en Windows con GPU.
