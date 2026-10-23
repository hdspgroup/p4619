from __future__ import annotations

import numpy as np
import torch

from SimPEG import maps
from SimPEG.config import SimpegConfig
from SimPEG.electromagnetics.static import resistivity as dc
from discretize import TensorMesh
from discretize.utils.matrix_utils import get_framework, set_framework


class ERTNodalAdapter:
    """
    Adaptador del operador ERT/SimPEG 3D nodal para compararlo con el
    operador FV cell-centered bajo una interfaz común.

    Entrada:
        m_fv = log(rho) en el orden Fortran del operador FV, con z positivo
        hacia abajo.

    Internamente:
        - se refleja z para construir la TensorMesh de SimPEG con z<0;
        - se usa Simulation3DNodal;
        - se usa rhoMap = ExpMap, por lo que rho = exp(m);
        - el survey ABMN se reproduce con fuentes Dipole A-B y receptores
          Dipole M-N, data_type="volt".

    Salida:
        vector de voltajes en el mismo orden de mediciones que ABMNSurvey.
    """

    def __init__(
        self,
        geometry,
        survey,
        dtype=torch.float64,
        device="cpu",
        solver="superlu",
    ):
        self.geometry = geometry
        self.survey_common = survey
        self.dtype = dtype
        self.device = device

        if device != "cpu":
            raise ValueError(
                "Este adaptador usa el backend ERT/SuperLU validado en CPU."
            )

        # ------------------------------------------------------------
        # Compatibilidad ERT 3-D / TensorMesh
        # ------------------------------------------------------------
        #
        # En esta versión parcheada existen DOS estados distintos:
        #
        #   1) SimpegConfig().torch_is_active
        #   2) el backend thread-local de discretize.matrix_utils
        #      (get_framework / set_framework)
        #
        # El segundo puede quedar en "torch" después de una operación previa
        # con un torch.Tensor aunque torch_is_active se ponga en False.
        #
        # Las matrices geométricas estáticas de TensorMesh deben construirse
        # completamente en SciPy. Después se activa ERT/Torch para que el
        # modelo, la matriz de propiedades y el solve sigan siendo
        # diferenciables.
        cfg = SimpegConfig()
        cfg.device = device
        cfg.dtype = dtype
        cfg.solver = solver

        # Fase geométrica estática: SciPy/SciPy.
        cfg.torch_is_active = False
        set_framework("scipy")

        self.mesh = TensorMesh(
            [
                np.asarray(geometry.dx, dtype=float),
                np.asarray(geometry.dy, dtype=float),
                np.asarray(geometry.dz[::-1], dtype=float),
            ],
            origin=np.r_[
                0.0,
                0.0,
                -float(np.sum(geometry.dz)),
            ],
        )

        if self.mesh.nC != geometry.nC:
            raise RuntimeError(
                "La malla ERT y la malla FV no tienen el mismo nC."
            )

        # Forzar explícitamente SciPy justo antes de construir cada cache
        # geométrico, porque matrix_utils mantiene un estado thread-local.
        set_framework("scipy")
        av_e2cc = self.mesh.aveE2CC

        set_framework("scipy")
        nodal_gradient = self.mesh.nodal_gradient

        # Workaround de cache para average_edge_to_cell:
        # la propiedad comprueba _average_edge_to_cell pero guarda _avE2CC.
        # Sin esta asignación, al entrar luego en modo Torch intenta
        # reconstruir el operador 3-D y mezcla scipy.sparse con torch sparse.
        self.mesh._average_edge_to_cell = av_e2cc

        if torch.is_tensor(av_e2cc):
            raise RuntimeError(
                "El cache aveE2CC debe ser SciPy, pero se obtuvo torch.Tensor."
            )

        if torch.is_tensor(nodal_gradient):
            raise RuntimeError(
                "El cache nodal_gradient debe ser SciPy, pero se obtuvo torch.Tensor."
            )

        # Permutación: vector FV top->bottom a vector ERT bottom->top.
        idx_fv = np.arange(
            geometry.nC,
            dtype=np.int64,
        ).reshape(
            (geometry.nx, geometry.ny, geometry.nz),
            order="F",
        )

        self.fv_to_ert_index = (
            idx_fv[:, :, ::-1]
            .ravel(order="F")
            .copy()
        )

        self.fv_to_ert_index_t = torch.tensor(
            self.fv_to_ert_index,
            dtype=torch.long,
            device=device,
        )

        eff = survey.effective_xyz(geometry)

        def to_ert_xyz(xyz_fv):
            xyz = np.asarray(xyz_fv, dtype=float).copy()
            xyz[:, 2] *= -1.0
            return xyz

        A_xyz = to_ert_xyz(eff["A"])
        B_xyz = to_ert_xyz(eff["B"])
        M_xyz = to_ert_xyz(eff["M"])
        N_xyz = to_ert_xyz(eff["N"])

        # Agrupar mediciones por par A-B preservando el orden de primera aparición.
        group_keys = []
        group_ids = []

        seen = {}

        for i, (a, b) in enumerate(
            zip(
                survey.A.tolist(),
                survey.B.tolist(),
            )
        ):
            key = (int(a), int(b))

            if key not in seen:
                seen[key] = len(group_keys)
                group_keys.append(key)
                group_ids.append([])

            group_ids[seen[key]].append(i)

        source_list = []
        grouped_original_ids = []

        for ids in group_ids:
            ids = np.asarray(
                ids,
                dtype=np.int64,
            )

            try:
                rx = dc.receivers.Dipole(
                    locations_m=M_xyz[ids],
                    locations_n=N_xyz[ids],
                    data_type="volt",
                )
            except TypeError:
                rx = dc.receivers.Dipole(
                    M_xyz[ids],
                    N_xyz[ids],
                    data_type="volt",
                )

            i0 = int(ids[0])

            try:
                src = dc.sources.Dipole(
                    receiver_list=[rx],
                    location_a=A_xyz[i0],
                    location_b=B_xyz[i0],
                )
            except TypeError:
                src = dc.sources.Dipole(
                    [rx],
                    A_xyz[i0],
                    B_xyz[i0],
                )

            source_list.append(src)
            grouped_original_ids.extend(
                ids.tolist()
            )

        self.grouped_original_ids = np.asarray(
            grouped_original_ids,
            dtype=np.int64,
        )

        self.grouped_to_original_index = np.argsort(
            self.grouped_original_ids
        )

        self.grouped_to_original_index_t = torch.tensor(
            self.grouped_to_original_index,
            dtype=torch.long,
            device=device,
        )

        try:
            self.survey = dc.survey.Survey(
                source_list,
                survey_type="dipole-dipole",
            )
        except TypeError:
            self.survey = dc.survey.Survey(
                source_list
            )

        if int(self.survey.nD) != int(survey.nD):
            raise RuntimeError(
                f"nD ERT={self.survey.nD} != nD común={survey.nD}"
            )

        # Construir la simulación todavía en modo SciPy para que setBC()
        # y sus operadores geométricos queden como scipy.sparse.
        cfg.torch_is_active = False
        set_framework("scipy")

        self.rho_map = maps.ExpMap(
            nP=self.mesh.nC
        )

        self.simulation = dc.simulation.Simulation3DNodal(
            self.mesh,
            survey=self.survey,
            rhoMap=self.rho_map,
        )

        # A partir de aquí se activa el backend diferenciable de ERT.
        # El framework thread-local se deja inicialmente en SciPy; las
        # operaciones con el modelo torch lo cambiarán a "torch" cuando
        # corresponda mediante mkvc(torch.Tensor).
        cfg.torch_is_active = True
        cfg.device = device
        cfg.dtype = dtype
        cfg.solver = solver
        set_framework("scipy")

    def forward(self, m_fv):
        # Asegurar el estado requerido incluso si otro código cambió la
        # configuración global/thread-local entre llamadas.
        cfg = SimpegConfig()
        cfg.torch_is_active = True
        cfg.device = self.device
        cfg.dtype = self.dtype
        set_framework("scipy")

        if not torch.is_tensor(m_fv):
            m_fv = torch.tensor(
                np.asarray(m_fv, dtype=np.float64),
                dtype=self.dtype,
                device=self.device,
            )

        if m_fv.ndim != 1 or m_fv.numel() != self.geometry.nC:
            raise ValueError(
                f"m_fv debe tener shape ({self.geometry.nC},)"
            )

        m_ert = m_fv[
            self.fv_to_ert_index_t
        ]

        # Identidad nueva en cada llamada para refrescar caches dependientes del modelo.
        d_grouped = self.simulation.dpred(
            m_ert.clone()
        )

        d_original = d_grouped[
            self.grouped_to_original_index_t
        ]

        return d_original
