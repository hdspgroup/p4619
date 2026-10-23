
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, Optional, Tuple

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla


@dataclass(frozen=True)
class TensorFVGeometry:
    dx: np.ndarray
    dy: np.ndarray
    dz: np.ndarray

    def __post_init__(self):
        object.__setattr__(self, "dx", np.asarray(self.dx, dtype=np.float64))
        object.__setattr__(self, "dy", np.asarray(self.dy, dtype=np.float64))
        object.__setattr__(self, "dz", np.asarray(self.dz, dtype=np.float64))
        for name in ("dx", "dy", "dz"):
            arr = getattr(self, name)
            if arr.ndim != 1 or arr.size == 0 or np.any(arr <= 0):
                raise ValueError(f"{name} debe ser un vector 1D positivo y no vacío.")

    @property
    def nx(self): return int(self.dx.size)
    @property
    def ny(self): return int(self.dy.size)
    @property
    def nz(self): return int(self.dz.size)
    @property
    def nC(self): return self.nx * self.ny * self.nz

    @property
    def x_edges(self): return np.r_[0.0, np.cumsum(self.dx)]
    @property
    def y_edges(self): return np.r_[0.0, np.cumsum(self.dy)]
    @property
    def z_edges(self): return np.r_[0.0, np.cumsum(self.dz)]
    @property
    def x_centers(self):
        e=self.x_edges; return 0.5*(e[:-1]+e[1:])
    @property
    def y_centers(self):
        e=self.y_edges; return 0.5*(e[:-1]+e[1:])
    @property
    def z_centers(self):
        e=self.z_edges; return 0.5*(e[:-1]+e[1:])

    def grid_to_vec(self, arr3d):
        arr=np.asarray(arr3d)
        if arr.shape != (self.nx,self.ny,self.nz):
            raise ValueError(f"shape esperada {(self.nx,self.ny,self.nz)}, recibida {arr.shape}")
        return arr.ravel(order="F")

    def vec_to_grid(self, vec):
        vec=np.asarray(vec)
        if vec.size != self.nC:
            raise ValueError(f"vector esperado {self.nC}, recibido {vec.size}")
        return vec.reshape((self.nx,self.ny,self.nz), order="F")

    def ijk_to_p(self, i,j,k):
        return int(i + self.nx*j + self.nx*self.ny*k)

    def coord_to_index(self, edges, value):
        idx=np.searchsorted(edges,float(value),side="right")-1
        return int(np.clip(idx,0,len(edges)-2))

    def xyz_to_p(self, x,y,z):
        i=self.coord_to_index(self.x_edges,x)
        j=self.coord_to_index(self.y_edges,y)
        k=self.coord_to_index(self.z_edges,z)
        return self.ijk_to_p(i,j,k)

    def p_to_xyz(self,p):
        p=int(p)
        k=p//(self.nx*self.ny)
        r=p-k*self.nx*self.ny
        j=r//self.nx
        i=r-j*self.nx
        return np.array([self.x_centers[i], self.y_centers[j], self.z_centers[k]],dtype=float)


@dataclass(frozen=True)
class ABMNSurvey:
    A: np.ndarray
    B: np.ndarray
    M: np.ndarray
    N: np.ndarray
    current: float = 1.0

    def __post_init__(self):
        arrays=[]
        for name in ("A","B","M","N"):
            arr=np.asarray(getattr(self,name), dtype=np.int64)
            object.__setattr__(self,name,arr)
            arrays.append(arr)
        n=arrays[0].size
        if n==0 or any(a.ndim!=1 or a.size!=n for a in arrays):
            raise ValueError("A, B, M y N deben ser vectores 1D no vacíos con igual longitud.")
        if not np.isfinite(self.current) or self.current == 0:
            raise ValueError("current debe ser finita y no nula.")

    @property
    def nD(self): return int(self.A.size)

    @classmethod
    def from_xyz(cls, geometry, A_xyz, B_xyz, M_xyz, N_xyz, current=1.0):
        A_xyz=np.atleast_2d(np.asarray(A_xyz,float))
        B_xyz=np.atleast_2d(np.asarray(B_xyz,float))
        M_xyz=np.atleast_2d(np.asarray(M_xyz,float))
        N_xyz=np.atleast_2d(np.asarray(N_xyz,float))
        n=A_xyz.shape[0]
        if any(x.shape != (n,3) for x in (B_xyz,M_xyz,N_xyz)):
            raise ValueError("A_xyz, B_xyz, M_xyz, N_xyz deben tener shape (nD,3).")
        to_p=lambda xyz: np.array([geometry.xyz_to_p(*q) for q in xyz],dtype=np.int64)
        return cls(to_p(A_xyz),to_p(B_xyz),to_p(M_xyz),to_p(N_xyz),current=float(current))

    def effective_xyz(self, geometry):
        f=lambda arr: np.vstack([geometry.p_to_xyz(p) for p in arr])
        return dict(A=f(self.A),B=f(self.B),M=f(self.M),N=f(self.N))


class FVCellCenteredERT3D:
    """
    Operador DC/ERT 3D cell-centered por volúmenes finitos.

    Parametrización:
        m = log(rho)
        rho = exp(m)
        sigma = exp(-m)

    BC:
        - superficie z=0: Neumann homogénea
        - laterales y fondo:
            * "robin": condición mixta tipo ERT/SimPEG (default)
            * "dirichlet_zero": frontera lejana phi=0 (modo histórico)

    La condición Robin usa el mismo centro de referencia geométrico de la
    ruta nodal de ERT: centro lateral de la malla en la superficie.

    Datos:
        d = phi(M) - phi(N) para cada configuración A-B / M-N.
    """

    def __init__(
        self,
        geometry: TensorFVGeometry,
        survey: ABMNSurvey,
        boundary_mode: str = "robin",
        robin_source_point: Optional[np.ndarray] = None,
    ):
        self.geometry=geometry
        self.survey=survey

        boundary_mode = str(boundary_mode).strip().lower()
        aliases = {
            "robin": "robin",
            "mixed": "robin",
            "ert": "robin",
            "ert_robin": "robin",
            "dirichlet": "dirichlet_zero",
            "dirichlet_zero": "dirichlet_zero",
            "legacy": "dirichlet_zero",
        }

        if boundary_mode not in aliases:
            raise ValueError(
                "boundary_mode debe ser 'robin' o 'dirichlet_zero'."
            )

        self.boundary_mode = aliases[boundary_mode]

        if robin_source_point is None:
            self.robin_source_point = np.array(
                [
                    0.5 * float(np.sum(geometry.dx)),
                    0.5 * float(np.sum(geometry.dy)),
                    0.0,
                ],
                dtype=np.float64,
            )
        else:
            p = np.asarray(robin_source_point, dtype=np.float64)
            if p.shape != (3,) or np.any(~np.isfinite(p)):
                raise ValueError(
                    "robin_source_point debe ser un vector finito de shape (3,)."
                )
            self.robin_source_point = p.copy()

        N=geometry.nC
        for name in ("A","B","M","N"):
            arr=getattr(survey,name)
            if np.any(arr<0) or np.any(arr>=N):
                raise ValueError(f"Índices {name} fuera de la malla.")

        pairs=np.column_stack([survey.A,survey.B])
        unique, inv=np.unique(pairs, axis=0, return_inverse=True)
        self.source_pairs=unique.astype(np.int64)
        self.source_group=inv.astype(np.int64)
        self.group_data_indices=[np.where(inv==g)[0] for g in range(unique.shape[0])]

    def _face_quantities(self, m):
        g=self.geometry
        m=np.asarray(m,dtype=np.float64)
        if m.ndim!=1 or m.size!=g.nC:
            raise ValueError(f"m debe tener shape ({g.nC},)")
        if np.any(~np.isfinite(m)):
            raise ValueError("m contiene valores no finitos.")

        rho3=g.vec_to_grid(np.exp(m))
        sig3=1.0/rho3
        dx,dy,dz=g.dx,g.dy,g.dz

        area_x=dy[None,:,None]*dz[None,None,:]
        area_y=dx[:,None,None]*dz[None,None,:]
        area_z=dx[:,None,None]*dy[None,:,None]

        rxp=0.5*dx[:-1,None,None]*rho3[:-1,:,:]
        rxn=0.5*dx[1:,None,None]*rho3[1:,:,:]
        Rx=rxp+rxn
        Gx=area_x/Rx

        ryp=0.5*dy[None,:-1,None]*rho3[:,:-1,:]
        ryn=0.5*dy[None,1:,None]*rho3[:,1:,:]
        Ry=ryp+ryn
        Gy=area_y/Ry

        rzp=0.5*dz[None,None,:-1]*rho3[:,:,:-1]
        rzn=0.5*dz[None,None,1:]*rho3[:,:,1:]
        Rz=rzp+rzn
        Gz=area_z/Rz

        Gxp=np.zeros_like(rho3); Gxm=np.zeros_like(rho3)
        Gyp=np.zeros_like(rho3); Gym=np.zeros_like(rho3)
        Gzp=np.zeros_like(rho3); Gzm=np.zeros_like(rho3)
        Gxp[:-1,:,:]=Gx; Gxm[1:,:,:]=Gx
        Gyp[:,:-1,:]=Gy; Gym[:,1:,:]=Gy
        Gzp[:,:,:-1]=Gz; Gzm[:,:,1:]=Gz

        Gbc=np.zeros_like(rho3)

        if self.boundary_mode == "dirichlet_zero":
            # --------------------------------------------------------
            # Modo histórico:
            # laterales y fondo con phi=0 a media celda.
            # --------------------------------------------------------
            area_xb=dy[:,None]*dz[None,:]
            Gbc[0,:,:] += sig3[0,:,:]*area_xb/(0.5*dx[0])
            Gbc[-1,:,:] += sig3[-1,:,:]*area_xb/(0.5*dx[-1])

            area_yb=dx[:,None]*dz[None,:]
            Gbc[:,0,:] += sig3[:,0,:]*area_yb/(0.5*dy[0])
            Gbc[:,-1,:] += sig3[:,-1,:]*area_yb/(0.5*dy[-1])

            area_zb=dx[:,None]*dy[None,:]
            Gbc[:,:,-1] += sig3[:,:,-1]*area_zb/(0.5*dz[-1])

        elif self.boundary_mode == "robin":
            # --------------------------------------------------------
            # Robin/Mixed compatible con la lógica geométrica usada
            # por Simulation3DNodal de ERT/SimPEG:
            #
            #     alpha * phi + dphi/dn = 0
            #
            #     alpha = (r_hat · n) / r
            #           = (r · n) / |r|^2
            #
            # En la formulación FV débil, el término de frontera
            # aporta:
            #
            #     sigma * area * alpha * phi
            #
            # a la diagonal de la celda de frontera.
            #
            # Top z=0: Neumann homogénea -> alpha=0.
            # --------------------------------------------------------
            spoint = self.robin_source_point
            Lx=float(np.sum(dx))
            Ly=float(np.sum(dy))
            Lz=float(np.sum(dz))

            # x = 0 y x = Lx
            yy=g.y_centers[:,None]
            zz=g.z_centers[None,:]
            area_xb=dy[:,None]*dz[None,:]

            rx=0.0-spoint[0]
            ry=yy-spoint[1]
            rz=zz-spoint[2]
            r2=rx*rx+ry*ry+rz*rz
            alpha=(-rx)/np.maximum(r2,1e-30)
            Gbc[0,:,:] += sig3[0,:,:]*area_xb*alpha

            rx=Lx-spoint[0]
            r2=rx*rx+ry*ry+rz*rz
            alpha=rx/np.maximum(r2,1e-30)
            Gbc[-1,:,:] += sig3[-1,:,:]*area_xb*alpha

            # y = 0 y y = Ly
            xx=g.x_centers[:,None]
            zz=g.z_centers[None,:]
            area_yb=dx[:,None]*dz[None,:]

            rx=xx-spoint[0]
            ry=0.0-spoint[1]
            rz=zz-spoint[2]
            r2=rx*rx+ry*ry+rz*rz
            alpha=(-ry)/np.maximum(r2,1e-30)
            Gbc[:,0,:] += sig3[:,0,:]*area_yb*alpha

            ry=Ly-spoint[1]
            r2=rx*rx+ry*ry+rz*rz
            alpha=ry/np.maximum(r2,1e-30)
            Gbc[:,-1,:] += sig3[:,-1,:]*area_yb*alpha

            # fondo z = Lz
            xx=g.x_centers[:,None]
            yy=g.y_centers[None,:]
            area_zb=dx[:,None]*dy[None,:]

            rx=xx-spoint[0]
            ry=yy-spoint[1]
            rz=Lz-spoint[2]
            r2=rx*rx+ry*ry+rz*rz
            alpha=rz/np.maximum(r2,1e-30)
            Gbc[:,:,-1] += sig3[:,:,-1]*area_zb*alpha

        else:
            raise RuntimeError(
                f"boundary_mode interno no soportado: {self.boundary_mode}"
            )

        # superficie z=0: Neumann homogénea, sin Gbc

        return dict(
            rho3=rho3, sig3=sig3,
            Gx=Gx,Gy=Gy,Gz=Gz,Gbc=Gbc,
            rxp=rxp,rxn=rxn,Rx=Rx,
            ryp=ryp,ryn=ryn,Ry=Ry,
            rzp=rzp,rzn=rzn,Rz=Rz,
            Gxp=Gxp,Gxm=Gxm,Gyp=Gyp,Gym=Gym,Gzp=Gzp,Gzm=Gzm,
        )

    def assemble_A(self, m, return_faces=False):
        g=self.geometry
        q=self._face_quantities(m)

        fv=g.grid_to_vec
        Gxp_v=fv(q["Gxp"]); Gxm_v=fv(q["Gxm"])
        Gyp_v=fv(q["Gyp"]); Gym_v=fv(q["Gym"])
        Gzp_v=fv(q["Gzp"]); Gzm_v=fv(q["Gzm"])
        Gbc_v=fv(q["Gbc"])

        d0=Gxp_v+Gxm_v+Gyp_v+Gym_v+Gzp_v+Gzm_v+Gbc_v
        nx=g.nx; nxy=g.nx*g.ny
        A=sp.diags(
            [
                -Gzm_v[nxy:],
                -Gym_v[nx:],
                -Gxm_v[1:],
                d0,
                -Gxp_v[:-1],
                -Gyp_v[:-nx],
                -Gzp_v[:-nxy],
            ],
            [-nxy,-nx,-1,0,1,nx,nxy],
            shape=(g.nC,g.nC),
            format="csr",
        )
        return (A,q) if return_faces else A

    def _factor(self, A):
        return spla.splu(A.tocsc())

    def forward_logrho(self, m, return_cache=False):
        m=np.asarray(m,dtype=np.float64)
        A,faces=self.assemble_A(m, return_faces=True)
        lu=self._factor(A)
        d=np.empty(self.survey.nD,dtype=np.float64)
        phi_by_group={}
        I=float(self.survey.current)

        for gidx,(a,b) in enumerate(self.source_pairs):
            rhs=np.zeros(self.geometry.nC,dtype=np.float64)
            rhs[int(a)] += I
            rhs[int(b)] -= I
            phi=lu.solve(rhs)
            phi_by_group[gidx]=phi
            ids=self.group_data_indices[gidx]
            d[ids]=phi[self.survey.M[ids]]-phi[self.survey.N[ids]]

        if return_cache:
            return d, dict(
                A=A,
                faces=faces,
                lu=lu,
                phi_by_group=phi_by_group,
                m=m.copy(),
                boundary_mode=self.boundary_mode,
            )
        return d

    def vjp_logrho(self, m, data_vector, cache=None):
        """
        Calcula J(m)^T v respecto a m=log(rho), por adjunto.
        """
        m=np.asarray(m,dtype=np.float64)
        v=np.asarray(data_vector,dtype=np.float64)
        if v.shape != (self.survey.nD,):
            raise ValueError(f"data_vector debe tener shape ({self.survey.nD},)")

        if cache is None:
            _,cache=self.forward_logrho(m, return_cache=True)

        q=cache["faces"]
        lu=cache["lu"]
        phi_by_group=cache["phi_by_group"]
        geom=self.geometry

        grad3=np.zeros((geom.nx,geom.ny,geom.nz),dtype=np.float64)

        for gidx,_pair in enumerate(self.source_pairs):
            ids=self.group_data_indices[gidx]
            adj_rhs=np.zeros(geom.nC,dtype=np.float64)
            np.add.at(adj_rhs,self.survey.M[ids],v[ids])
            np.add.at(adj_rhs,self.survey.N[ids],-v[ids])
            lam=lu.solve(adj_rhs, trans="T")

            phi3=geom.vec_to_grid(phi_by_group[gidx])
            lam3=geom.vec_to_grid(lam)

            # x internal faces
            dphi=phi3[:-1,:,:]-phi3[1:,:,:]
            dlam=lam3[:-1,:,:]-lam3[1:,:,:]
            prod=dphi*dlam
            contrib=q["Gx"]*prod
            grad3[:-1,:,:] += contrib*(q["rxp"]/q["Rx"])
            grad3[1:,:,:]  += contrib*(q["rxn"]/q["Rx"])

            # y internal faces
            dphi=phi3[:,:-1,:]-phi3[:,1:,:]
            dlam=lam3[:,:-1,:]-lam3[:,1:,:]
            prod=dphi*dlam
            contrib=q["Gy"]*prod
            grad3[:,:-1,:] += contrib*(q["ryp"]/q["Ry"])
            grad3[:,1:,:]  += contrib*(q["ryn"]/q["Ry"])

            # z internal faces
            dphi=phi3[:,:,:-1]-phi3[:,:,1:]
            dlam=lam3[:,:,:-1]-lam3[:,:,1:]
            prod=dphi*dlam
            contrib=q["Gz"]*prod
            grad3[:,:,:-1] += contrib*(q["rzp"]/q["Rz"])
            grad3[:,:,1:]  += contrib*(q["rzn"]/q["Rz"])

            # Dirichlet boundary faces.
            grad3 += q["Gbc"]*phi3*lam3

        return geom.grid_to_vec(grad3)

    def torch_forward(self, m_tensor):
        import torch

        operator=self

        class _FVFunction(torch.autograd.Function):
            @staticmethod
            def forward(ctx, m):
                if m.device.type != "cpu":
                    raise RuntimeError("El backend SciPy del operador FV funciona en CPU.")
                m_np=m.detach().cpu().numpy().astype(np.float64,copy=False)
                d_np,cache=operator.forward_logrho(m_np,return_cache=True)
                ctx.operator=operator
                ctx.cache=cache
                ctx.save_for_backward(m.detach())
                return torch.as_tensor(d_np,dtype=m.dtype,device=m.device)

            @staticmethod
            def backward(ctx, grad_output):
                (m_saved,)=ctx.saved_tensors
                v=grad_output.detach().cpu().numpy().astype(np.float64,copy=False)
                g_np=ctx.operator.vjp_logrho(
                    m_saved.detach().cpu().numpy(),
                    v,
                    cache=ctx.cache,
                )
                g=torch.as_tensor(g_np,dtype=m_saved.dtype,device=m_saved.device)
                return g

        return _FVFunction.apply(m_tensor)


class FVVertexCenteredERT3D:
    """
    Operador FV 3D con:

    - conductividad sigma definida en centros de celda;
    - potencial phi definido en nodos / vértices;
    - fuente y receptor interpolados trilinealmente a los nodos;
    - condición Robin/Mixed en laterales y fondo;
    - superficie z=0 con Neumann homogénea.

    El objetivo de esta formulación es reproducir de forma independiente,
    con NumPy/SciPy, la colocación espacial de variables usada por la ruta
    Simulation3DNodal de ERT, sin modificar ni llamar al operador ERT.

    Parametrización:
        m = log(rho)
        sigma = exp(-m)

    Sistema:
        A(m) phi = q

    Datos:
        d = P phi
    """

    def __init__(
        self,
        geometry: TensorFVGeometry,
        survey: ABMNSurvey,
        boundary_mode: str = "robin",
        robin_source_point: Optional[np.ndarray] = None,
    ):
        self.geometry = geometry
        self.survey = survey

        boundary_mode = str(boundary_mode).strip().lower()

        aliases = {
            "robin": "robin",
            "mixed": "robin",
            "ert": "robin",
            "ert_robin": "robin",
        }

        if boundary_mode not in aliases:
            raise ValueError(
                "FVVertexCenteredERT3D usa únicamente frontera Robin/Mixed."
            )

        self.boundary_mode = aliases[boundary_mode]

        if robin_source_point is None:
            self.robin_source_point = np.array(
                [
                    0.5 * float(np.sum(geometry.dx)),
                    0.5 * float(np.sum(geometry.dy)),
                    0.0,
                ],
                dtype=np.float64,
            )
        else:
            p = np.asarray(
                robin_source_point,
                dtype=np.float64,
            )

            if p.shape != (3,) or np.any(~np.isfinite(p)):
                raise ValueError(
                    "robin_source_point debe tener shape (3,) y ser finito."
                )

            self.robin_source_point = p.copy()

        pairs = np.column_stack(
            [
                survey.A,
                survey.B,
            ]
        )

        unique, inv = np.unique(
            pairs,
            axis=0,
            return_inverse=True,
        )

        self.source_pairs = unique.astype(
            np.int64
        )

        self.source_group = inv.astype(
            np.int64
        )

        self.group_data_indices = [
            np.where(inv == gidx)[0]
            for gidx in range(
                unique.shape[0]
            )
        ]

        # El survey común ya contiene las posiciones efectivas usadas
        # por ERT. Construimos sobre esas mismas posiciones las
        # interpolaciones nodales de fuente y receptor.
        eff = survey.effective_xyz(
            geometry
        )

        self._effective_xyz = eff

        self._P_A = self._build_node_interpolation(
            eff["A"]
        )

        self._P_B = self._build_node_interpolation(
            eff["B"]
        )

        self._P_M = self._build_node_interpolation(
            eff["M"]
        )

        self._P_N = self._build_node_interpolation(
            eff["N"]
        )

    @property
    def shape_nodes(self):
        g = self.geometry

        return (
            g.nx + 1,
            g.ny + 1,
            g.nz + 1,
        )

    @property
    def nN(self):
        sx, sy, sz = self.shape_nodes

        return int(
            sx * sy * sz
        )

    def _node_p(self, i, j, k):
        nx1 = self.geometry.nx + 1
        ny1 = self.geometry.ny + 1

        return int(
            i
            + nx1 * j
            + nx1 * ny1 * k
        )

    @staticmethod
    def _axis_interpolation(edges, values):
        edges = np.asarray(
            edges,
            dtype=np.float64,
        )

        values = np.asarray(
            values,
            dtype=np.float64,
        )

        n_cell = edges.size - 1

        idx = (
            np.searchsorted(
                edges,
                values,
                side="right",
            )
            - 1
        )

        idx = np.clip(
            idx,
            0,
            n_cell - 1,
        )

        x0 = edges[idx]
        x1 = edges[idx + 1]

        t = (
            (values - x0)
            / (x1 - x0)
        )

        t = np.clip(
            t,
            0.0,
            1.0,
        )

        return idx.astype(
            np.int64
        ), t

    def _build_node_interpolation(self, xyz):
        """
        Matriz de interpolación trilineal desde potencial nodal a
        coordenadas xyz.

        Una coordenada en el centro de una celda uniforme recibe
        ocho pesos 1/8, igual que una interpolación lineal nodal.
        """
        g = self.geometry

        xyz = np.atleast_2d(
            np.asarray(
                xyz,
                dtype=np.float64,
            )
        )

        ix, tx = self._axis_interpolation(
            g.x_edges,
            xyz[:, 0],
        )

        iy, ty = self._axis_interpolation(
            g.y_edges,
            xyz[:, 1],
        )

        iz, tz = self._axis_interpolation(
            g.z_edges,
            xyz[:, 2],
        )

        rows = []
        cols = []
        vals = []

        for row in range(
            xyz.shape[0]
        ):
            wxs = (
                (0, 1.0 - tx[row]),
                (1, tx[row]),
            )

            wys = (
                (0, 1.0 - ty[row]),
                (1, ty[row]),
            )

            wzs = (
                (0, 1.0 - tz[row]),
                (1, tz[row]),
            )

            for bx, wx in wxs:
                for by, wy in wys:
                    for bz, wz in wzs:
                        w = float(
                            wx * wy * wz
                        )

                        if w == 0.0:
                            continue

                        rows.append(row)

                        cols.append(
                            self._node_p(
                                int(ix[row] + bx),
                                int(iy[row] + by),
                                int(iz[row] + bz),
                            )
                        )

                        vals.append(w)

        P = sp.csr_matrix(
            (
                vals,
                (
                    rows,
                    cols,
                ),
            ),
            shape=(
                xyz.shape[0],
                self.nN,
            ),
            dtype=np.float64,
        )

        return P

    def _edge_conductances(
        self,
        sigma3,
        volume3,
    ):
        """
        Conductancias de aristas para FV centrado en vértices.

        Cada celda aporta V*sigma/4 a cada una de sus 4 aristas
        paralelas a x, y y z. El gradiente discreto divide por
        la longitud de la arista, por lo que la contribución a A
        usa Me / h^2.
        """
        g = self.geometry

        nx = g.nx
        ny = g.ny
        nz = g.nz

        # Acumuladores Me en aristas antes de dividir por h^2.
        Mex = np.zeros(
            (
                nx,
                ny + 1,
                nz + 1,
            ),
            dtype=np.float64,
        )

        Mey = np.zeros(
            (
                nx + 1,
                ny,
                nz + 1,
            ),
            dtype=np.float64,
        )

        Mez = np.zeros(
            (
                nx + 1,
                ny + 1,
                nz,
            ),
            dtype=np.float64,
        )

        cell_weight = (
            0.25
            * volume3
            * sigma3
        )

        # Cada celda toca cuatro aristas x.
        Mex[:, :-1, :-1] += cell_weight
        Mex[:, 1:, :-1] += cell_weight
        Mex[:, :-1, 1:] += cell_weight
        Mex[:, 1:, 1:] += cell_weight

        # Cuatro aristas y.
        Mey[:-1, :, :-1] += cell_weight
        Mey[1:, :, :-1] += cell_weight
        Mey[:-1, :, 1:] += cell_weight
        Mey[1:, :, 1:] += cell_weight

        # Cuatro aristas z.
        Mez[:-1, :-1, :] += cell_weight
        Mez[1:, :-1, :] += cell_weight
        Mez[:-1, 1:, :] += cell_weight
        Mez[1:, 1:, :] += cell_weight

        Cx = (
            Mex
            / (
                g.dx[:, None, None]
                ** 2
            )
        )

        Cy = (
            Mey
            / (
                g.dy[None, :, None]
                ** 2
            )
        )

        Cz = (
            Mez
            / (
                g.dz[None, None, :]
                ** 2
            )
        )

        return {
            "Mex": Mex,
            "Mey": Mey,
            "Mez": Mez,
            "Cx": Cx,
            "Cy": Cy,
            "Cz": Cz,
        }

    def _robin_boundary_diagonal(
        self,
        sigma3,
    ):
        """
        Replica en forma FV independiente la condición Robin nodal:

            alpha * phi + dphi/dn = 0

        con:

            alpha = (r . n) / |r|^2

        Cada cara de frontera distribuye
        sigma * area * alpha / 4
        a sus cuatro nodos.
        """
        g = self.geometry

        nx = g.nx
        ny = g.ny
        nz = g.nz

        spoint = self.robin_source_point

        Lx = float(
            np.sum(g.dx)
        )

        Ly = float(
            np.sum(g.dy)
        )

        Lz = float(
            np.sum(g.dz)
        )

        bdiag = np.zeros(
            self.nN,
            dtype=np.float64,
        )

        def alpha_at(
            pos,
            normal,
        ):
            r = (
                np.asarray(
                    pos,
                    dtype=np.float64,
                )
                - spoint
            )

            r2 = float(
                np.dot(r, r)
            )

            return float(
                np.dot(
                    r,
                    normal,
                )
                / max(
                    r2,
                    1e-30,
                )
            )

        # x = 0
        for j in range(ny):
            for k in range(nz):
                alpha = alpha_at(
                    [
                        0.0,
                        g.y_centers[j],
                        g.z_centers[k],
                    ],
                    [-1.0, 0.0, 0.0],
                )

                coeff = (
                    alpha
                    * g.dy[j]
                    * g.dz[k]
                    * sigma3[0, j, k]
                    / 4.0
                )

                for jj in (j, j + 1):
                    for kk in (k, k + 1):
                        bdiag[
                            self._node_p(
                                0,
                                jj,
                                kk,
                            )
                        ] += coeff

        # x = Lx
        for j in range(ny):
            for k in range(nz):
                alpha = alpha_at(
                    [
                        Lx,
                        g.y_centers[j],
                        g.z_centers[k],
                    ],
                    [1.0, 0.0, 0.0],
                )

                coeff = (
                    alpha
                    * g.dy[j]
                    * g.dz[k]
                    * sigma3[
                        nx - 1,
                        j,
                        k,
                    ]
                    / 4.0
                )

                for jj in (j, j + 1):
                    for kk in (k, k + 1):
                        bdiag[
                            self._node_p(
                                nx,
                                jj,
                                kk,
                            )
                        ] += coeff

        # y = 0
        for i in range(nx):
            for k in range(nz):
                alpha = alpha_at(
                    [
                        g.x_centers[i],
                        0.0,
                        g.z_centers[k],
                    ],
                    [0.0, -1.0, 0.0],
                )

                coeff = (
                    alpha
                    * g.dx[i]
                    * g.dz[k]
                    * sigma3[
                        i,
                        0,
                        k,
                    ]
                    / 4.0
                )

                for ii in (i, i + 1):
                    for kk in (k, k + 1):
                        bdiag[
                            self._node_p(
                                ii,
                                0,
                                kk,
                            )
                        ] += coeff

        # y = Ly
        for i in range(nx):
            for k in range(nz):
                alpha = alpha_at(
                    [
                        g.x_centers[i],
                        Ly,
                        g.z_centers[k],
                    ],
                    [0.0, 1.0, 0.0],
                )

                coeff = (
                    alpha
                    * g.dx[i]
                    * g.dz[k]
                    * sigma3[
                        i,
                        ny - 1,
                        k,
                    ]
                    / 4.0
                )

                for ii in (i, i + 1):
                    for kk in (k, k + 1):
                        bdiag[
                            self._node_p(
                                ii,
                                ny,
                                kk,
                            )
                        ] += coeff

        # Fondo z = Lz.
        # La superficie z=0 permanece Neumann homogénea.
        for i in range(nx):
            for j in range(ny):
                alpha = alpha_at(
                    [
                        g.x_centers[i],
                        g.y_centers[j],
                        Lz,
                    ],
                    [0.0, 0.0, 1.0],
                )

                coeff = (
                    alpha
                    * g.dx[i]
                    * g.dy[j]
                    * sigma3[
                        i,
                        j,
                        nz - 1,
                    ]
                    / 4.0
                )

                for ii in (i, i + 1):
                    for jj in (j, j + 1):
                        bdiag[
                            self._node_p(
                                ii,
                                jj,
                                nz,
                            )
                        ] += coeff

        return bdiag

    def assemble_A(
        self,
        m,
        return_aux=False,
    ):
        g = self.geometry

        m = np.asarray(
            m,
            dtype=np.float64,
        )

        if (
            m.ndim != 1
            or m.size != g.nC
        ):
            raise ValueError(
                f"m debe tener shape ({g.nC},)"
            )

        if np.any(
            ~np.isfinite(m)
        ):
            raise ValueError(
                "m contiene valores no finitos."
            )

        sigma3 = g.vec_to_grid(
            np.exp(-m)
        )

        volume3 = (
            g.dx[:, None, None]
            * g.dy[None, :, None]
            * g.dz[None, None, :]
        )

        edges = self._edge_conductances(
            sigma3,
            volume3,
        )

        Cx = edges["Cx"]
        Cy = edges["Cy"]
        Cz = edges["Cz"]

        rows = []
        cols = []
        vals = []

        diag = np.zeros(
            self.nN,
            dtype=np.float64,
        )

        def add_edge(
            n0,
            n1,
            conductance,
        ):
            c = float(conductance)

            diag[n0] += c
            diag[n1] += c

            rows.extend(
                [n0, n1]
            )

            cols.extend(
                [n1, n0]
            )

            vals.extend(
                [-c, -c]
            )

        nx = g.nx
        ny = g.ny
        nz = g.nz

        # Aristas x.
        for i in range(nx):
            for j in range(ny + 1):
                for k in range(nz + 1):
                    add_edge(
                        self._node_p(
                            i,
                            j,
                            k,
                        ),
                        self._node_p(
                            i + 1,
                            j,
                            k,
                        ),
                        Cx[i, j, k],
                    )

        # Aristas y.
        for i in range(nx + 1):
            for j in range(ny):
                for k in range(nz + 1):
                    add_edge(
                        self._node_p(
                            i,
                            j,
                            k,
                        ),
                        self._node_p(
                            i,
                            j + 1,
                            k,
                        ),
                        Cy[i, j, k],
                    )

        # Aristas z.
        for i in range(nx + 1):
            for j in range(ny + 1):
                for k in range(nz):
                    add_edge(
                        self._node_p(
                            i,
                            j,
                            k,
                        ),
                        self._node_p(
                            i,
                            j,
                            k + 1,
                        ),
                        Cz[i, j, k],
                    )

        robin_diag = self._robin_boundary_diagonal(
            sigma3
        )

        diag += robin_diag

        rows.extend(
            range(self.nN)
        )

        cols.extend(
            range(self.nN)
        )

        vals.extend(
            diag.tolist()
        )

        A = sp.csr_matrix(
            (
                vals,
                (
                    rows,
                    cols,
                ),
            ),
            shape=(
                self.nN,
                self.nN,
            ),
            dtype=np.float64,
        )

        if return_aux:
            return A, {
                "sigma3": sigma3,
                "volume3": volume3,
                "edges": edges,
                "robin_diag": robin_diag,
            }

        return A

    def _factor(self, A):
        return spla.splu(
            A.tocsc()
        )

    def _source_rhs_for_data_id(
        self,
        data_id,
    ):
        I = float(
            self.survey.current
        )

        rhs = (
            I
            * (
                self._P_A.getrow(
                    int(data_id)
                )
                - self._P_B.getrow(
                    int(data_id)
                )
            )
        )

        return np.asarray(
            rhs.toarray()
        ).reshape(-1)

    def forward_logrho(
        self,
        m,
        return_cache=False,
    ):
        m = np.asarray(
            m,
            dtype=np.float64,
        )

        A, aux = self.assemble_A(
            m,
            return_aux=True,
        )

        lu = self._factor(A)

        d = np.empty(
            self.survey.nD,
            dtype=np.float64,
        )

        phi_by_group = {}

        for gidx, ids in enumerate(
            self.group_data_indices
        ):
            ids = np.asarray(
                ids,
                dtype=np.int64,
            )

            i0 = int(
                ids[0]
            )

            rhs = self._source_rhs_for_data_id(
                i0
            )

            phi = lu.solve(
                rhs
            )

            phi_by_group[gidx] = phi

            d[ids] = (
                self._P_M[ids] @ phi
                - self._P_N[ids] @ phi
            )

        if return_cache:
            return d, {
                "A": A,
                "aux": aux,
                "lu": lu,
                "phi_by_group": phi_by_group,
                "m": m.copy(),
            }

        return d

    def _robin_cell_gradient(
        self,
        phi3,
        lam3,
        sigma3,
    ):
        """
        Contribución de frontera al gradiente por celda.
        """
        g = self.geometry

        nx = g.nx
        ny = g.ny
        nz = g.nz

        spoint = self.robin_source_point

        Lx = float(
            np.sum(g.dx)
        )

        Ly = float(
            np.sum(g.dy)
        )

        Lz = float(
            np.sum(g.dz)
        )

        out = np.zeros(
            (
                nx,
                ny,
                nz,
            ),
            dtype=np.float64,
        )

        def alpha_at(
            pos,
            normal,
        ):
            r = (
                np.asarray(
                    pos,
                    dtype=np.float64,
                )
                - spoint
            )

            r2 = float(
                np.dot(r, r)
            )

            return float(
                np.dot(
                    r,
                    normal,
                )
                / max(
                    r2,
                    1e-30,
                )
            )

        # x = 0
        for j in range(ny):
            for k in range(nz):
                alpha = alpha_at(
                    [
                        0.0,
                        g.y_centers[j],
                        g.z_centers[k],
                    ],
                    [-1.0, 0.0, 0.0],
                )

                coeff = (
                    alpha
                    * g.dy[j]
                    * g.dz[k]
                    * sigma3[0, j, k]
                    / 4.0
                )

                pair_sum = 0.0

                for jj in (j, j + 1):
                    for kk in (k, k + 1):
                        pair_sum += (
                            phi3[0, jj, kk]
                            * lam3[0, jj, kk]
                        )

                out[0, j, k] += (
                    coeff
                    * pair_sum
                )

        # x = Lx
        for j in range(ny):
            for k in range(nz):
                alpha = alpha_at(
                    [
                        Lx,
                        g.y_centers[j],
                        g.z_centers[k],
                    ],
                    [1.0, 0.0, 0.0],
                )

                coeff = (
                    alpha
                    * g.dy[j]
                    * g.dz[k]
                    * sigma3[
                        nx - 1,
                        j,
                        k,
                    ]
                    / 4.0
                )

                pair_sum = 0.0

                for jj in (j, j + 1):
                    for kk in (k, k + 1):
                        pair_sum += (
                            phi3[nx, jj, kk]
                            * lam3[nx, jj, kk]
                        )

                out[
                    nx - 1,
                    j,
                    k,
                ] += (
                    coeff
                    * pair_sum
                )

        # y = 0
        for i in range(nx):
            for k in range(nz):
                alpha = alpha_at(
                    [
                        g.x_centers[i],
                        0.0,
                        g.z_centers[k],
                    ],
                    [0.0, -1.0, 0.0],
                )

                coeff = (
                    alpha
                    * g.dx[i]
                    * g.dz[k]
                    * sigma3[
                        i,
                        0,
                        k,
                    ]
                    / 4.0
                )

                pair_sum = 0.0

                for ii in (i, i + 1):
                    for kk in (k, k + 1):
                        pair_sum += (
                            phi3[ii, 0, kk]
                            * lam3[ii, 0, kk]
                        )

                out[i, 0, k] += (
                    coeff
                    * pair_sum
                )

        # y = Ly
        for i in range(nx):
            for k in range(nz):
                alpha = alpha_at(
                    [
                        g.x_centers[i],
                        Ly,
                        g.z_centers[k],
                    ],
                    [0.0, 1.0, 0.0],
                )

                coeff = (
                    alpha
                    * g.dx[i]
                    * g.dz[k]
                    * sigma3[
                        i,
                        ny - 1,
                        k,
                    ]
                    / 4.0
                )

                pair_sum = 0.0

                for ii in (i, i + 1):
                    for kk in (k, k + 1):
                        pair_sum += (
                            phi3[ii, ny, kk]
                            * lam3[ii, ny, kk]
                        )

                out[
                    i,
                    ny - 1,
                    k,
                ] += (
                    coeff
                    * pair_sum
                )

        # Fondo.
        for i in range(nx):
            for j in range(ny):
                alpha = alpha_at(
                    [
                        g.x_centers[i],
                        g.y_centers[j],
                        Lz,
                    ],
                    [0.0, 0.0, 1.0],
                )

                coeff = (
                    alpha
                    * g.dx[i]
                    * g.dy[j]
                    * sigma3[
                        i,
                        j,
                        nz - 1,
                    ]
                    / 4.0
                )

                pair_sum = 0.0

                for ii in (i, i + 1):
                    for jj in (j, j + 1):
                        pair_sum += (
                            phi3[ii, jj, nz]
                            * lam3[ii, jj, nz]
                        )

                out[
                    i,
                    j,
                    nz - 1,
                ] += (
                    coeff
                    * pair_sum
                )

        return out

    def vjp_logrho(
        self,
        m,
        data_vector,
        cache=None,
    ):
        """
        Producto J(m)^T v respecto a m=log(rho).

        La derivada se calcula explícitamente con un adjunto independiente.
        """
        g = self.geometry

        m = np.asarray(
            m,
            dtype=np.float64,
        )

        v = np.asarray(
            data_vector,
            dtype=np.float64,
        )

        if v.shape != (
            self.survey.nD,
        ):
            raise ValueError(
                f"data_vector debe tener shape ({self.survey.nD},)"
            )

        if cache is None:
            _, cache = self.forward_logrho(
                m,
                return_cache=True,
            )

        lu = cache["lu"]

        phi_by_group = cache[
            "phi_by_group"
        ]

        sigma3 = g.vec_to_grid(
            np.exp(-m)
        )

        volume3 = (
            g.dx[:, None, None]
            * g.dy[None, :, None]
            * g.dz[None, None, :]
        )

        grad3 = np.zeros(
            (
                g.nx,
                g.ny,
                g.nz,
            ),
            dtype=np.float64,
        )

        for gidx, ids in enumerate(
            self.group_data_indices
        ):
            ids = np.asarray(
                ids,
                dtype=np.int64,
            )

            adj_rhs = (
                self._P_M[ids].T @ v[ids]
                - self._P_N[ids].T @ v[ids]
            )

            adj_rhs = np.asarray(
                adj_rhs
            ).reshape(-1)

            lam = lu.solve(
                adj_rhs,
                trans="T",
            )

            phi3 = phi_by_group[
                gidx
            ].reshape(
                self.shape_nodes,
                order="F",
            )

            lam3 = lam.reshape(
                self.shape_nodes,
                order="F",
            )

            base = (
                0.25
                * volume3
                * sigma3
            )

            # Cuatro aristas x por celda.
            x_sum = np.zeros_like(
                sigma3
            )

            for oy in (0, 1):
                for oz in (0, 1):
                    dphi = (
                        phi3[
                            1:,
                            oy : oy + g.ny,
                            oz : oz + g.nz,
                        ]
                        - phi3[
                            :-1,
                            oy : oy + g.ny,
                            oz : oz + g.nz,
                        ]
                    ) / g.dx[:, None, None]

                    dlam = (
                        lam3[
                            1:,
                            oy : oy + g.ny,
                            oz : oz + g.nz,
                        ]
                        - lam3[
                            :-1,
                            oy : oy + g.ny,
                            oz : oz + g.nz,
                        ]
                    ) / g.dx[:, None, None]

                    x_sum += (
                        dphi
                        * dlam
                    )

            # Cuatro aristas y por celda.
            y_sum = np.zeros_like(
                sigma3
            )

            for ox in (0, 1):
                for oz in (0, 1):
                    dphi = (
                        phi3[
                            ox : ox + g.nx,
                            1:,
                            oz : oz + g.nz,
                        ]
                        - phi3[
                            ox : ox + g.nx,
                            :-1,
                            oz : oz + g.nz,
                        ]
                    ) / g.dy[None, :, None]

                    dlam = (
                        lam3[
                            ox : ox + g.nx,
                            1:,
                            oz : oz + g.nz,
                        ]
                        - lam3[
                            ox : ox + g.nx,
                            :-1,
                            oz : oz + g.nz,
                        ]
                    ) / g.dy[None, :, None]

                    y_sum += (
                        dphi
                        * dlam
                    )

            # Cuatro aristas z por celda.
            z_sum = np.zeros_like(
                sigma3
            )

            for ox in (0, 1):
                for oy in (0, 1):
                    dphi = (
                        phi3[
                            ox : ox + g.nx,
                            oy : oy + g.ny,
                            1:,
                        ]
                        - phi3[
                            ox : ox + g.nx,
                            oy : oy + g.ny,
                            :-1,
                        ]
                    ) / g.dz[None, None, :]

                    dlam = (
                        lam3[
                            ox : ox + g.nx,
                            oy : oy + g.ny,
                            1:,
                        ]
                        - lam3[
                            ox : ox + g.nx,
                            oy : oy + g.ny,
                            :-1,
                        ]
                    ) / g.dz[None, None, :]

                    z_sum += (
                        dphi
                        * dlam
                    )

            grad3 += (
                base
                * (
                    x_sum
                    + y_sum
                    + z_sum
                )
            )

            grad3 += self._robin_cell_gradient(
                phi3,
                lam3,
                sigma3,
            )

        return g.grid_to_vec(
            grad3
        )

    def torch_forward(
        self,
        m_tensor,
    ):
        import torch

        operator = self

        class _FVVertexFunction(
            torch.autograd.Function
        ):
            @staticmethod
            def forward(
                ctx,
                m,
            ):
                if (
                    m.device.type
                    != "cpu"
                ):
                    raise RuntimeError(
                        "El backend SciPy de FVVertexCenteredERT3D funciona en CPU."
                    )

                m_np = (
                    m.detach()
                    .cpu()
                    .numpy()
                    .astype(
                        np.float64,
                        copy=False,
                    )
                )

                d_np, cache = operator.forward_logrho(
                    m_np,
                    return_cache=True,
                )

                ctx.operator = operator
                ctx.cache = cache

                ctx.save_for_backward(
                    m.detach()
                )

                return torch.as_tensor(
                    d_np,
                    dtype=m.dtype,
                    device=m.device,
                )

            @staticmethod
            def backward(
                ctx,
                grad_output,
            ):
                (m_saved,) = (
                    ctx.saved_tensors
                )

                v = (
                    grad_output.detach()
                    .cpu()
                    .numpy()
                    .astype(
                        np.float64,
                        copy=False,
                    )
                )

                g_np = (
                    ctx.operator.vjp_logrho(
                        m_saved.detach()
                        .cpu()
                        .numpy(),
                        v,
                        cache=ctx.cache,
                    )
                )

                return torch.as_tensor(
                    g_np,
                    dtype=m_saved.dtype,
                    device=m_saved.device,
                )

        return _FVVertexFunction.apply(
            m_tensor
        )


# Nombre corto para benchmarks donde FV se usa como operador
# compatible con la colocación nodal de ERT.
FVMatchedERT3D = FVVertexCenteredERT3D
