import numpy as np
import torch

def positional_encoding_3d(coords, n_bands=4):
    """
    gamma(r) = [
        r,
        sin(2^k*pi*r),
        cos(2^k*pi*r)
    ], k=0,...,n_bands-1.

    Para n_bands=4:
        3 + 4*(3+3) = 27 features.
    """
    features = [coords]

    for k in range(n_bands):
        omega = (
            (2.0 ** k)
            * np.pi
        )

        features.append(
            torch.sin(
                omega * coords
            )
        )

        features.append(
            torch.cos(
                omega * coords
            )
        )

    return torch.cat(
        features,
        dim=1,
    )

class CoordinateNeuralField(torch.nn.Module):
    """
    Arquitectura 1:
    coordinate neural field con pesos iniciales aleatorios.
    """

    def __init__(
        self,
        input_dim,
        hidden_dim,
        m_min_value,
        m_max_value,
    ):
        super().__init__()

        self.fc1 = torch.nn.Linear(
            input_dim,
            hidden_dim,
            dtype=torch.float64,
        )

        self.fc2 = torch.nn.Linear(
            hidden_dim,
            hidden_dim,
            dtype=torch.float64,
        )

        self.fc3 = torch.nn.Linear(
            hidden_dim,
            hidden_dim,
            dtype=torch.float64,
        )

        self.fc4 = torch.nn.Linear(
            hidden_dim + input_dim,
            hidden_dim,
            dtype=torch.float64,
        )

        self.fc5 = torch.nn.Linear(
            hidden_dim,
            hidden_dim,
            dtype=torch.float64,
        )

        self.fc6 = torch.nn.Linear(
            hidden_dim,
            hidden_dim,
            dtype=torch.float64,
        )

        self.out = torch.nn.Linear(
            hidden_dim,
            1,
            dtype=torch.float64,
        )

        self.act = torch.nn.SiLU()

        self.register_buffer(
            "m_min_value",
            torch.tensor(
                m_min_value,
                dtype=torch.float64,
            ),
        )

        self.register_buffer(
            "m_max_value",
            torch.tensor(
                m_max_value,
                dtype=torch.float64,
            ),
        )

        self.reset_random_parameters()

    def reset_random_parameters(self):
        """
        Inicialización aleatoria Xavier/Glorot para todos los pesos.
        Los biases se dejan en cero.
        """
        for layer in (
            self.fc1,
            self.fc2,
            self.fc3,
            self.fc4,
            self.fc5,
            self.fc6,
            self.out,
        ):
            torch.nn.init.xavier_uniform_(
                layer.weight
            )

            if layer.bias is not None:
                torch.nn.init.zeros_(
                    layer.bias
                )

    def forward(self, gamma):
        h1 = self.act(
            self.fc1(gamma)
        )

        h2 = self.act(
            self.fc2(h1)
        )

        h3 = self.act(
            self.fc3(h2)
        )

        h4_input = torch.cat(
            [
                h3,
                gamma,
            ],
            dim=1,
        )

        h4 = self.act(
            self.fc4(h4_input)
        )

        h5 = self.act(
            self.fc5(h4)
        )

        h6 = self.act(
            self.fc6(h5)
        )

        q = self.out(h6).squeeze(-1)

        s = torch.sigmoid(q)

        m = (
            self.m_min_value
            + (
                self.m_max_value
                - self.m_min_value
            )
            * s
        )

        return m
