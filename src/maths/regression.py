import torch

class RegressionFunction:
    def __init__(self, degree: int) -> None:
        self.degree=degree

    def get_degree(self) -> int:
        return self.degree + 1

    def get_regression_matrix(self, explanatory_variables: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError


class PolyomialRegression(RegressionFunction):
    def __init__(self, degree: int) -> None:
        super().__init__(degree)

    def get_regression_matrix(self, explanatory_variables: torch.Tensor) -> torch.Tensor:
        return torch.stack([explanatory_variables**k for k in range(self.degree+1)],dim=1)