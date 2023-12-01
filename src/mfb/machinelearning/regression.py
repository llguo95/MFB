"""Abstract classes for regressor and surrogate implementations.
"""

#                                                                       Modules
# =============================================================================

# Standard
from dataclasses import dataclass, field
from typing import Any, List, Mapping, Optional

# Locals
from f3dasm.design import ExperimentData, Domain

#                                                          Authorship & Credits
# =============================================================================
__author__ = 'Leo Guo (L.L.Guo@tudelft.nl)'
__credits__ = ['Leo Guo']
__status__ = 'Alpha'
# =============================================================================
#
# =============================================================================


@dataclass
class Surrogate:
    """Abstract surrogate class
    """
    model: Any

    def predict(
            self,
            test_input_data: ExperimentData,
    ) -> ExperimentData or List[ExperimentData]:
        """Surrogate model prediction at specified design parameter.

        Args:
            test_input_data (ExperimentData): The design parameter to evaluate
            the predictive surrogate model at.

        Returns:
            ExperimentData or List[ExperimentData]: Output of the prediction.
        """
        pass

    def save_model(self):
        pass


@dataclass
class Regressor:
    """Abstract regressor class
    """
    train_data: ExperimentData or List[ExperimentData]
    design: Domain or List[Domain]
    hyperparameters: Optional[Mapping[str, Any]] = field(default_factory=dict)

    def set_train_data(
        self,
        train_data: ExperimentData,
    ) -> None:
        """Set the training data

        Args:
            train_data (ExperimentData): The training data to be set
        """
        self.train_data = train_data

    def train(self) -> Surrogate:
        pass
