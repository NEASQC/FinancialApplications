"""
This module contains the necessary functions and classes to implement a
Monte-Carlo Amplitude Estimation routine. Given a quantum oracle operator,
the amplitude of a given target state is estimated by evaluating it.
Grover-like operators are not used in this routine.


Author: Gonzalo Ferro Costas & Alberto Manzano Herrero

"""

import time
#from copy import deepcopy
import numpy as np
import pandas as pd
import qat.lang.AQASM as qlm
from QQuantLib.qpu.get_qpu import get_qpu
from QQuantLib.utils.data_extracting import get_results
from QQuantLib.utils.utils import check_list_type, measure_state_probability

def check_shots(shots):
    if int(shots) < 1:
        raise ValueError(
            "Only shots greater than 0 allowed in AE algorithms"
        )                

class MCAE:
    """
    Class for MonteCarlo Amplitude Estimation (MCAE).

    Parameters
    ----------
    oracle: QLM gate
        QLM gate with the Oracle for implementing the
        Grover operator
    target : list of ints
        python list with the target for the amplitude estimation
    index : list of ints
        qubits which mark the register to do the amplitude
        estimation

    kwargs : dictionary
        dictionary that allows the configuration of the IQAE algorithm: \\
        Implemented keys:

    qpu : kwargs, QLM solver
        solver for simulating the resulting circuits
    shots : kwargs, int
        number of measurements
    mcz_qlm : kwargs, bool
        for using or not QLM implementation of the multi controlled Z
        gate
    """

    def __init__(self, oracle: qlm.QRoutine, target: list, index: list, **kwargs):
        """

        Method for initializing the class
        """
        # Setting attributes
        self._oracle = oracle
        self._target = check_list_type(target, int)
        self._index = check_list_type(index, int)

        # Set the QPU to use
        self.linalg_qpu = kwargs.get("qpu", None)
        if self.linalg_qpu is None:
            print("Not QPU was provide. PyLinalg will be used")
            self.linalg_qpu = get_qpu("python")
        # Get the shots
        shots = kwargs.get("shots", None)
        # Get the epsilon
        epsilon = kwargs.get("epsilon", None)
        if (shots is None) == (epsilon is None):
            raise ValueError("Provide shots OR epsilon (one of them, not both)")
        # Get the alpha
        alpha = kwargs.get("alpha", 0.05)
        self._alpha = alpha
        self.mcz_qlm = kwargs.get("mcz_qlm", True)

        self._shots = None
        self._epsilon = None

        if shots is not None:
            self.shots = shots
        if epsilon is not None:
            self.epsilon = epsilon






        self.ae_l = None
        self.ae_u = None
        self.theta_l = None
        self.theta_u = None
        self.theta = None
        self.ae = None
        self.circuit_statistics = None
        self.time_pdf = None
        self.run_time = None
        self.schedule = {}
        self.oracle_calls = None
        self.max_oracle_depth = None
        self.schedule_pdf = None
        self.quantum_times = []
        self.quantum_time = None

    #####################################################################
    @property
    def oracle(self):
        """
        creating oracle property
        """
        return self._oracle

    @oracle.setter
    def oracle(self, value):
        """
        setter of the oracle property
        """
        self._oracle = value

    @property
    def target(self):
        """
        creating target property
        """
        return self._target

    @target.setter
    def target(self, value):
        """
        setter of the target property
        """
        self._target = check_list_type(value, int)

    @property
    def index(self):
        """
        creating index property
        """
        return self._index

    @index.setter
    def index(self, value):
        """
        setter of the index property
        """
        self._index = check_list_type(value, int)

    @property
    def shots(self):
        """Número de medidas :math:`N`. Asignarlo recalcula ``epsilon``."""
        return self._shots

    @shots.setter
    def shots(self, value):
        check_shots(value)
        self._shots = int(value)
        self._epsilon = MCAE.chebysev_bound(self._shots, self._alpha)

    @property
    def epsilon(self):
        """Semianchura del intervalo. Si se dio ``shots``, la alcanzable
        con esos shots; si se dio ``epsilon``, la pedida. Asignarlo
        recalcula ``shots``."""
        return self._epsilon

    @epsilon.setter
    def epsilon(self, value):
        self._epsilon = value
        self._shots = MCAE.shots_for_epsilon(value, self._alpha)

    @property
    def alpha(self):
        """Probabilidad de fallo. Asignarla recalcula el dato derivado
        (``epsilon`` si se dio ``shots``, ``shots`` si se dio ``epsilon``)."""
        return self._alpha

    @alpha.setter
    def alpha(self, value):
        self._alpha = value
        print("Stored epsilon is used. New number of shots is computed")
        #self.shots = self._shots
        self.epsilon = self._epsilon

    @staticmethod
    def chebysev_bound(n_samples: int, alpha: float):
        """Semianchura del intervalo de Chernoff-Hoeffding.

        .. math::
            \\epsilon = \\sqrt{\\dfrac{1}{2N}\\ln\\left(\\dfrac{2}{\\alpha}\\right)}

        (El nombre es el de la misma función en IQAE y RQAE.)

        Parameters
        ----------
        n_samples : int
            Número de muestras :math:`N`.
        alpha : float
            Probabilidad de fallo.

        Returns
        -------
        float
        """
        return np.sqrt(1 / (2 * n_samples) * np.log(2 / alpha))

    @staticmethod
    def shots_for_epsilon(epsilon: float, alpha: float):
        """Shots mínimos para una semianchura ``epsilon`` con fallo ``alpha``.

        .. math::
            N = \\left\\lceil \\dfrac{1}{2\\epsilon^2}
            \\ln\\left(\\dfrac{2}{\\alpha}\\right) \\right\\rceil

        (Inversa de ``chebysev_bound``: ``chebysev_bound(N, alpha) <= epsilon``.)

        Parameters
        ----------
        epsilon : float
            Semianchura deseada (``> 0``).
        alpha : float
            Probabilidad de fallo.

        Returns
        -------
        int
        """
        n_samples = np.log(2 / alpha) / (2 * epsilon**2)
        # Tolerancia relativa para que un N exacto no suba en uno por redondeo
        return max(int(np.ceil(n_samples * (1 - 1e-12))), 1)
    #####################################################################

    def run(self):
        r"""
        run method for the class.

        Returns
        ----------

        self.ae :
            amplitude estimation parameter

        """

        #Done Measurements on the oracle
        start = time.time()
        self.quantum_times = []
        results, circuit, _, _ = get_results(
            self.oracle,
            linalg_qpu=self.linalg_qpu,
            shots=self.shots,
            qubits=self.index
        )
        end = time.time()
        self.quantum_times.append(end-start)
        self.ae = measure_state_probability(results, self.target)
        # Now epsilon is computed properly when initialized
        self.ae_l = max(0.0, self.ae - self.epsilon)
        self.ae_u = min(1.0, self.ae + self.epsilon)
        self.run_time = end - start
        self.schedule_pdf = pd.DataFrame(
            [[0, self.shots]],
            columns=['m_k', 'shots']
        )
        self.oracle_calls = np.sum(
            self.schedule_pdf['shots'] * (2 * self.schedule_pdf['m_k'] + 1))
        self.max_oracle_depth = np.max(2 *  self.schedule_pdf['m_k']+ 1)
        self.quantum_time = sum(self.quantum_times)
        return self.ae
