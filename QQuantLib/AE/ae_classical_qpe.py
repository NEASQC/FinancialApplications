"""
This module contains the CQPEAE class. Given a quantum oracle operator,
this class estimates the amplitude of a given target state using the
classical QPE algorithm (with QFT). This module uses the
QQuantLib.PE.classical_qpe one.

The following references were used:

    *Brassard, G., Hoyer, P., Mosca, M., & Tapp, A. (2000).
    Quantum amplitude amplification and estimation.
    AMS Contemporary Mathematics Series, 305.
    https://arxiv.org/abs/quant-ph/0005055v1*

    *NEASQC deliverable: D5.1: Review of state-of-the-art for Pricing
    and Computation of VaR*

Author: Gonzalo Ferro Costas & Alberto Manzano Herrero

"""

import time
#from copy import deepcopy
import numpy as np
import qat.lang.AQASM as qlm
from QQuantLib.qpu.get_qpu import get_qpu
from QQuantLib.PE.classical_qpe import CQPE
from QQuantLib.AA.amplitude_amplification import grover
from QQuantLib.utils.utils import check_list_type


class CQPEAE:
    """
    Class for doing Amplitude Estimation (AE) using classical Quantum
    Amplitude Estimation (with QFT) algorithm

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

    kwars : dictionary
        dictionary that allows the configuration of the CQPEAE algorithm: \\
        Implemented keys:

    qpu : kwargs, QLM solver
        solver for simulating the resulting circuits
    shots : kwargs, int
        number of measurements
    mcz_qlm : kwargs, bool
        for using or not QLM implementation of the multi controlled Z
        gate
    auxiliar_qbits_number : kwargs, int
        number of auxiliary qubits m (precision). Provide it OR epsilon,
        not both.
    epsilon : kwargs, float
        desired precision on a. Then m = ceil(log2(pi/epsilon)).
        Provide it OR auxiliar_qbits_number, not both.
    alpha : kwargs, float
        failure probability. If None (default) no extra qubits are used
        and the failure probability is ~20 % (Hadamard window, worst
        case). If provided, p extra auxiliary qubits are added depending
        on the window: Hadamard p = floor(log2(1/alpha)), cosine and sine
        p = floor(log2(1/alpha)/3), Kaiser p = floor(log2(log2(1/alpha))).
        The QPE uses m + p auxiliary qubits.
    """

    def __init__(self, oracle: qlm.QRoutine, target: list, index: list, **kwargs):
        """

        Method for initializing the class

        """
        # Setting attributes
        self._oracle = oracle
        self._target = check_list_type(target, int)
        self._index = check_list_type(index, int)
        self.kwargs = kwargs
        # Set the QPU to use
        self.linalg_qpu = self.kwargs.get("qpu", None)
        if self.linalg_qpu is None:
            raise ValueError("Not QPU was provided")
        # auxiliar_qbits_number OR epsilon (only one of them)
        self._auxiliar_qbits_number = self.kwargs.get(
            "auxiliar_qbits_number", None)
        epsilon = self.kwargs.get("epsilon", None)
        if (self._auxiliar_qbits_number is None) == (epsilon is None):
            raise ValueError(
                "Provide auxiliar_qbits_number OR epsilon (one of them, not both)")
        if epsilon is not None:
            if epsilon <= 0:
                raise ValueError("epsilon must be > 0")
            self._auxiliar_qbits_number = max(
                int(np.ceil(np.log2(np.pi / epsilon) - 1e-12)), 1)
            print(
                "CQPEAE: epsilon = {} needs auxiliar_qbits_number = {}".format(
                    epsilon, self._auxiliar_qbits_number))
        # Failure probability: extra auxiliary qubits depending on window
        # (the alpha setter computes extra_qbits_number)
        self._window = self.kwargs.get("window", None)
        self.alpha = self.kwargs.get("alpha", None)
        self.shots = self.kwargs.get("shots")

        self.mcz_qlm = self.kwargs.get("mcz_qlm", True)
        # First thing is create the grover operator from the oracle
        self._grover_oracle = grover(
            self.oracle, self.target, self.index, mcz_qlm=self.mcz_qlm
        )

        self._epsilon = epsilon
        #epsilon For storing results
        self.theta = None
        self.ae = None
        self.ae_mean = None
        self.ae_median = None
        self.ae_mode = None
        self.ae_l = None
        self.ae_u = None
        self.cqpe = None
        self.final_results = None
        self.circuit_statistics = None
        self.run_time = None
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
        self._grover_oracle = grover(
            self.oracle, self.target, self.index, mcz_qlm=self.mcz_qlm
        )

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
        self._grover_oracle = grover(
            self.oracle, self.target, self.index, mcz_qlm=self.mcz_qlm
        )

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
        self._grover_oracle = grover(
            self.oracle, self.target, self.index, mcz_qlm=self.mcz_qlm
        )

    @property
    def auxiliar_qbits_number(self):
        """
        creating auxiliar_qbits_number property: number of auxiliary
        qubits m (precision). The QPE uses m + extra_qbits_number
        """
        return self._auxiliar_qbits_number

    @auxiliar_qbits_number.setter
    def auxiliar_qbits_number(self, value):
        """
        setter of the auxiliar_qbits_number property
        """
        self._auxiliar_qbits_number = value
        if self.alpha is not None:
            print(
                "CQPEAE: auxiliar_qbits_number = {} + {} extra auxiliary "
                "qubits ({} in total)".format(
                    value, self.extra_qbits_number,
                    value + self.extra_qbits_number))

    @property
    def alpha(self):
        """
        creating alpha property: failure probability
        """
        return self._alpha

    @alpha.setter
    def alpha(self, value):
        """
        setter of the alpha property. Computes the extra auxiliary
        qubits (extra_qbits_number) depending on the window
        """
        if value is None:
            self._alpha = None
            self.extra_qbits_number = 0
            print(
                "CQPEAE: alpha not provided. No extra qubits are used: "
                "failure probability ~20 % (Hadamard window)")
            return
        if not 0 < value < 1:
            raise ValueError("alpha must be in (0, 1)")
        if self.window is None:
            p = np.log2(1.0 / value)
        elif self.window in ["Cosine", "cosine", "cos", "Sine", "sine", "sin"]:
            p = np.log2(1.0 / value) / 3.0
        elif self.window in ["Kaiser", "kaiser", "kais"]:
            p = np.log2(max(np.log2(1.0 / value), 1.0))
        else:
            raise ValueError(
                "alpha only can be used with window: None, "
                "[Cosine, cosine, cos], [Sine, sine, sin] or "
                "[Kaiser, kaiser, kais]")
        self._alpha = value
        self.extra_qbits_number = max(int(np.floor(p + 1e-12)), 0)
        print(
            "CQPEAE: alpha = {} with window {}: {} extra auxiliary "
            "qubits ({} in total)".format(
                value, "Hadamard" if self.window is None else self.window,
                self.extra_qbits_number,
                self.auxiliar_qbits_number + self.extra_qbits_number))

    @property
    def window(self):
        """
        creating window property: window function of the QPE
        """
        return self._window

    @window.setter
    def window(self, value):
        """
        window can not be changed once the class is instantiated
        """
        raise ValueError(
            "window can not be changed once the class is instantiated. "
            "If you want another window, instantiate the class with the "
            "desired window")

    @property
    def epsilon(self):
        """
        creating epsilon property: error of the estimation (computed
        in the run method)
        """
        return self._epsilon

    @epsilon.setter
    def epsilon(self, value):
        """
        epsilon can not be changed once the class is instantiated
        """
        raise ValueError(
            "epsilon can not be changed once the class is instantiated. "
            "If you want another epsilon, instantiate the class with the "
            "desired epsilon")

    #####################################################################

    def run(self):
        r"""
        run method for the class.

        Parameters
        ----------

        Returns
        ----------

        result :
            the estimation of a

        Notes
        -----
        .. math::
            a = \cos^2(\theta)

        Where :math:`\theta`  is:

        .. math::
            \mathcal{Q}|\Psi\rangle = e^{2i\theta}|\Psi\rangle

        And :math:`\mathcal{Q}` the Grover Operator


        """
        start = time.time()
        self.circuit_statistics = {}
        # dict_pe_qft = {
        #     "initial_state": self.oracle,
        #     "unitary_operator": self._grover_oracle,
        #     "auxiliar_qbits_number": self.auxiliar_qbits_number,
        #     "shots": self.shots,
        #     "qpu": self.linalg_qpu,
        # }
        # QPE with m + p auxiliary qubits
        n_aux = self.auxiliar_qbits_number + self.extra_qbits_number
        self.kwargs.update({
            "initial_state": self.oracle,
            "unitary_operator": self._grover_oracle,
            "auxiliar_qbits_number": n_aux,
            "window": self.window,
        })

        self.cqpe = CQPE(**self.kwargs)
        self.cqpe.run()
        step_circuit_stats = self.cqpe.circuit.to_circ().statistics()
        step_circuit_stats.update({"n_shots": self.shots})
        self.circuit_statistics = {"CQPEAE": step_circuit_stats}

        self.final_results = self.cqpe.result
        self.final_results["theta"] = np.pi * self.final_results["lambda"]
        self.final_results["theta_90"] = self.final_results["theta"]
        self.final_results['theta_90'].where(
            self.final_results["theta_90"] < 0.5 * np.pi,
            np.pi - self.final_results["theta_90"],
            inplace=True,
        )

        # self.final_results.sort_values(
        #     "Probability",
        #     ascending=False,
        #     inplace=True,
        # )

        # Mean of the distribution probability of the angle
        self.theta = self.final_results["theta_90"] @ \
            self.final_results["Probability"]
        self.final_results["a"] = np.cos(self.final_results['theta_90']) ** 2

        self.ae_mean = self.final_results["a"] @ \
            self.final_results["Probability"]
        self.ae_median = self.final_results['a'].values[
            np.searchsorted(
                self.final_results['Probability'].cumsum().values, 0.5
            )
        ]
        self.ae_mode = self.final_results['a'].loc[self.final_results['Probability'].idxmax()]
        self.ae = self.ae_mode


        # Interval: lambda +- 1/2^m (clipped to [0, 1/2]) transformed to a
        lam = np.arccos(np.sqrt(np.clip(self.ae, 0.0, 1.0))) / np.pi
        delta = 1.0 / 2 ** self.auxiliar_qbits_number
        self.ae_l = 0.0 if lam + delta >= 0.5 else np.cos(np.pi * (lam + delta)) ** 2
        self.ae_u = 1.0 if lam - delta <= 0.0 else np.cos(np.pi * (lam - delta)) ** 2
        end = time.time()
        self.run_time = end - start
        #Total number of oracle calls
        self.oracle_calls = self.shots * (np.sum(
            [2 * (2 ** i) for i in range(n_aux)]
        ) + 1)
        #Maximum number of oracle applications
        self.max_oracle_depth = 2 ** (int(n_aux)-1) + 1
        self.quantum_times = self.cqpe.quantum_times
        self.quantum_time = sum(self.cqpe.quantum_times)

        return self.ae
