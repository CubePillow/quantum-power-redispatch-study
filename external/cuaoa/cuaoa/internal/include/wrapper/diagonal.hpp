/* Fork addition (quantum-power-redispatch-study), Apache License 2.0 as the
 * rest of CUAOA.
 *
 * Upload a precomputed cost diagonal (length 2^numNodes, index = basis
 * state, bit q = qubit q) once to the GPU. Afterwards every CUAOA call on
 * this handle with numNodes qubits (expectation value, statevector, sample,
 * gradients, L-BFGS optimize) uses it instead of the polynomial, so any
 * classical cost function can be simulated, e.g. Prog-QAOA programs.
 */

#ifndef DIAGONAL_WRAPPER_HPP
#define DIAGONAL_WRAPPER_HPP

#include "cuaoa/handle.hpp"
#include <cstddef>

#ifdef __cplusplus
extern "C" {
#endif

// 0: ok, 1: numNodes > handle capacity (create_handle(max_nodes)),
// 2: CUDA copy failed.
int setCostDiagonalWrapper(CUAOAHandle *handle, size_t numNodes,
                           const double *diagonal);

// Back to the polynomial cost of the CUAOA object.
void clearCostDiagonalWrapper(CUAOAHandle *handle);

#ifdef __cplusplus
}
#endif

#endif
