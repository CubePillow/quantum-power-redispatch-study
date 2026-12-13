/* Fork addition (quantum-power-redispatch-study), Apache License 2.0 as the
 * rest of CUAOA. See include/wrapper/diagonal.hpp.
 */

#include "wrapper/diagonal.hpp"
#include <cuda_runtime.h>

extern "C" {

int setCostDiagonalWrapper(CUAOAHandle *handle, size_t numNodes,
                           const double *diagonal) {
  if (numNodes > handle->maxNumBits) {
    return 1;
  }
  cudaSetDevice(handle->device);
  size_t numStates = (size_t)1 << numNodes;
  cudaError_t status = cudaMemcpyAsync(
      handle->deviceCostHamiltonian, diagonal, numStates * sizeof(double),
      cudaMemcpyHostToDevice, handle->stream);
  cudaStreamSynchronize(handle->stream);
  if (status != cudaSuccess) {
    handle->customCost = false;
    return 2;
  }
  handle->customCost = true;
  handle->customCostNodes = numNodes;
  return 0;
}

void clearCostDiagonalWrapper(CUAOAHandle *handle) {
  handle->customCost = false;
  handle->customCostNodes = 0;
}
}
