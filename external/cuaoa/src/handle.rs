// Copyright 2024 Jonas Blenninger
// Modified in 2026 for quantum-power-redispatch-study: precomputed cost diagonal (see FORK.md).
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

use cuaoa::prelude::{clear_cost_diagonal as clear_diag, set_cost_diagonal as set_diag, Handle};
use numpy::PyReadonlyArray1;
use pyo3::{
    exceptions::{PyRuntimeError, PyValueError},
    prelude::*,
};

#[pyclass(mapping, module = "pycuaoa")]
pub struct PyHandle {
    is_destroyed: bool,
    handle: Handle,
}

unsafe impl Send for PyHandle {}

impl PyHandle {
    pub fn get(&self) -> &Handle {
        &self.handle
    }
}

#[pymethods]
impl PyHandle {
    pub fn destroy(&mut self) -> PyResult<()> {
        if self.is_destroyed {
            return Err(PyRuntimeError::new_err("handle is already destroyed"));
        }
        self.handle.destroy();
        self.is_destroyed = true;
        Ok(())
    }
}

#[pyfunction]
#[pyo3[name = "create_handle", signature = (max_nodes, device=None, exact=None), text_signature="(max_nodes, device=None, exact=None)"]]
pub fn create_handle(max_nodes: usize, device: Option<i32>, exact: Option<bool>) -> PyHandle {
    PyHandle {
        is_destroyed: false,
        handle: Handle::new(max_nodes, device, exact),
    }
}

// Fork addition (quantum-power-redispatch-study): precomputed cost diagonal.

#[pyfunction]
#[pyo3(name = "set_cost_diagonal", signature = (handle, diagonal), text_signature = "(handle, diagonal, /)")]
/// Upload a cost diagonal (float64, length 2^n, index = basis state, bit q =
/// qubit q) once to the GPU. Every later CUAOA call on this handle with n
/// qubits uses it instead of the polynomial of the CUAOA object (create the
/// object with CUAOA.from_map(n, {}, depth=...)). Returns n.
pub fn set_cost_diagonal(handle: &PyHandle, diagonal: PyReadonlyArray1<f64>) -> PyResult<usize> {
    let data = diagonal
        .as_slice()
        .map_err(|_| PyValueError::new_err("diagonal must be a contiguous float64 array"))?;
    set_diag(handle.get(), data).map_err(PyRuntimeError::new_err)
}

#[pyfunction]
#[pyo3(name = "clear_cost_diagonal", signature = (handle), text_signature = "(handle, /)")]
/// Switch the handle back to the polynomial cost.
pub fn clear_cost_diagonal(handle: &PyHandle) {
    clear_diag(handle.get())
}
