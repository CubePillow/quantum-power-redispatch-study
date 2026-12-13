// Fork addition (quantum-power-redispatch-study), Apache License 2.0 as the
// rest of CUAOA.
//
// Upload a precomputed cost diagonal once to the GPU (see
// internal/include/wrapper/diagonal.hpp). Every later CUAOA call on this
// handle with log2(len) qubits uses it instead of the polynomial.

use super::Handle;
use libc::c_void;

extern "C" {
    fn setCostDiagonalWrapper(handle: *mut c_void, numNodes: usize, diagonal: *const f64) -> i32;
    fn clearCostDiagonalWrapper(handle: *mut c_void);
}

/// Copies `diagonal` (length 2^n, index = basis state) to the GPU and
/// returns n.
pub fn set_cost_diagonal(handle: &Handle, diagonal: &[f64]) -> Result<usize, String> {
    let len = diagonal.len();
    if len < 2 || !len.is_power_of_two() {
        return Err(format!("diagonal length {} is not a power of two >= 2", len));
    }
    let num_qubits = len.trailing_zeros() as usize;
    let lock_guard = handle.ptr().lock().unwrap();
    let status =
        unsafe { setCostDiagonalWrapper(lock_guard.as_ptr(), num_qubits, diagonal.as_ptr()) };
    match status {
        0 => Ok(num_qubits),
        1 => Err(format!(
            "diagonal has {} qubits, more than the handle was created for (create_handle)",
            num_qubits
        )),
        _ => Err("copying the cost diagonal to the GPU failed".to_string()),
    }
}

/// Switches the handle back to the polynomial cost.
pub fn clear_cost_diagonal(handle: &Handle) {
    let lock_guard = handle.ptr().lock().unwrap();
    unsafe { clearCostDiagonalWrapper(lock_guard.as_ptr()) }
}
