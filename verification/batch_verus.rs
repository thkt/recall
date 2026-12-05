#![feature(proc_macro_hygiene)]
use vstd::prelude::*;

#[path = "../src/batch.rs"]
mod batch;

verus! {
pub assume_specification[i64::saturating_add](a: i64, b: i64) -> (r: i64)
    ensures r == vstd::math::min(i64::MAX as int, vstd::math::max(i64::MIN as int, a + b));

#[verifier::prophetic]
pub open spec fn prefix<F: Fn(usize) -> i64>(f: F, n: nat) -> int
    decreases n
{
    if n == 0 { 0 } else {
        let previous = (n - 1) as nat;
        let size = choose|v: i64| #[trigger] f.ensures((previous as usize,), v);
        prefix(f, previous) + size
    }
}
}
