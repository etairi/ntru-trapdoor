//! Memcheck's constant-time check (feature `ctgrind`), meant to run under Valgrind:
//!
//! ```text
//! cargo test --release --features ctgrind --test ctgrind --no-run
//! valgrind --error-exitcode=1 target/release/deps/ctgrind-<hash>
//! ```
//!
//! The seed of key generation, the bytes of the secret key, the seeds of SampPre and the
//! coefficients of a ternary factor are marked undefined, so that Memcheck reports every branch
//! and memory address that depends on them. The crate marks what is revealed by design
//! (`src/ctgrind.rs`), so that the check passes with no report. Outside Valgrind the test only
//! runs the operations.
#![cfg(feature = "ctgrind")]

use ntru_trapdoor::{ExpandedKey, Params, RqPoly, SecretKey, samp_pre, trapgen};
use side_channel_toolkit::ctgrind::{public, running_on_valgrind, secret};

fn phase(name: &str) {
    if running_on_valgrind() {
        eprintln!("==PHASE== {name}");
    }
}

#[test]
fn constant_time_under_memcheck() {
    for params in [Params::PCS, Params::FALCON_1024] {
        phase(&format!("trapgen q = {} (secret seed)", params.q));
        let mut seed = [7u8; 32];
        secret(&mut seed[..]);
        let (pk, sk) = trapgen(&params, &seed).unwrap();
        drop(pk);
        if params.q != Params::PCS.q {
            // SampPre at FALCON_1024 keeps fn-dsa's lazy Bernoulli test (docs/security.md).
            continue;
        }

        phase("decode the secret key (secret bytes)");
        let mut bytes = sk.to_bytes().to_vec();
        // the header byte names the parameter set: public
        secret(&mut bytes[1..]);
        let sk = SecretKey::from_bytes(&params, &bytes).unwrap();

        phase("expand the key");
        let ek = ExpandedKey::new(&sk).unwrap();
        let t = RqPoly::from_coeffs(&params, &vec![12345; params.n()]).unwrap();
        for call in 0..3u8 {
            phase(&format!("samp_pre call {call} (secret seed)"));
            let mut s_seed = [call; 32];
            secret(&mut s_seed[..]);
            let s = samp_pre(&ek, &t, &s_seed).unwrap();
            let mut norm = s.norm_sq();
            public(&mut norm);
            assert!(norm > 0);
        }
        phase("a product by a secret ternary polynomial");
        let n = params.n();
        let a: Vec<u32> = (0..n as u32).map(|i| i * 7919 % params.q).collect();
        let a = RqPoly::from_coeffs(&params, &a).unwrap().prepare();
        let mut c: Vec<u32> = (0..n).map(|i| [params.q - 1, 0, 1][i * 5 % 3]).collect();
        secret(&mut c[..]);
        let t = RqPoly::from_coeffs(&params, &c).unwrap();
        drop(a.mul_ternary(&t));
    }
    phase("done");
}
