//! Whether the operations on secrets leave them in freed memory: a global allocator that reads
//! every block before it frees it, around key generation, the encoding, decoding, checks and
//! expansion of a secret key, SampPre, the big-integer NTRUSolve and a product by a secret
//! ternary polynomial.
//!
//! With the feature `zeroize` (the default) every block that these operations free must hold
//! only zeros, at both parameter sets, the reallocations of growing vectors included (the
//! allocator's `realloc` frees the old block through `dealloc`). One public value may be freed as
//! it is: the encoding of SampPre's target, which SampPre hashes into its seed, and whose bytes
//! the test knows. Without the feature the test checks that it does find blocks with data in
//! them, which shows that it sees what it looks for. The secrets that the test itself holds are
//! wiped by it before they are dropped, and public values (a public key, a target) are dropped
//! outside the measured spans.
//!
//! ```text
//! cargo test --release --test heap_wipe
//! NTRU_HEAP_WIPE_TRACE=1 cargo test --release --test heap_wipe   # a backtrace per block
//! ```
//!
//! A program of its own (`harness = false`): one thread, so that no other thread frees memory
//! during a measured span, besides the threads of rayon's pool that `samp_pre_batch` uses with
//! the feature `parallel`. What it cannot see: copies on the stack, in registers and in memory
//! that is never freed during the span (a value that the caller keeps).

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::RwLock;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::Relaxed};

use ntru_trapdoor::hazmat::ntru_solve;
use ntru_trapdoor::{ExpandedKey, Params, RqPoly, SecretKey, samp_pre, samp_pre_batch, trapgen};
use zeroize::{Zeroize, Zeroizing};

/// The system allocator, which counts the blocks with a nonzero byte that it frees while
/// [`RECORDING`] is set.
struct Inspect;

static RECORDING: AtomicBool = AtomicBool::new(false);
static TRACING: AtomicBool = AtomicBool::new(false);
static IN_TRACE: AtomicBool = AtomicBool::new(false);
static BLOCKS: AtomicUsize = AtomicUsize::new(0);
static DIRTY: AtomicUsize = AtomicUsize::new(0);
static DIRTY_BYTES: AtomicUsize = AtomicUsize::new(0);
static PUBLIC_BLOCKS: AtomicUsize = AtomicUsize::new(0);
/// Public values that may be freed with their data: a block equal to one of them is counted
/// apart.
static PUBLIC: RwLock<Vec<Vec<u8>>> = RwLock::new(Vec::new());

// SAFETY: every call goes to the system allocator with the same arguments. `dealloc` reads the
// block that it is about to free, whose `layout.size()` bytes are valid and initialized or not,
// as `u8`s that it only compares with zero, before it frees it.
unsafe impl GlobalAlloc for Inspect {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        // SAFETY: as the system allocator's.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        if RECORDING.load(Relaxed) && !IN_TRACE.load(Relaxed) {
            // SAFETY: `ptr` holds `layout.size()` bytes until the call below frees them. Reading
            // bytes that were never written gives some value, which is all that is compared.
            let dirty =
                unsafe { (0..layout.size()).any(|i| core::ptr::read_volatile(ptr.add(i)) != 0) };
            BLOCKS.fetch_add(1, Relaxed);
            // SAFETY: as above.
            // A reader never waits: the list changes only outside the spans.
            let public = dirty
                && PUBLIC.try_read().is_ok_and(|p| {
                    p.iter().any(|v| {
                        v.len() == layout.size()
                            && unsafe { core::slice::from_raw_parts(ptr, layout.size()) } == v
                    })
                });
            if public {
                PUBLIC_BLOCKS.fetch_add(1, Relaxed);
            } else if dirty {
                DIRTY.fetch_add(1, Relaxed);
                DIRTY_BYTES.fetch_add(layout.size(), Relaxed);
                if TRACING.load(Relaxed) {
                    IN_TRACE.store(true, Relaxed);
                    eprintln!(
                        "a block of {} bytes freed with data:\n{}",
                        layout.size(),
                        std::backtrace::Backtrace::force_capture()
                    );
                    IN_TRACE.store(false, Relaxed);
                }
            }
        }
        // SAFETY: as the system allocator's.
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static ALLOCATOR: Inspect = Inspect;

/// What a measured span freed: blocks, blocks with a nonzero byte, and their bytes.
struct Span {
    name: String,
    blocks: usize,
    dirty: usize,
    dirty_bytes: usize,
    public: usize,
}

/// Runs `op` with the counters on.
fn measure(name: &str, op: impl FnOnce()) -> Span {
    BLOCKS.store(0, Relaxed);
    DIRTY.store(0, Relaxed);
    DIRTY_BYTES.store(0, Relaxed);
    PUBLIC_BLOCKS.store(0, Relaxed);
    RECORDING.store(true, Relaxed);
    op();
    RECORDING.store(false, Relaxed);
    Span {
        name: name.to_string(),
        blocks: BLOCKS.load(Relaxed),
        dirty: DIRTY.load(Relaxed),
        dirty_bytes: DIRTY_BYTES.load(Relaxed),
        public: PUBLIC_BLOCKS.load(Relaxed),
    }
}

/// A public target: canonical coefficients spread over [0, q).
fn target(params: &Params) -> RqPoly {
    let c: Vec<u32> = (0..params.n() as u32)
        .map(|i| i.wrapping_mul(7919) % params.q)
        .collect();
    RqPoly::from_coeffs(params, &c).expect("canonical coefficients")
}

/// The operations once, outside the spans. With the feature `simd` the first calls decide which
/// kernels the processor runs, once per process, and on Windows each decision reads
/// `NTRU_TRAPDOOR_SCALAR` through a block that holds the variable's name in UTF-16, public, which
/// the standard library frees as it is. With the feature `parallel` the first batch starts rayon's
/// threads, whose setup frees blocks of its own.
fn warm_up() {
    for params in [Params::PCS, Params::FALCON_1024] {
        let (_, sk) = trapgen(&params, &[0xee; 32]).expect("trapgen");
        let ek = ExpandedKey::new(&sk).expect("a valid key");
        let t = target(&params);
        drop(samp_pre(&ek, &t, &[0xee; 32]).expect("a preimage"));
        let seeds = [[0xef; 32]; 4];
        let items: Vec<(&RqPoly, &[u8; 32])> = seeds.iter().map(|s| (&t, s)).collect();
        drop(samp_pre_batch(&ek, &items));
        let a = t.prepare();
        drop(a.mul_ternary(&RqPoly::from_coeffs(&params, &vec![1; params.n()]).unwrap()));
    }
}

fn spans() -> Vec<Span> {
    warm_up();
    let mut out = Vec::new();
    for params in [Params::PCS, Params::FALCON_1024] {
        let name = params.name;
        for i in 0..3u8 {
            // The public key is kept until the span ends, and dropped outside it.
            let mut pk = None;
            out.push(measure(
                &format!("{name}: key generation, seed {i}"),
                || {
                    let (p, sk) = trapgen(&params, &[i ^ 0x3c; 32]).expect("trapgen");
                    pk = Some(p);
                    drop(sk);
                },
            ));
            drop(pk);
        }
        let (pk, sk) = trapgen(&params, &[0x77; 32]).expect("trapgen");
        let mut bytes = Some(sk.to_bytes());
        out.push(measure(&format!("{name}: encode a secret key"), || {
            drop(sk.to_bytes());
        }));
        out.push(measure(&format!("{name}: decode and check it"), || {
            let bytes = bytes.take().expect("the encoding");
            drop(SecretKey::from_bytes(&params, &bytes).expect("a valid key"));
        }));
        out.push(measure(&format!("{name}: check it"), || {
            sk.validate().expect("a valid key");
        }));
        let mut public = None;
        out.push(measure(&format!("{name}: its public key"), || {
            public = Some(sk.public_key().expect("a public key"));
        }));
        assert!(public.as_ref() == Some(&pk));
        drop(public);
        out.push(measure(&format!("{name}: expand it"), || {
            drop(ExpandedKey::new(&sk).expect("a valid key"));
        }));
        let ek = ExpandedKey::new(&sk).expect("a valid key");
        let t = target(&params);
        PUBLIC.write().unwrap().push(t.to_bytes());
        out.push(measure(&format!("{name}: SampPre, three calls"), || {
            for s in 0..3u8 {
                drop(samp_pre(&ek, &t, &[s; 32]).expect("a preimage"));
            }
        }));
        let seeds: Vec<[u8; 32]> = (0..8u8).map(|s| [s ^ 0xa5; 32]).collect();
        let items: Vec<(&RqPoly, &[u8; 32])> = seeds.iter().map(|s| (&t, s)).collect();
        // The vector of the results is the caller's: the preimages in it are dropped (and wipe
        // themselves) in the span, and its buffer outside it.
        let mut results = Vec::new();
        out.push(measure(
            &format!("{name}: samp_pre_batch, eight calls"),
            || {
                results = samp_pre_batch(&ek, &items);
                for r in results.iter_mut() {
                    r.as_mut().expect("a preimage").zeroize();
                }
            },
        ));
        drop((items, results));
        PUBLIC.write().unwrap().clear();
        out.push(measure(&format!("{name}: big-integer NTRUSolve"), || {
            let (mut big_f, mut big_g) =
                ntru_solve(params.q, sk.f(), sk.g()).expect("the key's solution");
            big_f.zeroize();
            big_g.zeroize();
        }));
        let a = target(&params).prepare();
        drop(a.mul_ternary(&RqPoly::from_coeffs(&params, &vec![1; params.n()]).unwrap()));
        let c: Vec<u32> = (0..params.n())
            .map(|i| [params.q - 1, 0, 1][i * 5 % 3])
            .collect();
        let tern = Zeroizing::new(RqPoly::from_coeffs(&params, &c).expect("ternary"));
        out.push(measure(
            &format!("{name}: a product by a secret ternary polynomial"),
            || {
                let mut prod = a.mul_ternary(&tern);
                prod.zeroize();
            },
        ));
        drop((pk, ek, t));
    }
    out
}

fn main() {
    TRACING.store(std::env::var_os("NTRU_HEAP_WIPE_TRACE").is_some(), Relaxed);
    let spans = spans();
    let mut any_dirty = false;
    for s in &spans {
        println!(
            "{:<60} {:>6} blocks freed, {:>4} with data ({} bytes), {} public",
            s.name, s.blocks, s.dirty, s.dirty_bytes, s.public
        );
        any_dirty |= s.dirty > 0;
    }
    let keygen_dirty = spans
        .iter()
        .filter(|s| s.name.contains("key generation"))
        .all(|s| s.dirty > 0);
    if cfg!(feature = "zeroize") {
        assert!(
            !any_dirty,
            "blocks with secrets were freed without being wiped"
        );
        println!("heap_wipe: every block freed in the spans was wiped");
    } else {
        assert!(
            keygen_dirty,
            "without the feature `zeroize` key generation should leave data in freed blocks"
        );
        println!("heap_wipe: without `zeroize`, freed blocks hold data, as expected");
    }
}
