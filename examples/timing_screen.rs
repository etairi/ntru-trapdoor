//! A timing screen of the computations on secrets with the feature `constant-time`, with
//! side-channel-toolkit's `timing` (dudect's test): the decoding and checks of a secret key, its
//! expansion, SampPre, the work of key generation on one candidate, a product by a secret
//! ternary polynomial and the comparison of two preimages, each of which must show no
//! difference. The big-integer NTRUSolve, which is documented as variable time, must show one:
//! it shows that the test sees a leak where there is one.
//!
//! ```text
//! cargo run --release --features constant-time --example timing_screen -- \
//!     [--scale X] [--measurements N] [--no-dit] [FILTER]
//! ```
//!
//! Each target runs three tests, each of which times the operation on inputs of two classes, in
//! a random order, and compares the two distributions with Welch's t-test (`timing::Test`):
//! - `random`: a fixed secret against secrets drawn at random, dudect's test.
//! - `fixed`: the fixed secret against a second fixed secret. On an Apple M4 a load takes a time
//!   that depends on whether its value repeats from one call to the next, which a fixed class
//!   makes it do and a random class does not (side-channel-toolkit's documentation of `timing`).
//!   So a `random` test of code without a branch, an address or an instruction whose time
//!   depends on the secret may still flag there, and the `fixed` test, whose two classes repeat
//!   alike, tells such an effect from a dependence on the values.
//! - `control`: the fixed secret in both classes, which must not flag.
//!
//! An input is an array, which the test keeps in its own buffer for both classes alike, and the
//! operation builds what it needs from it: a secret key from its encoding, a polynomial from its
//! coefficients. An input that owned memory on the heap would not do. The test draws an input of
//! each class and keeps one, so the input that a class keeps was always allocated first or
//! always second, and where it lies against the other data then depends on the class. A
//! comparison of preimages held in vectors flagged in its control that way on an Apple M4 (|t|
//! up to 50, the same values in both classes). So the decoding of the key is part of the
//! expansion's target, and the decoding and the expansion are part of SampPre's.
//!
//! A test whose verdict is not the expected one runs once more with another seed, in a new
//! process of this program, and the screen fails only if the repeat agrees, since a statistic
//! lands beyond the threshold now and then without a leak (side-channel-toolkit's
//! documentation). `--scale` multiplies the measurements of every test, and `--measurements`
//! sets them. FILTER keeps the targets whose name contains it. On AArch64 the whole screen runs
//! with Arm's DIT set, which the crate sets itself around these operations but not around a
//! product or a comparison, unless `--no-dit`.
//!
//! The exit status is 0 when every test behaves as expected.

use std::hint::black_box;
use std::process::{Command, ExitCode};
use std::sync::OnceLock;

use ntru_trapdoor::hazmat::ntru_solve;
use ntru_trapdoor::{
    ExpandedKey, Params, Preimage, RqPoly, SecretKey, samp_pre, trapgen, trapgen_from_fg,
};
use side_channel_toolkit::dit::DitGuard;
use side_channel_toolkit::timing::{Report, Rng, Test};

/// The degree of both parameter sets.
const N: usize = 1024;
/// The bytes of an input that holds an encoded secret key (5889 at `Params::PCS`, 4097 at
/// `Params::FALCON_1024`).
const KEY_BYTES: usize = 6144;
/// The keys of a parameter set: index 0 is the fixed secret, index 1 the second fixed secret,
/// and the others are drawn at random.
const KEYS: usize = 34;

/// The two classes of a test.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Mode {
    /// The fixed secret against random ones.
    Random,
    /// The fixed secret against a second fixed one.
    Fixed,
    /// The fixed secret in both classes.
    Control,
}

impl Mode {
    const ALL: [Mode; 3] = [Mode::Random, Mode::Fixed, Mode::Control];

    fn name(self) -> &'static str {
        match self {
            Mode::Random => "random",
            Mode::Fixed => "fixed",
            Mode::Control => "control",
        }
    }

    fn parse(s: &str) -> Option<Mode> {
        Mode::ALL.into_iter().find(|m| m.name() == s)
    }

    /// The index of the secret of an input: 0 for the fixed class, and for the other class a
    /// random one of the indices 2 to `count - 1`, the second fixed secret (1), or the fixed one
    /// again.
    fn pick(self, fixed: bool, count: usize, rng: &mut Rng) -> usize {
        if fixed {
            return 0;
        }
        match self {
            Mode::Random => 2 + rng.below((count - 2) as u64) as usize,
            Mode::Fixed => 1,
            Mode::Control => 0,
        }
    }
}

/// Whether a target must show no difference or must show one.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    Clean,
    Leaky,
}

struct Target {
    name: &'static str,
    kind: Kind,
    /// The measurements of a test, before `--scale`.
    measurements: usize,
    run: fn(Test, Mode) -> Report,
}

const TARGETS: &[Target] = &[
    Target {
        name: "decode and check a secret key (q = 1048573)",
        kind: Kind::Clean,
        measurements: 100_000,
        run: decode_q1048573,
    },
    Target {
        name: "decode and expand a secret key (q = 1048573)",
        kind: Kind::Clean,
        measurements: 50_000,
        run: expand_q1048573,
    },
    Target {
        name: "decode and expand a secret key (Falcon-1024)",
        kind: Kind::Clean,
        measurements: 50_000,
        run: expand_falcon,
    },
    Target {
        name: "decode, expand and SampPre (q = 1048573)",
        kind: Kind::Clean,
        measurements: 50_000,
        run: samp_pre_q1048573,
    },
    Target {
        name: "key generation on an accepted candidate (q = 1048573)",
        kind: Kind::Clean,
        measurements: 10_000,
        run: keygen_q1048573,
    },
    Target {
        name: "key generation on an accepted candidate (Falcon-1024)",
        kind: Kind::Clean,
        measurements: 10_000,
        run: keygen_falcon,
    },
    Target {
        name: "product by a secret ternary polynomial (q = 1048573)",
        kind: Kind::Clean,
        measurements: 100_000,
        run: ternary_q1048573,
    },
    Target {
        name: "comparison of two preimages (q = 1048573)",
        kind: Kind::Clean,
        measurements: 100_000,
        run: preimage_eq,
    },
    Target {
        name: "big-integer NTRUSolve, variable time (q = 1048573)",
        kind: Kind::Leaky,
        measurements: 10_000,
        run: bigint_solve_q1048573,
    },
];

/// [`KEYS`] keys of `params`, from fixed seeds.
fn make_keys(params: Params) -> Vec<SecretKey> {
    assert_eq!(params.n(), N);
    (0..KEYS as u64)
        .map(|i| {
            let mut seed = [0x5a; 32];
            seed[..8].copy_from_slice(&i.to_le_bytes());
            trapgen(&params, &seed).expect("trapgen").1
        })
        .collect()
}

fn q1048573_keys() -> &'static [SecretKey] {
    static KEYS: OnceLock<Vec<SecretKey>> = OnceLock::new();
    KEYS.get_or_init(|| make_keys(Params::PCS))
}

fn falcon1024_keys() -> &'static [SecretKey] {
    static KEYS: OnceLock<Vec<SecretKey>> = OnceLock::new();
    KEYS.get_or_init(|| make_keys(Params::FALCON_1024))
}

/// The encodings of `keys`, each in an array of [`KEY_BYTES`], and their length.
fn encodings(keys: &[SecretKey]) -> (Vec<[u8; KEY_BYTES]>, usize) {
    let len = keys[0].to_bytes().len();
    let arrays = keys
        .iter()
        .map(|sk| {
            let mut a = [0u8; KEY_BYTES];
            a[..len].copy_from_slice(&sk.to_bytes());
            a
        })
        .collect();
    (arrays, len)
}

/// The polynomials `f` and `g` of `keys`.
fn fg(keys: &[SecretKey]) -> Vec<([i16; N], [i16; N])> {
    keys.iter()
        .map(|sk| {
            let (mut f, mut g) = ([0i16; N], [0i16; N]);
            f.copy_from_slice(sk.f());
            g.copy_from_slice(sk.g());
            (f, g)
        })
        .collect()
}

/// A public target of SampPre and a public factor of the products.
fn public_poly(params: &Params) -> RqPoly {
    let c: Vec<u32> = (0..params.n() as u32)
        .map(|i| i.wrapping_mul(7919) % params.q)
        .collect();
    RqPoly::from_coeffs(params, &c).expect("canonical coefficients")
}

/// Runs a test whose inputs `make` returns from the index of a secret, for both classes alike.
fn run_indexed<I>(
    test: Test,
    mode: Mode,
    count: usize,
    make: impl Fn(usize, &mut Rng) -> I,
    op: impl FnMut(&mut I),
) -> Report {
    test.run(
        |rng| {
            let i = mode.pick(true, count, rng);
            make(i, rng)
        },
        |rng| {
            let i = mode.pick(false, count, rng);
            make(i, rng)
        },
        op,
    )
    .expect("a clock")
}

fn decode_q1048573(test: Test, mode: Mode) -> Report {
    let (keys, len) = encodings(q1048573_keys());
    run_indexed(
        test,
        mode,
        keys.len(),
        |i, _| keys[i],
        |b| {
            drop(black_box(
                SecretKey::from_bytes(&Params::PCS, &b[..len]).expect("a key"),
            ))
        },
    )
}

fn expand(test: Test, mode: Mode, params: Params, keys: &[SecretKey]) -> Report {
    let (keys, len) = encodings(keys);
    run_indexed(
        test,
        mode,
        keys.len(),
        |i, _| keys[i],
        |b| {
            let sk = SecretKey::from_bytes(&params, &b[..len]).expect("a key");
            drop(black_box(ExpandedKey::new(&sk).expect("a valid key")));
        },
    )
}

fn expand_q1048573(test: Test, mode: Mode) -> Report {
    expand(test, mode, Params::PCS, q1048573_keys())
}

fn expand_falcon(test: Test, mode: Mode) -> Report {
    expand(test, mode, Params::FALCON_1024, falcon1024_keys())
}

fn samp_pre_q1048573(test: Test, mode: Mode) -> Report {
    let (keys, len) = encodings(q1048573_keys());
    let t = public_poly(&Params::PCS);
    // A fresh seed for every input, in both classes: the classes differ in the key only.
    run_indexed(
        test,
        mode,
        keys.len(),
        |i, rng| {
            let mut seed = [0u8; 32];
            rng.fill(&mut seed);
            (keys[i], seed)
        },
        |(b, seed)| {
            let sk = SecretKey::from_bytes(&Params::PCS, &b[..len]).expect("a key");
            let ek = ExpandedKey::new(&sk).expect("a valid key");
            drop(black_box(samp_pre(&ek, &t, seed).expect("a preimage")));
        },
    )
}

fn keygen(test: Test, mode: Mode, params: Params, keys: &[SecretKey]) -> Report {
    let pairs = fg(keys);
    run_indexed(
        test,
        mode,
        pairs.len(),
        |i, _| pairs[i],
        |(f, g)| {
            drop(black_box(
                trapgen_from_fg(&params, f, g).expect("an accepted candidate"),
            ))
        },
    )
}

fn keygen_q1048573(test: Test, mode: Mode) -> Report {
    keygen(test, mode, Params::PCS, q1048573_keys())
}

fn keygen_falcon(test: Test, mode: Mode) -> Report {
    keygen(test, mode, Params::FALCON_1024, falcon1024_keys())
}

/// A ternary polynomial of `params` drawn from `rng`, as canonical coefficients.
fn ternary(params: &Params, rng: &mut Rng) -> [u32; N] {
    core::array::from_fn(|_| [params.q - 1, 0, 1][rng.below(3) as usize])
}

fn ternary_q1048573(test: Test, mode: Mode) -> Report {
    let params = Params::PCS;
    let a = public_poly(&params).prepare();
    // The first ternary product builds the centred residues of `a` once (`mul_ternary`).
    drop(a.mul_ternary(&RqPoly::from_coeffs(&params, &[1; N]).expect("ternary")));
    let fixed = [
        ternary(&params, &mut Rng::new(1)),
        ternary(&params, &mut Rng::new(2)),
    ];
    // A random secret is drawn for every input, in both classes, and the fixed secrets replace
    // it: the two classes make their inputs with the same code.
    let make = |i: usize, rng: &mut Rng| {
        let drawn = ternary(&params, rng);
        if i < 2 { fixed[i] } else { drawn }
    };
    run_indexed(test, mode, 3, make, |c| {
        let t = RqPoly::from_coeffs(&params, c).expect("canonical coefficients");
        drop(black_box(a.mul_ternary(&t)));
    })
}

fn preimage_eq(test: Test, mode: Mode) -> Report {
    let keys = q1048573_keys();
    let ek = ExpandedKey::new(&keys[0]).expect("a valid key");
    let reference = samp_pre(&ek, &public_poly(&Params::PCS), &[1; 32]).expect("a preimage");
    assert_eq!((reference.s0.len(), reference.s1.len()), (N, N));
    // The fixed secret equals the reference, the second differs from it in its first
    // coefficient, where a comparison that stops early stops at once, and random ones differ
    // almost everywhere. Noise is drawn for every input, in both classes.
    let make = |i: usize, rng: &mut Rng| {
        let mut s: [[i32; N]; 2] = [[0; N]; 2];
        s[0].copy_from_slice(&reference.s0);
        s[1].copy_from_slice(&reference.s1);
        let noise: [[i32; N]; 2] =
            core::array::from_fn(|_| core::array::from_fn(|_| rng.below(2048) as i32 - 1024));
        match i {
            0 => s,
            1 => {
                s[0][0] ^= 1;
                s
            }
            _ => noise,
        }
    };
    // The operation copies its input into the same two vectors every time, a copy whose time
    // does not depend on the values, and compares.
    let mut p = Preimage {
        s0: vec![0; N],
        s1: vec![0; N],
    };
    run_indexed(test, mode, 3, make, |s| {
        p.s0.copy_from_slice(&s[0]);
        p.s1.copy_from_slice(&s[1]);
        black_box(*black_box(&p) == reference);
    })
}

fn bigint_solve_q1048573(test: Test, mode: Mode) -> Report {
    let pairs = fg(q1048573_keys());
    let q = Params::PCS.q;
    run_indexed(
        test,
        mode,
        pairs.len(),
        |i, _| pairs[i],
        |(f, g)| drop(black_box(ntru_solve(q, f, g))),
    )
}

/// Whether a report is what the target and the mode expect: no difference, except for a leaky
/// target against random secrets.
fn expected(kind: Kind, mode: Mode, report: &Report) -> bool {
    let leak_expected = kind == Kind::Leaky && mode == Mode::Random;
    report.leak() == leak_expected
}

struct Options {
    measurements: Option<usize>,
    scale: f64,
    dit: bool,
    filter: Option<String>,
    /// A single test in a process of its own (a repeat): the target, the mode and the seed.
    only: Option<(String, Mode, u64)>,
}

fn parse_args() -> Result<Options, String> {
    let mut o = Options {
        measurements: None,
        scale: 1.0,
        dit: true,
        filter: None,
        only: None,
    };
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        let mut value = |name: &str| args.next().ok_or(format!("{name} needs a value"));
        match arg.as_str() {
            "--measurements" => {
                let v = value("--measurements")?;
                o.measurements = Some(v.parse().map_err(|_| format!("bad count {v}"))?);
            }
            "--scale" => {
                let v = value("--scale")?;
                o.scale = v.parse().map_err(|_| format!("bad scale {v}"))?;
            }
            "--no-dit" => o.dit = false,
            "--only" => {
                let name = value("--only")?;
                let mode = value("--only")?;
                let seed = value("--only")?;
                let mode = Mode::parse(&mode).ok_or(format!("bad mode {mode}"))?;
                let seed = seed.parse().map_err(|_| format!("bad seed {seed}"))?;
                o.only = Some((name, mode, seed));
            }
            _ if !arg.starts_with('-') && o.filter.is_none() => o.filter = Some(arg),
            _ => return Err(format!("unknown argument {arg}")),
        }
    }
    Ok(o)
}

/// The test of a target in a mode, with its measurements and, for a repeat, its seed.
fn test_of(target: &Target, mode: Mode, o: &Options, seed: Option<u64>) -> Test {
    let n = o
        .measurements
        .unwrap_or((target.measurements as f64 * o.scale) as usize);
    let test = Test::new(format!("{} [{}]", target.name, mode.name())).measurements(n);
    match seed {
        Some(s) => test.seed(s),
        None => test,
    }
}

fn main() -> ExitCode {
    let o = match parse_args() {
        Ok(o) => o,
        Err(e) => {
            eprintln!("timing_screen: {e}");
            return ExitCode::from(2);
        }
    };
    let _dit = o.dit.then(DitGuard::new);

    if let Some((name, mode, seed)) = &o.only {
        let Some(target) = TARGETS.iter().find(|t| t.name == name) else {
            eprintln!("timing_screen: no target {name}");
            return ExitCode::from(2);
        };
        let report = (target.run)(test_of(target, *mode, &o, Some(*seed)), *mode);
        println!("{report}");
        return if expected(target.kind, *mode, &report) {
            ExitCode::SUCCESS
        } else {
            ExitCode::FAILURE
        };
    }

    let exe = std::env::current_exe().expect("the path of this program");
    let mut failures = Vec::new();
    let mut repeated = Vec::new();
    let mut repeats = 0u64;
    for target in TARGETS {
        if o.filter
            .as_ref()
            .is_some_and(|f| !target.name.contains(f.as_str()))
        {
            continue;
        }
        for mode in Mode::ALL {
            // Two fixed classes of a variable-time operation differ by design.
            if target.kind == Kind::Leaky && mode == Mode::Fixed {
                continue;
            }
            let report = (target.run)(test_of(target, mode, &o, None), mode);
            println!("{report}");
            if expected(target.kind, mode, &report) {
                continue;
            }
            // Once more with another seed, in a new process.
            repeats += 1;
            let seed = 0x9e37_79b9_7f4a_7c15 ^ repeats;
            println!("  unexpected: repeating with seed {seed} in a new process");
            let mut cmd = Command::new(&exe);
            cmd.args(["--only", target.name, mode.name(), &seed.to_string()]);
            if let Some(m) = o.measurements {
                cmd.args(["--measurements", &m.to_string()]);
            }
            cmd.args(["--scale", &o.scale.to_string()]);
            if !o.dit {
                cmd.arg("--no-dit");
            }
            let ok = cmd.status().map(|s| s.success()).unwrap_or(false);
            let label = format!("{} [{}]", target.name, mode.name());
            if ok {
                println!("  the repeat behaved as expected");
                repeated.push(label);
            } else {
                println!("  the repeat agreed: FAIL");
                failures.push(label);
            }
        }
    }
    if !repeated.is_empty() {
        println!(
            "unexpected once, as expected on repeat: {}",
            repeated.join("; ")
        );
    }
    if failures.is_empty() {
        println!("timing_screen: every test behaved as expected");
        ExitCode::SUCCESS
    } else {
        println!("timing_screen: FAILED: {}", failures.join("; "));
        ExitCode::FAILURE
    }
}
