//! Trial of the free values of the stages, one at a time.

use std::cell::Cell;
use std::sync::Mutex;

thread_local! {
    static ONE: Cell<(&'static str, f64)> = const { Cell::new(("", 1.0)) };
    static USED: Cell<bool> = const { Cell::new(false) };
}

pub fn tried(name: &'static str, value: f64) -> f64 {
    let (one, times) = ONE.get();
    if one == name {
        USED.set(true);
        times * value
    } else {
        value
    }
}

/// What `run` finds as built, and with each of the named values 0.8 and 1.25 times as large.
/// A name that the run never asks for is an error.
pub fn vary<T: Send>(
    names: &[&'static str],
    run: impl Fn() -> T + Sync,
) -> Vec<(&'static str, f64, T)> {
    let mut cases = vec![("as built", 1.0)];
    for name in names {
        cases.extend([(*name, 0.8), (*name, 1.25)]);
    }
    let count = cases.len();
    let left = Mutex::new(cases.into_iter().enumerate());
    let found = Mutex::new(Vec::with_capacity(count));
    std::thread::scope(|scope| {
        for _ in 0..4 {
            scope.spawn(|| {
                loop {
                    let next = left.lock().unwrap().next();
                    let Some((place, (name, times))) = next else {
                        break;
                    };
                    ONE.set((name, times));
                    USED.set(name == "as built");
                    let result = run();
                    assert!(USED.get(), "nothing asks for {name}");
                    found.lock().unwrap().push((place, name, times, result));
                }
            });
        }
    });
    let mut found = found.into_inner().unwrap();
    found.sort_by_key(|f| f.0);
    assert_eq!(found.len(), count);
    found
        .into_iter()
        .map(|(_, name, times, result)| (name, times, result))
        .collect()
}
