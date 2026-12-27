//! Checks that run again only when something they read has changed.

use crate::BufferRevision;
use molla_core::Result;

/// The arrays and numbers a check read when it last passed.
#[derive(Clone, Debug)]
pub struct PassedCheck<const ARRAYS: usize, const NUMBERS: usize> {
    read: Option<([BufferRevision; ARRAYS], [usize; NUMBERS])>,
}

impl<const ARRAYS: usize, const NUMBERS: usize> Default for PassedCheck<ARRAYS, NUMBERS> {
    fn default() -> Self {
        Self { read: None }
    }
}

impl<const ARRAYS: usize, const NUMBERS: usize> PassedCheck<ARRAYS, NUMBERS> {
    /// Runs `check` unless it passed on these same revisions and numbers. `arrays` and `numbers`
    /// name everything `check` reads; a check that failed runs again on the next call.
    pub fn run(
        &mut self,
        arrays: [BufferRevision; ARRAYS],
        numbers: [usize; NUMBERS],
        check: impl FnOnce() -> Result<()>,
    ) -> Result<()> {
        let read = Some((arrays, numbers));
        if self.read != read {
            self.read = None;
            check()?;
            self.read = read;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Buffer, BufferUsage};
    use molla_core::Error;

    #[test]
    fn a_check_runs_again_after_a_change_and_after_a_failure() {
        let mut list = Buffer::from_vec(vec![1u32, 2], BufferUsage::Storage);
        let mut passed = PassedCheck::<1, 1>::default();
        let mut runs = 0;
        let mut check = |list: &Buffer<u32>, count: usize| {
            passed.run([list.revision()], [count], || {
                runs += 1;
                match list.host()?[0] {
                    0 => Err(Error::Storage("zero".into())),
                    _ => Ok(()),
                }
            })
        };
        check(&list, 2).unwrap();
        check(&list, 2).unwrap();
        check(&list, 1).unwrap();
        list.host_mut().unwrap()[0] = 0;
        assert!(check(&list, 1).is_err());
        assert!(check(&list, 1).is_err());
        list.host_mut().unwrap()[0] = 1;
        check(&list, 1).unwrap();
        check(&Buffer::from_vec(vec![1, 2], BufferUsage::Storage), 1).unwrap();
        assert_eq!(runs, 6);
    }
}
