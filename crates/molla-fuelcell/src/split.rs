//! Share of a load between a stack and a battery: the stack gives the steady part and holds the
//! charge, the battery gives and takes the rest.

use molla_math::Real;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Split {
    /// Least and most net power asked of the stack, W.
    pub least: Real,
    pub most: Real,
    /// Fastest change of that power, W/s.
    pub rate: Real,
    /// Time over which the load is averaged, s.
    pub smooth: Real,
    /// Charge of the battery to return to, from 0 to 1, and power for a whole charge missing, W.
    pub charge: Real,
    pub gain: Real,
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SplitState {
    /// Averaged load and power asked of the stack, W.
    pub mean: Real,
    pub stack: Real,
}

/// Where the power of a moment comes from, W: `load = stack + battery + missing - refused`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Shares {
    pub stack: Real,
    /// Positive when the battery gives.
    pub battery: Real,
    /// Part of the load that nobody can serve.
    pub missing: Real,
    /// Power that the battery cannot take, for the brakes or a resistor.
    pub refused: Real,
}

impl Split {
    pub fn validate(&self) -> Result<(), &'static str> {
        let positive = [self.most - self.least, self.rate, self.smooth];
        if positive.iter().any(|v| !(v.is_finite() && *v > 0.0)) {
            return Err("split needs a range of power, a rate and a time");
        }
        if !(self.least >= 0.0 && self.gain >= 0.0 && (0.0..=1.0).contains(&self.charge)) {
            return Err("split charge must be a share and its powers nonnegative");
        }
        Ok(())
    }

    /// Net power to ask of the stack for a load in W, negative when braking, with a battery at
    /// this charge. `limits` is the power that the battery allows now, from the strongest charging
    /// (at most 0) to the strongest giving (at least 0).
    pub fn ask(
        &self,
        state: &mut SplitState,
        load: Real,
        charge: Real,
        limits: [Real; 2],
        dt: Real,
    ) -> Real {
        state.mean += (load - state.mean) * (1.0 - (-dt / self.smooth).exp());
        let steady = state.mean.max(0.0) + self.gain * (self.charge - charge);
        // What the battery cannot give must come from the stack.
        let wanted = steady
            .max(load - limits[1])
            .min(load - limits[0])
            .clamp(self.least, self.most);
        let most = self.rate * dt;
        state.stack += (wanted - state.stack).clamp(-most, most);
        state.stack
    }

    /// Shares of a load when the stack really gives `stack`.
    pub fn share(&self, load: Real, stack: Real, limits: [Real; 2]) -> Shares {
        let rest = load - stack;
        let battery = rest.clamp(limits[0].min(0.0), limits[1].max(0.0));
        Shares {
            stack,
            battery,
            missing: (rest - battery).max(0.0),
            refused: (battery - rest).max(0.0),
        }
    }
}
