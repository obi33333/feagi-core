//! How many times in a row each neuron fired, for areas with a long fire limit. A spike train as long as the limit would answer that too,
//! but takes a bit per burst of the limit for each neuron, and all of it moves on in every burst. A count takes the same for any limit.
//!
//! The fires of a run are `spacing` bursts apart. So there are `spacing` counts per neuron, one for each burst of the last `spacing`, used in
//! turn: the count that a burst replaces is the one from exactly `spacing` bursts before.

use crate::burst_cpu::parallel_burst_engines::rayon_engine::firing::NEURONS_PER_GROUP;
use crate::connectome_basis::spike_train::SpikeTrain;
use rayon::iter::{IndexedParallelIterator, ParallelIterator};
use rayon::slice::{ParallelSlice, ParallelSliceMut};

/// Below this, handing out tasks takes longer than counting
const MIN_GROUPS_PER_TASK: usize = 128;

/// Where the counts of an area are: `spacing` blocks with one count per neuron
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct FireRunPlace {
    first: usize,
    neurons: usize,
    spacing: usize,
    /// The block of the coming burst. Until then it holds the counts from `spacing` bursts before it
    turn: usize,
}

/// The counts of all areas that have them
#[derive(Clone, Default)]
pub(super) struct FireRuns {
    /// By engine cortical index
    places: Vec<Option<FireRunPlace>>,
    /// Area after area, without gaps
    counts: Vec<u32>,
}

impl FireRuns {
    fn place(&self, area: usize) -> Option<FireRunPlace> {
        self.places.get(area).copied().flatten()
    }

    /// How many bursts apart the fires are that are counted in an area. 0 for an area without counts
    pub(super) fn spacing(&self, area: usize) -> usize {
        self.place(area).map_or(0, |place| place.spacing)
    }

    /// Counts the fires in a row of an area from here on, or with a spacing of 0 no longer. Counts it has with this spacing stay. New ones
    /// start with what the spike train of each neuron tells. Only between bursts
    pub(super) fn keep<'a>(&mut self, area: usize, neurons: usize, spacing: usize, train_of: impl Fn(usize) -> SpikeTrain<'a>) {
        if self.place(area).is_some_and(|place| place.spacing == spacing && place.neurons == neurons) {
            return;
        }
        self.remove(area);
        if spacing == 0 {
            return;
        }
        let first = self.counts.len();
        for turn in 0..spacing {
            // Block 0 is the first to be replaced, so it is the one furthest back
            let bursts_ago = spacing - 1 - turn;
            self.counts.extend((0..neurons).map(|neuron| run_in_train(train_of(neuron), bursts_ago, spacing)));
        }
        if self.places.len() <= area {
            self.places.resize(area + 1, None);
        }
        self.places[area] = Some(FireRunPlace { first, neurons, spacing, turn: 0 });
    }

    /// Does nothing for an area without counts. Only between bursts
    pub(super) fn remove(&mut self, area: usize) {
        let Some(removed) = self.places.get_mut(area).and_then(Option::take) else { return };
        let length = removed.neurons * removed.spacing;
        self.counts.drain(removed.first..removed.first + length);
        for place in self.places.iter_mut().flatten().filter(|place| place.first > removed.first) {
            place.first -= length;
        }
    }

    /// Has the counts of an area say that none of its neurons ever fired
    pub(super) fn silence(&mut self, area: usize) {
        if let Some(place) = self.place(area) {
            self.counts[place.first..place.first + place.neurons * place.spacing].fill(0);
        }
    }

    /// How many fires in a row lead up to the coming burst. None for an area without counts
    pub(super) fn run(&self, area: usize, neuron: usize) -> Option<u32> {
        let place = self.place(area)?;
        Some(self.counts[place.first + place.turn * place.neurons + neuron])
    }

    /// Takes in a burst. `fired_of` gives who fired in an area, one bit per neuron, 32 neurons to a word
    pub(super) fn record<'a>(&mut self, fired_of: impl Fn(usize, usize) -> &'a [u32]) {
        let counts = &mut self.counts;
        for (area, place) in self.places.iter_mut().enumerate() {
            let Some(place) = place else { continue };
            let block = &mut counts[place.first + place.turn * place.neurons..][..place.neurons];
            let fired = fired_of(area, place.neurons);
            let count = |(counts, fired): (&mut [u32], &u32)| {
                for (neuron, count) in counts.iter_mut().enumerate() {
                    // The most fires a limit can ask for fits in 32 bits, so a count that stays at the highest number does no harm
                    *count = if fired >> neuron & 1 == 1 { count.saturating_add(1) } else { 0 };
                }
            };
            if fired.len() <= MIN_GROUPS_PER_TASK {
                block.chunks_mut(NEURONS_PER_GROUP).zip(fired).for_each(count);
            } else {
                let tasks = block.par_chunks_mut(NEURONS_PER_GROUP * MIN_GROUPS_PER_TASK).zip(fired.par_chunks(MIN_GROUPS_PER_TASK));
                tasks.for_each(|(block, fired)| block.chunks_mut(NEURONS_PER_GROUP).zip(fired).for_each(count));
            }
            place.turn = (place.turn + 1) % place.spacing;
        }
    }

    pub(super) fn bytes_held(&self) -> usize {
        self.counts.len() * core::mem::size_of::<u32>()
    }
}

/// How many fires in a row, `spacing` bursts apart, end with the burst `bursts_ago` before the newest, as far back as the train reaches
fn run_in_train(train: SpikeTrain<'_>, bursts_ago: usize, spacing: usize) -> u32 {
    let reach = train.bursts() as usize;
    (bursts_ago..reach).step_by(spacing).take_while(|&ago| train.fired_ago(ago as u32)).count() as u32
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Against the definition, for one neuron of each area: the fires at 1, 2, 3... spacings before the coming burst, up to a gap
    #[test]
    fn a_run_is_what_a_train_without_end_would_tell() {
        // Neuron 33 is in the second word. Bursts with gaps, and some fires that fit no spacing
        let fires = |burst: usize, neuron: usize| (burst * 7 + neuron * 3) % 11 != 0 && burst % (17 + neuron) != 5;
        let mut runs = FireRuns::default();
        let silent = |_| SpikeTrain::new(&[]);
        for spacing in 1..=4 {
            runs.keep(spacing, 34, spacing, silent);
        }
        for burst in 0..200 {
            for spacing in 1..=4 {
                for neuron in [0, 1, 31, 32, 33] {
                    let expected = (1..).take_while(|run| burst >= run * spacing && fires(burst - run * spacing, neuron)).count() as u32;
                    assert_eq!(runs.run(spacing, neuron), Some(expected), "burst {burst}, spacing {spacing}, neuron {neuron}");
                }
            }
            let words: Vec<u32> = (0..2).map(|word| (0..32).fold(0, |bits, bit| bits | u32::from(fires(burst, word * 32 + bit)) << bit)).collect();
            runs.record(|_, neurons| &words[..neurons.div_ceil(32)]);
        }
        assert_eq!(runs.run(0, 0), None, "an area without counts");
    }

    /// Counts that start later go on from what the train knows, and removing an area leaves the counts of the others
    #[test]
    fn counts_start_from_the_train_and_survive_the_removal_of_others() {
        // Fired 0, 1, 2 and 4 bursts ago
        let words = [0b10111];
        let mut runs = FireRuns::default();
        runs.keep(0, 5, 3, |_| SpikeTrain::new(&[]));
        runs.keep(2, 2, 1, |_| SpikeTrain::new(&words));
        runs.keep(1, 2, 2, |_| SpikeTrain::new(&words));
        assert_eq!((runs.run(2, 1), runs.run(1, 1)), (Some(3), Some(1)), "0, 1 and 2 ago, and 1 ago without 3");
        runs.remove(0);
        assert_eq!((runs.run(0, 1), runs.run(2, 1), runs.run(1, 1)), (None, Some(3), Some(1)));
        assert_eq!(runs.bytes_held(), (2 + 4) * 4);
        runs.record(|_, _| &[0b11]);
        assert_eq!((runs.run(2, 1), runs.run(1, 1)), (Some(4), Some(3)), "0, 2 and 4 before the coming burst's spacing");
        runs.silence(2);
        assert_eq!((runs.run(2, 1), runs.run(1, 1)), (Some(0), Some(3)));
        runs.keep(1, 2, 0, |_| SpikeTrain::new(&[]));
        assert_eq!(runs.spacing(1), 0);
    }
}
