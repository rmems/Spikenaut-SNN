// SPDX-License-Identifier: MIT OR Apache-2.0
//! Standalone, CPU-only replay of the supervisor_parity_v1 sampling contract.
//! The Python comparator checks the pinned fixture and bank independently.

const WIDTH: usize = 16;
const INPUTS: &str = include_str!("fixtures/neural_traces/inputs.mem");
const WEIGHTS: &str = include_str!("../dataset/merged_v2/parameters_weights.mem");
const THRESHOLDS: &str = include_str!("../dataset/merged_v2/parameters.mem");
const LEAKS: &str = include_str!("../dataset/merged_v2/parameters_decay.mem");

fn words<const N: usize>(image: &str) -> [i16; N] {
    image
        .lines()
        .filter(|line| !line.starts_with("//"))
        .map(|word| u16::from_str_radix(word, 16).expect("hex word") as i16)
        .collect::<Vec<_>>()
        .try_into()
        .expect("wrong image length")
}

fn advance(membrane: i16, fired: bool, leak: i16, weight: i16, threshold: i16) -> (i16, bool) {
    if fired {
        return (0, false);
    }
    let rested = if membrane < 0 {
        (membrane + leak).min(0)
    } else {
        (membrane - leak).max(0)
    };
    let potential = rested.saturating_add(weight);
    (potential, potential >= threshold)
}

fn main() {
    let frames = words::<256>(INPUTS);
    let weights = words::<256>(WEIGHTS);
    let thresholds = words::<WIDTH>(THRESHOLDS);
    let leaks = words::<WIDTH>(LEAKS);
    assert!(
        leaks.iter().all(|&leak| leak > 0),
        "expected positive leak words"
    );
    let mut potentials = [0; WIDTH];
    let mut spikes = 0_u16;
    let mut tick = 0;
    println!(r#"{{"fixture":"supervisor_parity_v1","ticks_per_frame":7,"steps":["#);
    for (step, frame) in frames.as_chunks::<WIDTH>().0.iter().enumerate() {
        // Three idle ticks before first consumption, six between responses
        // and the next frame. Quiet frames consume one extra leak-only tick.
        let idle = if step == 0 { 3 } else { 6 };
        let events = (0..WIDTH).filter(|&i| frame[i] != 0).map(Some);
        let quiet = usize::from(frame.iter().all(|&word| word == 0));
        for lane in std::iter::repeat_n(None, idle + quiet).chain(events) {
            tick += 1;
            for n in 0..WIDTH {
                let bit = 1 << n;
                let weight = lane.map_or(0, |i| weights[n * WIDTH + i]);
                let (potential, fired) = advance(
                    potentials[n],
                    spikes & bit != 0,
                    leaks[n],
                    weight,
                    thresholds[n],
                );
                potentials[n] = potential;
                spikes = (spikes & !bit) | if fired { bit } else { 0 };
            }
        }
        let separator = if step == 0 { "" } else { "," };
        println!(
            r#"{separator}{{"step":{step},"consumed_tick":{tick},"lanes_raw":{frame:?},"spike_word":{spikes},"potentials":{potentials:?}}}"#
        );
    }
    println!("]}}");
}

#[test]
fn boundary_ticks() {
    assert_eq!(advance(2, false, 3, 10, 10), (10, true));
    assert_eq!(advance(-2, false, 3, 9, 10), (9, false));
    assert_eq!(advance(10, true, 3, 20, 10), (0, false));
    assert_eq!(advance(10, false, 3, i16::MAX, 10), (i16::MAX, true));
    assert_eq!(advance(-10, false, 3, i16::MIN, 10), (i16::MIN, false));
}
