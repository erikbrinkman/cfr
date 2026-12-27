//! Tree-free external-sampling MCCFR over a game expressed as a state machine.
//!
//! [`Game`] describes a game as a transition function the solver walks on demand. Nothing is
//! stored per node; regret lives in a per-infoset table, so games whose trees are astronomically
//! large (but whose reachable infoset count is modest) are still solvable -- this is how poker-scale
//! games are handled. Small games can instead be built into a full [`GameTree`] with
//! [`GameTree::from_game`] and solved exactly.

use crate::splitmix::{SplitmixHasher, mix, splitmix};
use crate::{Game, Moves, NodeType, Outcomes, PlayerNum, RegretParams, SolveError};
use dashmap::DashMap;
use rayon::iter::{IntoParallelIterator, ParallelIterator};
use std::hash::{BuildHasherDefault, Hash};

/// Hash `value` to a `u64` with the cheap splitmix hasher, for deriving sampling contexts.
fn hash_of<H: Hash>(value: &H) -> u64 {
    mix(0, value)
}

/// Deterministic sampling key for an iteration and context, so chance and the opponent resolve
/// consistently across the traverser's explored actions.
fn sample_key(iter: u64, context: u64, salt: u64) -> u64 {
    splitmix(splitmix(iter.wrapping_mul(0x100_0001).wrapping_add(salt)) ^ context)
}

/// Pick an index from non-negative weights, given a uniform `r`.
fn pick(weights: &[f64], r: u64) -> usize {
    let total: f64 = weights.iter().sum();
    // r, u64::MAX: mapping a random u64 to [0, 1) for inverse-CDF sampling
    #[allow(clippy::cast_precision_loss)]
    let mut x = (r as f64 / u64::MAX as f64) * total;
    for (i, &w) in weights.iter().enumerate() {
        x -= w;
        if x < 0.0 {
            return i;
        }
    }
    weights.len() - 1
}

/// One action's accumulators within an infoset.
#[derive(Debug, Clone, Default)]
struct Stats {
    regret: f64,
    strat_sum: f64,
    // the iteration before which this action, if pruned (negative regret), may have its subtree
    // skipped; 0 means "don't skip" (positive, zero, or never pruned)
    skip_until: u64,
}

/// One infoset's per-action accumulators.
///
/// A single boxed slice (never resized after creation), so the `(regret, strat_sum, skip_until)` an
/// update touches together are contiguous and each infoset costs one allocation. `base_log_pos` and
/// `base_log_neg` record the global cumulative log-discounts at this infoset's last visit, so a later
/// visit can catch its cumulative regret up for the iterations it was never reached (see
/// [`commit_update`]).
#[derive(Debug, Clone)]
struct Entry {
    stats: Box<[Stats]>,
    base_log_pos: f64,
    base_log_neg: f64,
    pending_visits: f64, // whole visits not yet in `strat_sum`, exact in any order of addition
    pending_weight: f64, // average-strategy weight of each pending visit
}

impl Entry {
    fn new(actions: usize) -> Self {
        Entry {
            stats: vec![Stats::default(); actions].into_boxed_slice(),
            base_log_pos: 0.0,
            base_log_neg: 0.0,
            pending_visits: 0.0,
            pending_weight: 0.0,
        }
    }

    /// Count `visits` of `weight` each toward the average of `strat`, the current strategy.
    fn record_visits(&mut self, strat: &[f64], visits: f64, weight: f64) {
        // weights never decrease, so a larger one starts a new iteration
        if weight > self.pending_weight {
            self.flush_visits(strat);
            self.pending_weight = weight;
        }
        self.pending_visits += visits;
    }

    /// Fold the pending visits into the average, before `strat`, the current strategy, changes.
    fn flush_visits(&mut self, strat: &[f64]) {
        let weight = self.pending_visits * self.pending_weight;
        for (stat, prob) in self.stats.iter_mut().zip(strat) {
            stat.strat_sum += prob * weight;
        }
        self.pending_visits = 0.0;
    }

    /// The average strategy over this infoset's actions, including pending visits.
    fn average(&self, params: &RegretParams) -> Vec<f64> {
        let weight = self.pending_visits * self.pending_weight;
        let strat_sums: Vec<f64> = matched_strategy(&self.stats, params)
            .iter()
            .zip(&self.stats)
            .map(|(prob, stat)| stat.strat_sum + prob * weight)
            .collect();
        let sum: f64 = strat_sums.iter().sum();
        if sum > 0.0 {
            strat_sums.iter().map(|value| value / sum).collect()
        } else {
            // len: number of actions, far below 2^53
            #[allow(clippy::cast_precision_loss)]
            let uniform = 1.0 / self.stats.len() as f64;
            vec![uniform; self.stats.len()]
        }
    }
}

/// The regret-matched strategy over an infoset's actions.
///
/// Honors `params.no_positive` when no action has positive regret. Mirrors the materialized solver's
/// matcher, in f64 -- except that a finite nonzero `no_positive` softmaxes the stored regrets before
/// their pending lazy discount is applied, and softmax isn't scale-invariant, so it can then diverge
/// from the eager matcher at long-unvisited infosets. No preset sets a finite nonzero `no_positive`.
fn matched_strategy(stats: &[Stats], params: &RegretParams) -> Vec<f64> {
    let count = stats.len();
    let norm: f64 = stats
        .iter()
        .map(|stat| stat.regret)
        .filter(|&value| value > 0.0)
        .sum();
    if norm > 0.0 {
        return stats
            .iter()
            .map(|stat| {
                if stat.regret > 0.0 {
                    stat.regret / norm
                } else {
                    0.0
                }
            })
            .collect();
    }
    // all regrets non-positive: fall back per the no-positive policy
    let no_positive = params.no_positive;
    if no_positive == 0.0 {
        // count: number of actions, far below 2^53
        #[allow(clippy::cast_precision_loss)]
        let uniform = 1.0 / count as f64;
        vec![uniform; count]
    } else if no_positive.is_infinite() {
        // +inf picks the highest-regret action, -inf the lowest
        let want_max = no_positive.is_sign_positive();
        let pick = (0..count)
            .max_by(|&left, &right| {
                let order = stats[left].regret.total_cmp(&stats[right].regret);
                if want_max { order } else { order.reverse() }
            })
            .unwrap_or(0);
        let mut strat = vec![0.0; count];
        strat[pick] = 1.0;
        strat
    } else {
        let max = stats
            .iter()
            .map(|stat| stat.regret)
            .fold(f64::NEG_INFINITY, f64::max);
        let weights: Vec<f64> = stats
            .iter()
            .map(|stat| ((stat.regret - max) * no_positive).exp())
            .collect();
        let total: f64 = weights.iter().sum();
        weights.iter().map(|&weight| weight / total).collect()
    }
}

/// Whether traverser action `i` may be skipped this iteration: it has zero regret-matched
/// probability and its negative regret can't have climbed back to zero yet (regret-based pruning).
fn is_pruned(strat: &[f64], skip_until: &[u64], i: usize, iter: u64) -> bool {
    strat[i] == 0.0 && iter < skip_until[i]
}

/// Apply one iteration's regret contributions to an infoset and discount it.
///
/// The infoset may have gone unvisited for many iterations (external sampling didn't reach it), so
/// first *catch up* every action's cumulative regret for those iterations: its sign is fixed across
/// the gap (discounting is sign-preserving), so scale by the positive- or negative-regret catch-up
/// factor accordingly. Then fold in this iteration's contributions (explored actions only) and apply
/// this iteration's discount to *every* action, so pruned actions are discounted rather than frozen.
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)] // horizon: floor of a non-negative ratio
fn commit_update(
    entry: &mut Entry,
    regret_delta: &[f64],
    explored: &[bool],
    discount: &Discount,
    iter: u64,
    swing: f64,
) {
    let pos_catch = (discount.cum_log_pos - entry.base_log_pos).exp();
    let neg_catch = (discount.cum_log_neg - entry.base_log_neg).exp();
    for stat in &mut *entry.stats {
        if stat.regret > 0.0 {
            stat.regret *= pos_catch;
        } else if stat.regret < 0.0 {
            stat.regret *= neg_catch;
        }
    }
    for (i, stat) in entry.stats.iter_mut().enumerate() {
        if explored[i] {
            stat.regret += regret_delta[i];
        }
        stat.regret *= if stat.regret > 0.0 {
            discount.pos
        } else if stat.regret < 0.0 {
            discount.neg
        } else {
            1.0
        };
        // only re-arm the skip horizon for actions actually explored this iteration; refreshing it for
        // a pruned action every visit would push its horizon out forever and never re-explore it. A
        // still-negative explored action can be skipped until its regret could plausibly reach zero
        // again, which takes at least |regret| / swing iterations (regret moves by at most `swing`).
        if explored[i] {
            stat.skip_until = if stat.regret < 0.0 && swing > 0.0 {
                iter + (stat.regret.abs() / swing) as u64
            } else {
                0
            };
        }
    }
    // this infoset is now caught up through the current iteration's discount
    entry.base_log_pos = discount.cum_log_pos + discount.log_pos_step;
    entry.base_log_neg = discount.cum_log_neg + discount.log_neg_step;
}

/// One iteration's deferred-discount context, shared across both traversers of that iteration.
///
/// `cum_log_pos`/`cum_log_neg` are the running sums of `ln(discount)` over the iterations strictly
/// before this one; `log_pos_step`/`log_neg_step` are this iteration's contributions to them.
#[derive(Clone, Copy)]
struct Discount {
    cum_log_pos: f64,
    cum_log_neg: f64,
    pos: f64,          // this iteration's positive-regret discount factor
    neg: f64,          // this iteration's negative-regret discount factor
    log_pos_step: f64, // ln(pos)
    log_neg_step: f64, // ln(neg)
    strat_weight: f64, // this iteration's average-strategy weight tᵞ
}

/// The deferred-discount context for iteration `iter`, given the running cumulative log-discounts.
#[allow(clippy::cast_precision_loss)] // iter only loses precision past 2^53 iterations
fn iteration_discount(
    params: &RegretParams,
    iter: u64,
    cum_log_pos: f64,
    cum_log_neg: f64,
) -> Discount {
    let (pos, neg, _) = params.iteration_factors(iter);
    Discount {
        cum_log_pos,
        cum_log_neg,
        pos,
        neg,
        log_pos_step: pos.ln(),
        log_neg_step: neg.ln(),
        // discounting the average by `(t/(t+1))^γ` each iteration equals weighting iteration t by t^γ
        strat_weight: (iter as f64).powf(params.strat),
    }
}

/// One player's regret table, keyed by infoset.
///
/// `DashMap` is internally sharded with a lock per shard, so the forked traversal updates infosets
/// directly and concurrently, with no separate merge phase or delta buffer. Regret writes are
/// disjoint by perfect recall; forks can share an opponent infoset, but only add whole visit counts
/// to it. The fixed-seed [`SplitmixHasher`] keeps placement reproducible and is far cheaper than a
/// cryptographic hash on the already-avalanched infoset-key digests.
type Table<I> = DashMap<I, Entry, BuildHasherDefault<SplitmixHasher>>;

/// An external-sampling MCCFR solver over a [`Game`], with DCFR discounting and regret-based pruning.
pub struct LazySolver<G: Game> {
    table: [Table<G::Infoset>; 2],
    iter: u64,
    params: RegretParams,
    cum_log_pos: f64, // running sum of ln(positive-regret discount) over completed iterations
    cum_log_neg: f64, // running sum of ln(negative-regret discount) over completed iterations
    swing: f64,       // per-iteration regret bound for pruning, or 0 when pruning is disarmed
}

// manual impl: the regret tables can't be `Debug` without `Infoset: Eq + Hash + Debug`, so summarize
// them by infoset count instead of printing their contents
impl<G: Game> std::fmt::Debug for LazySolver<G>
where
    G::Infoset: Eq + Hash,
{
    fn fmt(&self, fmt: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        fmt.debug_struct("LazySolver")
            .field("iter", &self.iter)
            .field("params", &self.params)
            .field("swing", &self.swing)
            .field("infosets", &self.infosets())
            .finish_non_exhaustive()
    }
}

impl<G: Game> LazySolver<G>
where
    G::Infoset: Eq + Hash,
{
    /// Create an empty solver for a game whose player-one payoffs lie in `[min_payoff, max_payoff]`.
    ///
    /// No regret is accumulated yet, and it uses [discounted CFR][RegretParams::dcfr]. The payoff
    /// range bounds the per-iteration regret swing that regret-based pruning depends on.
    #[must_use]
    pub fn new(min_payoff: f64, max_payoff: f64) -> Self {
        Self::with_params(RegretParams::dcfr(), min_payoff, max_payoff)
    }

    /// Create an empty solver with explicit regret/strategy parameters.
    ///
    /// For example, [`RegretParams::vanilla`] gives undiscounted CFR. See [`new`][Self::new] for the
    /// payoff range.
    #[must_use]
    pub fn with_params(params: RegretParams, min_payoff: f64, max_payoff: f64) -> Self {
        LazySolver {
            table: [Table::default(), Table::default()],
            iter: 0,
            // pruning has no convergence proof under sampling. it is armed only when β < 1, which keeps
            // negative regret, and so the skips, growing sub-linearly; a zero swing disarms it
            swing: if params.neg_regret < 1.0 {
                max_payoff - min_payoff
            } else {
                0.0
            },
            params,
            cum_log_pos: 0.0,
            cum_log_neg: 0.0,
        }
    }

    /// The number of infosets each player has accumulated regret for.
    #[must_use]
    pub fn infosets(&self) -> usize {
        let [one, two] = &self.table;
        one.len() + two.len()
    }

    /// An estimate of `player`'s average regret.
    ///
    /// This is the sum over its infosets of `2·max(0, max regret)/T` -- the same per-infoset bound the
    /// materialized [`crate::GameTree`] reports. Since the cumulative regret here is a Monte-Carlo
    /// estimate, treat it as an empirical convergence readout rather than a guaranteed bound.
    /// Exploitability is at most the sum over both players.
    #[must_use]
    pub fn player_regret_bound(&self, player: PlayerNum) -> f64 {
        if self.iter == 0 {
            return f64::INFINITY;
        }
        self.table[player.index()]
            .iter()
            .map(|entry| {
                // iter: iteration count, only loses precision past 2^53 iterations
                #[allow(clippy::cast_precision_loss)]
                let iters = self.iter as f64;
                let entry = entry.value();
                // infosets are discounted lazily, so catch each up to the current iteration before
                // reading its regret (positive regret is all that survives the max with 0)
                let pos_catch = (self.cum_log_pos - entry.base_log_pos).exp();
                let max_regret = entry
                    .stats
                    .iter()
                    .map(|stat| if stat.regret > 0.0 { stat.regret * pos_catch } else { stat.regret })
                    .fold(0.0, f64::max);
                2.0 * max_regret / iters
            })
            .sum()
    }

    /// Run `iters` MCCFR iterations from `root`, each updating both players.
    ///
    /// A fork cut of 0 makes the fused traversal fully serial.
    pub fn run(&mut self, root: &G, iters: u64)
    where
        G: Clone + Sync,
        G::Infoset: Send + Sync,
        G::ChanceInfoset: Hash,
        G::Player: Sync,
    {
        for _ in 0..iters {
            self.iter += 1;
            let discount = iteration_discount(&self.params, self.iter, self.cum_log_pos, self.cum_log_neg);
            for traverser in 0..2 {
                Traversal {
                    table: &self.table,
                    traverser,
                    cut: 0,
                    iter: self.iter,
                    params: &self.params,
                    discount,
                    swing: self.swing,
                }
                .run(root.clone(), 0, 0);
            }
            self.cum_log_pos += discount.log_pos_step;
            self.cum_log_neg += discount.log_neg_step;
        }
    }

    /// Run `iters` iterations, forking the traverser's action subtrees while shallower than `cut`.
    ///
    /// With no materialized tree we can't precompute subtree sizes, so the parallelism cut is by
    /// depth. The result is identical to [`run`][Self::run]'s for any thread count. `num_threads` of
    /// zero uses all available cores.
    ///
    /// # Errors
    /// If the thread pool fails to build.
    pub fn run_parallel(
        &mut self,
        root: &G,
        iters: u64,
        num_threads: usize,
        cut: u32,
    ) -> Result<(), SolveError>
    where
        G: Clone + Sync,
        G::Infoset: Send + Sync,
        G::ChanceInfoset: Hash,
        G::Player: Sync,
    {
        let mut builder = rayon::ThreadPoolBuilder::new();
        if num_threads > 0 {
            builder = builder.num_threads(num_threads);
        }
        let pool = builder.build()?;
        let params = self.params;
        let swing = self.swing;
        pool.install(|| {
            for _ in 0..iters {
                self.iter += 1;
                let discount =
                    iteration_discount(&params, self.iter, self.cum_log_pos, self.cum_log_neg);
                for traverser in 0..2 {
                    Traversal {
                        table: &self.table,
                        traverser,
                        cut,
                        iter: self.iter,
                        params: &params,
                        discount,
                        swing,
                    }
                    .run(root.clone(), 0, 0);
                }
                self.cum_log_pos += discount.log_pos_step;
                self.cum_log_neg += discount.log_neg_step;
            }
        });
        Ok(())
    }

    /// The average strategy at an infoset, if it has been visited.
    #[must_use]
    pub fn average(&self, player: PlayerNum, info: &G::Infoset) -> Option<Vec<f64>> {
        self.table[player.index()]
            .get(info)
            .map(|entry| entry.average(&self.params))
    }

    /// Monte-Carlo estimate of player one's value under the current average strategies.
    #[must_use]
    pub fn estimate_value(&self, root: &G, samples: u64) -> f64
    where
        G: Clone,
    {
        let mut total = 0.0;
        for seed in 0..samples {
            total += self.playout(root, splitmix(seed.wrapping_add(0xabcd)));
        }
        // samples: number of playouts
        #[allow(clippy::cast_precision_loss)]
        let samples = samples as f64;
        total / samples
    }

    fn playout(&self, root: &G, mut rng: u64) -> f64
    where
        G: Clone,
    {
        let mut state = root.clone();
        loop {
            match state.into_node() {
                NodeType::Terminal(payoff) => return payoff,
                NodeType::Chance(_info, outcomes) => {
                    let weights: Vec<f64> = outcomes.iter().map(|(prob, _)| prob).collect();
                    rng = splitmix(rng);
                    state = outcomes.get(pick(&weights, rng)).1;
                }
                NodeType::Player(num, info, moves) => {
                    let count = moves.len();
                    let strat = self.average(num, &info).unwrap_or_else(|| {
                        // len: number of actions, far below 2^53
                        #[allow(clippy::cast_precision_loss)]
                        let uniform = 1.0 / count as f64;
                        vec![uniform; count]
                    });
                    rng = splitmix(rng);
                    state = moves.apply(pick(&strat, rng));
                }
            }
        }
    }
}

/// Read-only regret-matched strategy and per-action skip horizons, matching on zero regret for an
/// absent infoset.
fn strategy_and_skip<G: Game>(
    table: &[Table<G::Infoset>; 2],
    player: usize,
    info: &G::Infoset,
    count: usize,
    params: &RegretParams,
) -> (Vec<f64>, Vec<u64>)
where
    G::Infoset: Eq + Hash,
{
    table[player].get(info).map_or_else(
        || {
            (
                matched_strategy(&vec![Stats::default(); count], params),
                vec![0; count],
            )
        },
        |entry| {
            let skip_until = entry.stats.iter().map(|stat| stat.skip_until).collect();
            (matched_strategy(&entry.stats, params), skip_until)
        },
    )
}

/// Mix an action/outcome index into the running path hash, so each node has a distinct context for
/// sampling uncorrelated chance outcomes (a correlated chance node keys on its own infoset instead).
fn descend(path: u64, index: usize) -> u64 {
    splitmix(path ^ (index as u64).wrapping_add(1))
}

/// The invariant context of one external-sampling traversal: everything that does not change as the
/// recursion descends, passed by shared reference so each recursive call takes only the varying
/// arguments.
struct Traversal<'a, G: Game> {
    table: &'a [Table<G::Infoset>; 2],
    traverser: usize,
    cut: u32, // fork the traverser's action subtrees while shallower than this
    iter: u64,
    params: &'a RegretParams,
    discount: Discount, // this iteration's deferred-discount context
    swing: f64,
}

impl<G> Traversal<'_, G>
where
    G: Game + Sync,
    G::Infoset: Eq + Hash + Send + Sync,
    G::ChanceInfoset: Hash,
    G::Player: Sync,
{
    /// Sample an outcome of a chance node reached along `path`.
    fn sample_chance(
        &self,
        info: Option<&G::ChanceInfoset>,
        outcomes: &G::Chance,
        path: u64,
    ) -> usize {
        let weights: Vec<f64> = outcomes.iter().map(|(prob, _)| prob).collect();
        // a correlated chance node samples by its infoset (so nodes sharing it agree); an
        // uncorrelated one (`None`) samples by its unique path
        let context = info.map_or(path, hash_of);
        pick(&weights, sample_key(self.iter, context, 1))
    }

    /// Sample the opponent's action at `info`, counting `visits` toward their average strategy.
    fn sample_opponent(&self, player: usize, info: G::Infoset, count: usize, visits: f64) -> usize {
        let key = sample_key(self.iter, hash_of(&info), 2);
        let mut entry = self.table[player]
            .entry(info)
            .or_insert_with(|| Entry::new(count));
        let strat = matched_strategy(&entry.stats, self.params);
        // the average must weight a strategy by the opponent's own reach alone. Expected visits are
        // that times a constant: the traverser's actions are all explored or, where pruned, sampled
        // at a rate that `visits` makes up for
        entry.record_visits(&strat, visits, self.discount.strat_weight);
        pick(&strat, key)
    }

    /// Walk one sampled path from `state`, a pruned action's child, only recording opponent visits.
    fn visit_pruned(&self, mut state: G, mut path: u64) {
        let mut visits = 1.0;
        loop {
            let choice;
            (state, choice) = match state.into_node() {
                NodeType::Terminal(_) => return,
                NodeType::Chance(info, outcomes) => {
                    let choice = self.sample_chance(info.as_ref(), &outcomes, path);
                    (outcomes.get(choice).1, choice)
                }
                NodeType::Player(num, info, moves) => {
                    let player = num.index();
                    let count = moves.len();
                    let choice = if player == self.traverser {
                        // count: number of actions, far below 2^53; the remainder is below it
                        #[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
                        {
                            visits *= count as f64;
                            (sample_key(self.iter, path, 3) % count as u64) as usize
                        }
                    } else {
                        self.sample_opponent(player, info, count, visits)
                    };
                    (moves.apply(choice), choice)
                }
            };
            path = descend(path, choice);
        }
    }

    /// Fused external-sampling traversal from `state`.
    ///
    /// The traverser explores every non-pruned action (forking those subtrees while `depth < cut`),
    /// chance and the opponent are sampled, and each visited infoset is updated *in place* -- no delta
    /// buffer, no merge phase. Pruned actions only record opponent visits. Returns the traverser's
    /// expected payoff.
    fn run(&self, state: G, depth: u32, path: u64) -> f64 {
        match state.into_node() {
            NodeType::Terminal(payoff) => {
                if self.traverser == 0 {
                    payoff
                } else {
                    -payoff
                }
            }
            NodeType::Chance(info, outcomes) => {
                let choice = self.sample_chance(info.as_ref(), &outcomes, path);
                self.run(outcomes.get(choice).1, depth, descend(path, choice))
            }
            NodeType::Player(num, info, moves) => {
                let player = num.index();
                let count = moves.len();

                if player != self.traverser {
                    let choice = self.sample_opponent(player, info, count, 1.0);
                    return self.run(moves.apply(choice), depth, descend(path, choice));
                }
                let (strat, skip_until) =
                    strategy_and_skip::<G>(self.table, player, &info, count, self.params);

                // the traverser explores every non-pruned action; depth counts forks taken, so cut is
                // in traverser decisions, independent of the chance/opponent levels between them
                let explored: Vec<bool> = (0..count)
                    .map(|i| !is_pruned(&strat, &skip_until, i, self.iter))
                    .collect();
                let explore = |i: usize| -> f64 {
                    if explored[i] {
                        self.run(moves.apply(i), depth + 1, descend(path, i))
                    } else {
                        self.visit_pruned(moves.apply(i), descend(path, i));
                        // strat[i] == 0, so node_util is unaffected
                        0.0
                    }
                };
                let util: Vec<f64> = if depth < self.cut {
                    (0..count).into_par_iter().map(explore).collect()
                } else {
                    (0..count).map(explore).collect()
                };
                let node_util: f64 = (0..count).map(|i| strat[i] * util[i]).sum();

                // fused update: write this infoset's regret directly into the table
                let regret_delta: Vec<f64> = (0..count).map(|i| util[i] - node_util).collect();
                let mut entry = self.table[player]
                    .entry(info)
                    .or_insert_with(|| Entry::new(count));
                entry.flush_visits(&strat);
                commit_update(
                    entry.value_mut(),
                    &regret_delta,
                    &explored,
                    &self.discount,
                    self.iter,
                    self.swing,
                );
                node_util
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::LazySolver;
    use crate::{
        Game, GameTree, Moves, NodeType, Outcomes, PlayerNum, RegretParams, SolveMethod, SolveParams,
    };
    use std::convert::Infallible;

    /// Matching pennies: player one picks a side, player two picks blind; match -> player one wins.
    /// The unique equilibrium is 50/50 for both, value 0.
    #[derive(Debug, Clone)]
    enum Pennies {
        Start,
        Mid(bool),
        End(bool, bool),
    }

    impl Game for Pennies {
        type Action = bool;
        type Infoset = u8;
        type ChanceInfoset = Infallible;
        type Chance = Infallible;
        type Player = Pennies;

        fn into_node(self) -> NodeType<Self> {
            match self {
                // a constant infoset per player hides the opponent's hidden choice
                Pennies::Start => NodeType::Player(PlayerNum::One, 0, Pennies::Start),
                Pennies::Mid(first) => NodeType::Player(PlayerNum::Two, 1, Pennies::Mid(first)),
                Pennies::End(a, b) => NodeType::Terminal(if a == b { 1.0 } else { -1.0 }),
            }
        }
    }

    impl Moves<Pennies> for Pennies {
        fn len(&self) -> usize {
            2
        }
        fn action(&self, index: usize) -> bool {
            index == 0
        }
        fn apply(&self, index: usize) -> Pennies {
            let action = index == 0;
            match self {
                Pennies::Start => Pennies::Mid(action),
                Pennies::Mid(first) => Pennies::End(*first, action),
                Pennies::End(..) => unreachable!(),
            }
        }
    }

    #[test]
    fn matching_pennies_is_balanced() {
        let mut solver = LazySolver::new(-1.0, 1.0);
        solver.run(&Pennies::Start, 200_000);
        let value = solver.estimate_value(&Pennies::Start, 200_000);
        assert!(value.abs() < 0.05, "value not ~0: {value}");
        let one = solver.average(PlayerNum::One, &0).unwrap();
        let two = solver.average(PlayerNum::Two, &1).unwrap();
        assert!((one[0] - 0.5).abs() < 0.1, "player one not ~50/50: {one:?}");
        assert!((two[0] - 0.5).abs() < 0.1, "player two not ~50/50: {two:?}");
    }

    #[test]
    fn materialized_pennies_matches() {
        // The same Game, materialized and solved with exact full-tree CFR, must reach the same
        // 50/50 equilibrium the tree-free LazySolver finds -- this cross-checks both the adapter and
        // the LazySolver against an independent, non-sampled solver.
        let game = GameTree::from_game(Pennies::Start).unwrap();
        let (strats, bound) = game
            .solve(SolveMethod::Full, 50_000, 0.0, 1, SolveParams::default())
            .unwrap();
        for player in [PlayerNum::One, PlayerNum::Two] {
            assert!(
                bound.player_regret_bound(player) < 0.02,
                "player {player:?} not converged"
            );
        }
        let [one, two] = strats.as_named();
        for named in [one, two] {
            for (_info, actions) in named {
                for (_action, prob) in actions {
                    assert!((prob - 0.5).abs() < 0.05, "not ~50/50: {prob}");
                }
            }
        }
    }

    #[test]
    fn reports_low_regret_bound() {
        // DCFR (the default) should drive the empirical regret readout toward zero, and the bound is
        // huge before any iterations run.
        let mut solver: LazySolver<Pennies> = LazySolver::new(-1.0, 1.0);
        assert!(solver.player_regret_bound(PlayerNum::One).is_infinite());
        solver.run(&Pennies::Start, 50_000);
        let total =
            solver.player_regret_bound(PlayerNum::One) + solver.player_regret_bound(PlayerNum::Two);
        assert!(total < 0.05, "regret bound not small: {total}");
    }

    #[test]
    fn vanilla_params_also_converge() {
        let mut solver = LazySolver::with_params(RegretParams::vanilla(), -1.0, 1.0);
        solver.run(&Pennies::Start, 200_000);
        let value = solver.estimate_value(&Pennies::Start, 200_000);
        assert!(value.abs() < 0.05, "value not ~0 under vanilla: {value}");
    }

    #[test]
    fn pruning_converges_on_pennies() {
        // dcfr_prune lets negative regret persist, giving long skip horizons -- the regime where
        // regret-based pruning is most active. It must still converge to the equilibrium.
        let mut solver = LazySolver::with_params(RegretParams::dcfr_prune(), -1.0, 1.0);
        solver.run(&Pennies::Start, 200_000);
        let value = solver.estimate_value(&Pennies::Start, 200_000);
        assert!(value.abs() < 0.05, "value not ~0 with pruning: {value}");
        let one = solver.average(PlayerNum::One, &0).unwrap();
        assert!(
            (one[0] - 0.5).abs() < 0.1,
            "player one not ~50/50 with pruning: {one:?}"
        );
    }

    /// A game gated by a lopsided chance node: 90% reaches the "common" copy of a biased 2x2 matrix
    /// game, 10% the "rare" copy (distinct infosets). Both copies share the equilibrium where each
    /// player plays their first action with probability 0.4. The rare infosets are visited a tenth as
    /// often, exercising the deferred-discount catch-up path; the test guards that they still
    /// converge, cross-checked against the exact full-tree solver.
    #[derive(Debug, Clone)]
    enum Gate {
        Root,
        One(bool),       // rare?
        Two(bool, bool), // rare?, player one's (hidden) action
        Done(f64),
    }

    struct GateChance;

    impl Outcomes<Gate> for GateChance {
        fn len(&self) -> usize {
            2
        }
        fn get(&self, index: usize) -> (f64, Gate) {
            if index == 0 {
                (0.9, Gate::One(false))
            } else {
                (0.1, Gate::One(true))
            }
        }
    }

    impl Game for Gate {
        type Action = bool;
        type Infoset = &'static str;
        type ChanceInfoset = Infallible;
        type Chance = GateChance;
        type Player = Gate;

        fn into_node(self) -> NodeType<Self> {
            match self {
                Gate::Root => NodeType::Chance(None, GateChance),
                Gate::One(rare) => {
                    let info = if rare { "one_rare" } else { "one_common" };
                    NodeType::Player(PlayerNum::One, info, Gate::One(rare))
                }
                Gate::Two(rare, first) => {
                    // player two is blind to player one's action (same infoset for both)
                    let info = if rare { "two_rare" } else { "two_common" };
                    NodeType::Player(PlayerNum::Two, info, Gate::Two(rare, first))
                }
                Gate::Done(payoff) => NodeType::Terminal(payoff),
            }
        }
    }

    impl Moves<Gate> for Gate {
        fn len(&self) -> usize {
            2
        }
        fn action(&self, index: usize) -> bool {
            index == 0
        }
        fn apply(&self, index: usize) -> Gate {
            let choice = index == 0;
            match self {
                Gate::One(rare) => Gate::Two(*rare, choice),
                Gate::Two(_, first) => {
                    // player-one payoff of the 2x2 game with mixed equilibrium at p = 0.4
                    let payoff = match (*first, choice) {
                        (true, true) => 2.0,
                        (false, false) => 1.0,
                        _ => -1.0,
                    };
                    Gate::Done(payoff)
                }
                Gate::Root | Gate::Done(_) => unreachable!(),
            }
        }
    }

    #[test]
    fn rarely_visited_infoset_still_converges() {
        let mut solver = LazySolver::new(-1.0, 1.0);
        solver.run(&Gate::Root, 400_000);
        // both the frequently- and rarely-visited player-one infosets must reach p ~= 0.4
        for info in ["one_common", "one_rare"] {
            let strat = solver.average(PlayerNum::One, &info).unwrap();
            assert!(
                (strat[0] - 0.4).abs() < 0.1,
                "{info} did not converge to 0.4: {strat:?}"
            );
        }
        // and the exact full-tree solver agrees on the equilibrium, cross-checking the target
        let game = GameTree::from_game(Gate::Root).unwrap();
        let (strats, _) = game
            .solve(SolveMethod::Full, 50_000, 0.0, 1, SolveParams::default())
            .unwrap();
        let [one, _] = strats.as_named();
        for (info, actions) in one {
            for (action, prob) in actions {
                if *action {
                    assert!((prob - 0.4).abs() < 0.02, "{info} exact solve: {prob}");
                }
            }
        }
    }

    #[test]
    fn parallel_matches_serial() {
        let mut serial = LazySolver::new(-1.0, 1.0);
        serial.run(&Pennies::Start, 50_000);
        let mut parallel = LazySolver::new(-1.0, 1.0);
        parallel
            .run_parallel(&Pennies::Start, 50_000, 4, 2)
            .unwrap();
        // disjoint, deterministically-keyed deltas => bit-for-bit identical to serial
        for (player, info) in [(PlayerNum::One, 0u8), (PlayerNum::Two, 1u8)] {
            assert_eq!(
                serial.average(player, &info),
                parallel.average(player, &info),
                "serial vs parallel diverged for {player:?}"
            );
        }
    }

    /// Player two may quit for 0 or enter, then player one picks between payoffs of 3 and -4. Player
    /// two stops entering at once, so player one's good reply is only ever a threat.
    #[derive(Debug, Clone, Copy)]
    enum Threat {
        Two,
        One,
        Done(f64),
    }

    impl Game for Threat {
        type Action = usize;
        type Infoset = u8;
        type ChanceInfoset = Infallible;
        type Chance = Infallible;
        type Player = Threat;

        fn into_node(self) -> NodeType<Self> {
            match self {
                Threat::Two => NodeType::Player(PlayerNum::Two, 0, self),
                Threat::One => NodeType::Player(PlayerNum::One, 1, self),
                Threat::Done(payoff) => NodeType::Terminal(payoff),
            }
        }
    }

    impl Moves<Threat> for Threat {
        fn len(&self) -> usize {
            2
        }
        fn action(&self, index: usize) -> usize {
            index
        }
        fn apply(&self, index: usize) -> Threat {
            match (self, index) {
                (Threat::Two, 0) => Threat::Done(0.0),
                (Threat::Two, _) => Threat::One,
                (Threat::One, 0) => Threat::Done(3.0),
                (Threat::One, _) => Threat::Done(-4.0),
                (Threat::Done(_), _) => unreachable!(),
            }
        }
    }

    // an infoset the opponent stops reaching still needs its later, better strategies averaged in
    #[test]
    fn average_ignores_opponent_reach() {
        let game = GameTree::from_game(Threat::Two).unwrap();
        let (strats, _) = game
            .solve(
                SolveMethod::External,
                10_000,
                0.0,
                1,
                SolveParams::default(),
            )
            .unwrap();
        let regret = strats.get_info().regret();
        assert!(regret < 0.01, "external regret {regret}");

        let mut solver = LazySolver::new(-4.0, 3.0);
        solver.run(&Threat::Two, 10_000);
        let named = |player, info| {
            let avg = solver.average(player, &info).unwrap();
            [(info, avg.into_iter().enumerate().collect::<Vec<_>>())]
        };
        let regret = game
            .from_named([named(PlayerNum::One, 1), named(PlayerNum::Two, 0)])
            .unwrap()
            .get_info()
            .regret();
        assert!(regret < 0.01, "lazy regret {regret}");
    }

    /// Player one picks any row, or a group and then a row in it, and player two replies blind.
    #[derive(Debug, Clone, Copy)]
    enum Grouped {
        Any,
        Group,
        Row(usize),   // group
        Reply(usize), // row
        Done(f64),
    }

    // player one's payoff for each row and reply; the first group holds three rows, the second two
    const GROUPED_PAYOFFS: [[f64; 5]; 5] = [
        [0.182, 0.498, 0.191, 0.531, -0.377],
        [-0.307, 0.453, 0.478, -0.499, 0.455],
        [-0.321, -0.124, 0.112, -0.252, 0.864],
        [-0.593, -0.6, -0.272, -0.244, -0.58],
        [-0.904, 0.055, -0.238, -0.339, 0.832],
    ];

    impl Game for Grouped {
        type Action = usize;
        type Infoset = &'static str;
        type ChanceInfoset = Infallible;
        type Chance = Infallible;
        type Player = Grouped;

        fn into_node(self) -> NodeType<Self> {
            match self {
                Grouped::Any => NodeType::Player(PlayerNum::One, "any", self),
                Grouped::Group => NodeType::Player(PlayerNum::One, "group", self),
                Grouped::Row(0) => NodeType::Player(PlayerNum::One, "first", self),
                Grouped::Row(_) => NodeType::Player(PlayerNum::One, "second", self),
                Grouped::Reply(_) => NodeType::Player(PlayerNum::Two, "reply", self),
                Grouped::Done(payoff) => NodeType::Terminal(payoff),
            }
        }
    }

    impl Moves<Grouped> for Grouped {
        fn len(&self) -> usize {
            match self {
                Grouped::Group | Grouped::Row(1) => 2,
                Grouped::Row(_) => 3,
                Grouped::Any | Grouped::Reply(_) => 5,
                Grouped::Done(_) => unreachable!(),
            }
        }
        fn action(&self, index: usize) -> usize {
            index
        }
        fn apply(&self, index: usize) -> Grouped {
            match *self {
                Grouped::Any => Grouped::Reply(index),
                Grouped::Group => Grouped::Row(index),
                Grouped::Row(group) => Grouped::Reply(3 * group + index),
                Grouped::Reply(row) => Grouped::Done(GROUPED_PAYOFFS[row][index]),
                Grouped::Done(_) => unreachable!(),
            }
        }
    }

    // player two's every strategy counts alike, however many of player one's actions are pruned
    #[test]
    fn average_ignores_pruning() {
        let mut solver = LazySolver::with_params(RegretParams::dcfr_prune(), -1.0, 1.0);
        solver.run(&Grouped::Any, 100_000);
        let named = |player, info| {
            let avg = solver.average(player, &info).unwrap();
            [(info, avg.into_iter().enumerate().collect::<Vec<_>>())]
        };
        let game = GameTree::from_game(Grouped::Any).unwrap();
        let regret = game
            .from_named([named(PlayerNum::One, "any"), named(PlayerNum::Two, "reply")])
            .unwrap()
            .get_info()
            .regret();
        assert!(regret < 0.005, "regret {regret}");
    }

    #[test]
    fn parallel_matches_serial_with_pruning() {
        let new_solver = || LazySolver::with_params(RegretParams::dcfr_prune(), -1.0, 1.0);
        let mut serial = new_solver();
        serial.run(&Grouped::Group, 20_000);
        let mut parallel = new_solver();
        parallel
            .run_parallel(&Grouped::Group, 20_000, 2, 2)
            .unwrap();
        for (player, info) in [
            (PlayerNum::One, "group"),
            (PlayerNum::One, "first"),
            (PlayerNum::One, "second"),
            (PlayerNum::Two, "reply"),
        ] {
            assert_eq!(
                serial.average(player, &info),
                parallel.average(player, &info),
                "{info}"
            );
        }
    }

    #[derive(Debug, Hash, PartialEq, Eq, Clone, Copy)]
    enum Action {
        Fold,
        Call,
        Raise,
    }

    /// Kuhn poker with `num_cards` cards: chance deals player one a card, then -- after player one
    /// acts -- player two a card from the rest. A player's infoset is `(held card, facing a raise)`.
    /// Its dominated actions accrue persistent negative regret, exercising pruning at a depth the
    /// 2-action games above can't reach.
    #[derive(Debug, Clone, Copy)]
    enum Kuhn {
        DealOne(usize),              // num_cards
        OneFirst(usize, usize),      // num_cards, one_card
        DealTwo(usize, usize, bool), // num_cards, one_card, one_raised
        TwoAct(usize, usize, bool),  // one_card, two_card, one_raised
        OneSecond(usize, usize),     // one_card, two_card
        Done(f64),
    }

    /// The terminal where the higher card wins `stake` for player one.
    fn showdown(one_card: usize, two_card: usize, stake: f64) -> Kuhn {
        Kuhn::Done(if one_card > two_card { stake } else { -stake })
    }

    enum Deal {
        One(usize),              // num_cards
        Two(usize, usize, bool), // num_cards, one_card, one_raised
    }

    enum Decide {
        OneFirst(usize, usize),     // num_cards, one_card
        TwoAct(usize, usize, bool), // one_card, two_card, one_raised
        OneSecond(usize, usize),    // one_card, two_card
    }

    impl Game for Kuhn {
        type Action = Action;
        type Infoset = (usize, bool);
        type ChanceInfoset = Infallible;
        type Chance = Deal;
        type Player = Decide;

        fn into_node(self) -> NodeType<Self> {
            match self {
                Kuhn::Done(payoff) => NodeType::Terminal(payoff),
                Kuhn::DealOne(num_cards) => NodeType::Chance(None, Deal::One(num_cards)),
                Kuhn::DealTwo(num_cards, one_card, one_raised) => {
                    NodeType::Chance(None, Deal::Two(num_cards, one_card, one_raised))
                }
                Kuhn::OneFirst(num_cards, one_card) => {
                    NodeType::Player(PlayerNum::One, (one_card, false), Decide::OneFirst(num_cards, one_card))
                }
                Kuhn::TwoAct(one_card, two_card, one_raised) => NodeType::Player(
                    PlayerNum::Two,
                    (two_card, one_raised),
                    Decide::TwoAct(one_card, two_card, one_raised),
                ),
                Kuhn::OneSecond(one_card, two_card) => {
                    NodeType::Player(PlayerNum::One, (one_card, true), Decide::OneSecond(one_card, two_card))
                }
            }
        }
    }

    impl Outcomes<Kuhn> for Deal {
        fn len(&self) -> usize {
            match *self {
                Deal::One(num_cards) => num_cards,
                Deal::Two(num_cards, ..) => num_cards - 1, // player one's card is excluded
            }
        }
        #[allow(clippy::cast_precision_loss)] // num_cards is a handful
        fn get(&self, index: usize) -> (f64, Kuhn) {
            match *self {
                Deal::One(num_cards) => (1.0 / num_cards as f64, Kuhn::OneFirst(num_cards, index)),
                Deal::Two(num_cards, one_card, one_raised) => {
                    let two_card = if index < one_card { index } else { index + 1 };
                    (1.0 / (num_cards - 1) as f64, Kuhn::TwoAct(one_card, two_card, one_raised))
                }
            }
        }
    }

    impl Moves<Kuhn> for Decide {
        fn len(&self) -> usize {
            2
        }
        fn action(&self, index: usize) -> Action {
            match self {
                Decide::OneFirst(..) | Decide::TwoAct(_, _, false) => [Action::Call, Action::Raise][index],
                Decide::TwoAct(_, _, true) | Decide::OneSecond(..) => [Action::Call, Action::Fold][index],
            }
        }
        fn apply(&self, index: usize) -> Kuhn {
            let action = self.action(index);
            match *self {
                Decide::OneFirst(num_cards, one_card) => {
                    Kuhn::DealTwo(num_cards, one_card, action == Action::Raise)
                }
                Decide::TwoAct(one_card, two_card, one_raised) => {
                    if one_raised {
                        // facing the raise: call to a showdown at 2, or fold and concede 1
                        if action == Action::Call { showdown(one_card, two_card, 2.0) } else { Kuhn::Done(1.0) }
                    } else if action == Action::Call {
                        showdown(one_card, two_card, 1.0) // checked down
                    } else {
                        Kuhn::OneSecond(one_card, two_card) // raised back
                    }
                }
                Decide::OneSecond(one_card, two_card) => {
                    // call the re-raise (showdown at 2) or fold (lose 1)
                    if action == Action::Call { showdown(one_card, two_card, 2.0) } else { Kuhn::Done(-1.0) }
                }
            }
        }
    }

    #[test]
    fn vanilla_converges_on_kuhn() {
        // vanilla disarms pruning, so every action stays live and the average converges. Scored as
        // true exploitability on the materialized tree, since the solver's own regret bound is only a
        // Monte-Carlo estimate.
        const CARDS: usize = 3;
        let mut solver = LazySolver::with_params(RegretParams::vanilla(), -2.0, 2.0);
        solver.run(&Kuhn::DealOne(CARDS), 400_000);

        let tree = GameTree::from_game(Kuhn::DealOne(CARDS)).unwrap();
        #[allow(clippy::type_complexity)]
        let named = |player: PlayerNum| -> Vec<((usize, bool), Vec<(Action, f64)>)> {
            let mut strat = Vec::new();
            for card in 0..CARDS {
                for raised in [false, true] {
                    let info = (card, raised);
                    let avg = solver.average(player, &info).unwrap_or_else(|| vec![0.5, 0.5]);
                    // move 0 is always Call; move 1 is Raise acting first, Fold facing a raise
                    let second = if raised { Action::Fold } else { Action::Raise };
                    strat.push((info, vec![(Action::Call, avg[0]), (second, avg[1])]));
                }
            }
            strat
        };
        let strats = tree
            .from_named([named(PlayerNum::One), named(PlayerNum::Two)])
            .unwrap();
        let exploitability = strats.get_info().regret();
        assert!(
            exploitability < 0.01,
            "vanilla did not converge on kuhn: exploitability {exploitability}"
        );
    }
}
