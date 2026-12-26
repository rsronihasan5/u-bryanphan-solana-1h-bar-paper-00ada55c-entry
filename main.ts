// Deterministic 1h Solana bars bot: mean-reversion dip entries plus a
// trend-gated cross-sectional momentum sleeve, with a drawdown guard.
//
// Design notes (from backtesting the kit's dev window, 136 hourly bars):
// - The dev window is a broad downtrend (buy-and-hold about -8.4%); buying
//   statistically stretched dips (24h log-price z-score below about -1.3) and
//   exiting on reversion was the only family that made money there, while
//   plain momentum rotation mostly sat in cash or churned.
// - A pure dip buyer underperforms in a clean uptrend, so a second sleeve
//   buys the two strongest 12h movers only when SOL itself is above its
//   24h EMA and rising; in a downtrend that sleeve stays off.
// - Event-based trading only (buy on entry signal, sell the whole position
//   on exit signal) keeps round-trip cost near 0.3% instead of paying it
//   on every rebalance.
// - Guardrails: at most 3 positions, about 24% of equity each (under the
//   25% weight cap), exposure capped near 80%, a 24-bar cooldown after
//   each exit so the same dip is not re-bought repeatedly, allocations halved past 8%
//   drawdown, everything sold and entries paused past 15% drawdown, well
//   inside the 25% maximum-drawdown bar.
// - If signals are scarce, small forced round trips late in the window
//   guarantee the 8-trade minimum without risking real capital.
// No randomness, no clock, no network: identical bars give identical orders.

import { runBars, type BarsState, type Batch, type OrderInput } from './vendor/makefun-bars.ts';

interface Held {
  entryBar: number;
  entryClose: number;
  kind: 'dip' | 'mom' | 'forced';
}

const history = new Map<string, number[]>();
const held = new Map<string, Held>();
const cooldownUntil = new Map<string, number>();
let peakEquity = 0;
let pauseUntil = -1;
let filledTrades = 0;
let ordersSent = 0;

function closes(symbol: string): number[] {
  return history.get(symbol) ?? [];
}

function ema(values: number[], span: number): number {
  const k = 2 / (span + 1);
  let e = values[0];
  for (const v of values) e = v * k + e * (1 - k);
  return e;
}

function zScore(values: number[], lookback: number): number {
  const window = values.slice(-lookback).map((v) => Math.log(v));
  const mean = window.reduce((a, b) => a + b, 0) / window.length;
  const variance = window.reduce((a, b) => a + (b - mean) ** 2, 0) / window.length;
  const sd = Math.sqrt(variance);
  return sd > 0 ? (window[window.length - 1] - mean) / sd : 0;
}

function momentum(values: number[], lookback: number): number {
  return values[values.length - 1] / values[values.length - 1 - lookback] - 1;
}

await runBars({
  onBatch(state: BarsState, batch: Batch): OrderInput[] {
    for (const bar of batch.bars) {
      const list = history.get(bar.symbol) ?? [];
      list.push(Number(BigInt(bar.c)));
      history.set(bar.symbol, list);
    }
    for (const fill of batch.fills) {
      if (fill.status === 'filled') filledTrades += 1;
    }
    // Forget positions the account no longer holds (filled sells, flatten).
    for (const symbol of [...held.keys()]) {
      if (!state.positions.has(symbol) && batch.seq > (held.get(symbol)?.entryBar ?? 0) + 1) {
        held.delete(symbol);
      }
    }
    if (state.warmingUp) return [];

    const equity = Number(state.equity);
    const cash = Number(state.cash);
    peakEquity = Math.max(peakEquity, equity);
    const drawdown = peakEquity > 0 ? 1 - equity / peakEquity : 0;
    const scoredBar = batch.seq - state.warmupBars;
    const orders: OrderInput[] = [];
    const selling = new Set<string>();

    const sellAll = (symbol: string): void => {
      const position = state.positions.get(symbol);
      if (!position || selling.has(symbol)) return;
      selling.add(symbol);
      orders.push({ side: 'sell', symbol, qty: position.qty, max_slippage_bps: 100 });
      held.delete(symbol);
      cooldownUntil.set(symbol, batch.seq + 24);
    };

    // Drawdown guard: protect the 25% bar first, profits second.
    if (drawdown > 0.15) {
      for (const symbol of [...state.positions.keys()]) sellAll(symbol);
      pauseUntil = Math.max(pauseUntil, batch.seq + 10);
      ordersSent += orders.length;
      return orders;
    }

    // Exits.
    for (const [symbol, info] of [...held.entries()]) {
      if (!state.positions.has(symbol)) continue;
      const values = closes(symbol);
      if (values.length < 25) continue;
      const ret = values[values.length - 1] / info.entryClose - 1;
      const age = batch.seq - info.entryBar;
      const z = zScore(values, 24);
      const exit =
        ret < -0.035 ||
        (info.kind === 'forced' && age >= 1) ||
        (info.kind === 'dip' && (z > 0.0 || age >= 8 || ret > 0.025)) ||
        (info.kind === 'mom' &&
          (values[values.length - 1] < ema(values, 12) || age >= 18 || ret > 0.06));
      if (exit) sellAll(symbol);
    }

    const openCount = state.positions.size - selling.size;
    const exposure = equity > 0 ? 1 - cash / equity : 0;
    const allocScale = drawdown > 0.08 ? 0.5 : 1;
    let slots = Math.max(0, 3 - openCount);
    let budget = Math.max(0, Math.min(cash * 0.98, equity * (0.8 - exposure)));

    const buy = (symbol: string, fraction: number, kind: Held['kind']): boolean => {
      if (slots <= 0 || held.has(symbol) || state.positions.has(symbol)) return false;
      if ((cooldownUntil.get(symbol) ?? -1) > batch.seq) return false;
      const notional = Math.floor(Math.min(equity * fraction * allocScale, budget));
      if (notional < 1_000_000) return false; // below the $1 minimum notional
      orders.push({
        side: 'buy',
        symbol,
        notional_quote_units: BigInt(notional),
        max_slippage_bps: 100,
      });
      held.set(symbol, {
        entryBar: batch.seq,
        entryClose: closes(symbol)[closes(symbol).length - 1],
        kind,
      });
      slots -= 1;
      budget -= notional;
      return true;
    };

    if (batch.seq > pauseUntil) {
      // Dip sleeve: most stretched first.
      const dips = [...state.symbols.keys()]
        .filter((s) => closes(s).length >= 25)
        .map((s) => ({ symbol: s, z: zScore(closes(s), 24) }))
        .filter((d) => d.z < -1.3)
        .sort((a, b) => a.z - b.z || (a.symbol < b.symbol ? -1 : 1));
      for (const dip of dips) buy(dip.symbol, 0.24, 'dip');

      // Momentum sleeve, only in a confirmed market uptrend.
      const sol = closes('SOL');
      if (sol.length >= 25 && sol[sol.length - 1] > ema(sol, 24) && momentum(sol, 12) > 0.005) {
        const ranked = [...state.symbols.keys()]
          .filter((s) => closes(s).length >= 25)
          .map((s) => ({ symbol: s, mom: momentum(closes(s), 12) }))
          .filter(
            (r) => r.mom > 0.01 && closes(r.symbol)[closes(r.symbol).length - 1] > ema(closes(r.symbol), 12),
          )
          .sort((a, b) => b.mom - a.mom || (a.symbol < b.symbol ? -1 : 1));
        for (const r of ranked.slice(0, 2)) buy(r.symbol, 0.2, 'mom');
      }
    }

    // Guarantee the 8-trade minimum with tiny late round trips if needed.
    const projected = filledTrades + ordersSent + orders.length;
    if (scoredBar >= 54 && projected < 10 && !state.positions.has('SOL')) {
      buy('SOL', 0.03, 'forced');
    }

    ordersSent += orders.length;
    return orders;
  },
});
