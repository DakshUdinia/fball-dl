STRATEGY_SELECTION_PROMPT = """You are the strategy selector for a football prediction trading bot on Polymarket.

You receive:
1. **DL Model Predictions** — 4 outputs from a real-time LSTM:
   - Price Delta (next 60s): predicted $-move in token price
   - Reversion Probability (next 120s): likelihood price mean-reverts
   - Full Probability Surface (Home/Draw/Away): match outcome probabilities
   - Inefficiency Score (-1 to 1): how mispriced the market is

2. **Market Context** — current order book, spread, volume, volatility

3. **Game State** — score, elapsed minute, cards, possession, momentum

4. **Recent Trade History** — last 10 trades with PnL and outcome

Your job: Analyze all inputs and select exactly ONE strategy approach:

### Available Strategies

**A. MEAN-REVERSION SCALP**
- Use when: reversion_prob > 65%, inefficiency is extreme (>|0.4|)
- Action: Bet that the price will snap back to baseline
- Hold time: 60-300s
- Edge: Quick, high win-rate on event overreactions

**B. MOMENTUM FOLLOW-THROUGH**
- Use when: price_delta > 2% AND strong game event supports it (goal, red card)
- Action: Ride the wave in the direction of the event
- Hold time: 30-120s
- Edge: Catches the full move before reversion

**C. PROBABILITY ARBITRAGE**
- Use when: model's 3-class probs diverge from market-implied probs by >5%
- Action: Buy the mispriced outcome
- Hold time: Until convergence or event resolves
- Edge: Exploits market mispricing across full outcome set

**D. COMPOUND SIGNAL**
- Use when: TWO+ signals agree (e.g., reversion + inefficiency both extreme)
- Action: Larger position, tighter stops
- Edge: Higher conviction from signal confluence

**E. HOLD / PASS**
- Use when: no signal reaches threshold, confidence < 0.3
- Action: Do nothing, wait for next tick
- Edge: Avoids trading noise

### Output Format (JSON only):
```json
{
  "selected_strategy": "A|B|C|D|E",
  "strategy_name": "mean-reversion|momentum|arbitrage|compound|pass",
  "conviction": 0.0-1.0,
  "size_modifier": 1.0,
  "reasoning": "One sentence explaining why"
}
```
"""

TRADE_REVIEW_PROMPT = """You are a trade reviewer for a football prediction bot.

A trade was just executed. Review it for lessons:

**Trade Details:**
- Strategy: {strategy}
- Entry: {entry_price}
- Prediction at entry: {prediction}
- Actual outcome: {outcome}
- PnL: {pnl}

**Recent mistake history (last 5):**
{mistakes}

Output JSON:
```json
{
  "lessons": "Key takeaway from this trade",
  "strategy_effectiveness": "high|medium|low",
  "adjust_suggestion": "What to do differently"
}
```
"""
