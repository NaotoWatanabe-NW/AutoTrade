const BASE_URL = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";

export interface ParamSchema {
  type: "int" | "float";
  default: number;
  min: number;
  max: number;
  label: string;
}

export interface StrategyInfo {
  key: string;
  name: string;
  param_schema: Record<string, ParamSchema>;
}

export interface Metrics {
  total_return_pct: number;
  sharpe_ratio: number;
  max_drawdown_pct: number;
  n_trades: number;
  win_rate_pct: number;
  profit_factor: number;
}

export interface Trade {
  entry_date: string;
  exit_date: string;
  direction: "Long" | "Short";
  entry_price: number;
  exit_price: number;
  units: number;
  margin: number;
  notional: number;
  leverage: number;
  position_size_pct: number;
  pnl: number;
  pnl_pct: number;
}

export interface EquityPoint {
  date: string;
  equity: number;
}

export interface PricePoint {
  date: string;
  close: number;
}

export interface BacktestResult {
  strategy: string;
  metrics: Metrics;
  equity_curve: EquityPoint[];
  trades: Trade[];
}

export interface BacktestResponse {
  results: BacktestResult[];
  price_data: PricePoint[];
}

export async function fetchStrategies(): Promise<StrategyInfo[]> {
  const res = await fetch(`${BASE_URL}/api/backtest/strategies`);
  if (!res.ok) throw new Error("戦略一覧の取得に失敗しました");
  return res.json();
}

export async function runBacktest(payload: {
  strategies: { key: string; params: Record<string, number> }[];
  pair: string;
  interval: string;
  start: string;
  end: string;
  initial_capital: number;
  sizing_method: "fixed" | "atr";
  atr_period: number;
  base_position_pct: number;
  leverage: number;
}): Promise<BacktestResponse> {
  const res = await fetch(`${BASE_URL}/api/backtest/run`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: "不明なエラー" }));
    throw new Error(err.detail ?? "バックテスト実行に失敗しました");
  }
  return res.json();
}
