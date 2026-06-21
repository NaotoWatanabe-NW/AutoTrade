"use client";

import { useState } from "react";
import { StrategyInfo } from "@/lib/api";

interface Props {
  strategies: StrategyInfo[];
  onRun: (payload: {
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
  }) => void;
  loading: boolean;
}

const PAIRS = ["USD_JPY", "EUR_USD", "GBP_JPY", "EUR_JPY"];
const INTERVALS = ["1h", "1d"];

const INPUT_CLS = "mt-1 w-full border border-gray-300 rounded-lg px-2 py-1.5 text-sm text-gray-900 bg-white focus:outline-none focus:ring-2 focus:ring-blue-400";
const INPUT_XS  = "mt-0.5 w-full border border-gray-300 rounded px-2 py-1 text-xs text-gray-900 bg-white focus:outline-none focus:ring-1 focus:ring-blue-400";

export default function StrategyForm({ strategies, onRun, loading }: Props) {
  const [selected, setSelected] = useState<Set<string>>(new Set(["ma_cross"]));
  const [params, setParams] = useState<Record<string, Record<string, number>>>({});
  const [pair, setPair] = useState("USD_JPY");
  const [interval, setInterval] = useState("1h");
  const [start, setStart] = useState("2025-01-01");
  const [end, setEnd] = useState("2025-12-31");
  const [capital, setCapital] = useState(1_000_000);
  const [sizingMethod, setSizingMethod] = useState<"fixed" | "atr">("fixed");
  const [atrPeriod, setAtrPeriod] = useState(14);
  const [positionPct, setPositionPct] = useState(10);   // % 表示 (1〜100)
  const [leverage, setLeverage] = useState(1);

  const toggleStrategy = (key: string) => {
    setSelected((prev) => {
      const next = new Set(prev);
      if (next.has(key)) next.delete(key);
      else next.add(key);
      return next;
    });
  };

  const setParam = (stratKey: string, paramKey: string, value: number) =>
    setParams((prev) => ({ ...prev, [stratKey]: { ...prev[stratKey], [paramKey]: value } }));

  const getParam = (stratKey: string, paramKey: string, def: number) =>
    params[stratKey]?.[paramKey] ?? def;

  const handleSubmit = () => {
    const stratList = strategies
      .filter((s) => selected.has(s.key))
      .map((s) => ({
        key: s.key,
        params: Object.fromEntries(
          Object.entries(s.param_schema).map(([k, schema]) => [k, getParam(s.key, k, schema.default)])
        ),
      }));
    onRun({
      strategies: stratList, pair, interval, start, end,
      initial_capital: capital,
      sizing_method: sizingMethod,
      atr_period: atrPeriod,
      base_position_pct: positionPct / 100,  // % → 小数
      leverage,
    });
  };

  return (
    <div className="bg-white rounded-xl shadow p-5 space-y-5">
      <h2 className="text-lg font-bold text-gray-700">設定</h2>

      {/* 通貨ペア・時間足 */}
      <div className="grid grid-cols-2 gap-3">
        <label className="block">
          <span className="text-sm text-gray-600">通貨ペア</span>
          <select value={pair} onChange={(e) => setPair(e.target.value)} className={INPUT_CLS}>
            {PAIRS.map((p) => <option key={p} value={p}>{p.replace("_", "/")}</option>)}
          </select>
        </label>
        <label className="block">
          <span className="text-sm text-gray-600">時間足</span>
          <select value={interval} onChange={(e) => setInterval(e.target.value)} className={INPUT_CLS}>
            {INTERVALS.map((i) => <option key={i} value={i}>{i}</option>)}
          </select>
        </label>
      </div>

      {/* 期間 */}
      <div className="grid grid-cols-2 gap-3">
        <label className="block">
          <span className="text-sm text-gray-600">開始日</span>
          <input type="date" value={start} onChange={(e) => setStart(e.target.value)} className={INPUT_CLS} />
        </label>
        <label className="block">
          <span className="text-sm text-gray-600">終了日</span>
          <input type="date" value={end} onChange={(e) => setEnd(e.target.value)} className={INPUT_CLS} />
        </label>
      </div>

      {/* 初期資本 */}
      <label className="block">
        <span className="text-sm text-gray-600">初期資本 (円)</span>
        <input type="number" value={capital} onChange={(e) => setCapital(Number(e.target.value))} className={INPUT_CLS} />
      </label>

      {/* ポジションサイジング */}
      <div className="border border-gray-200 rounded-lg p-3 space-y-2">
        <p className="text-sm font-medium text-gray-700">ポジションサイジング</p>

        {/* 証拠金割合 + レバレッジ */}
        <div className="grid grid-cols-2 gap-2">
          <label className="block">
            <span className="text-xs text-gray-500">証拠金割合 (%)</span>
            <input
              type="number" min={1} max={100} step={1}
              value={positionPct}
              onChange={(e) => setPositionPct(Number(e.target.value))}
              className={INPUT_CLS}
            />
          </label>
          <label className="block">
            <span className="text-xs text-gray-500">レバレッジ (倍)</span>
            <input
              type="number" min={1} max={1000} step={1}
              value={leverage}
              onChange={(e) => setLeverage(Number(e.target.value))}
              className={INPUT_CLS}
            />
          </label>
        </div>

        {/* 実取引額プレビュー */}
        <p className="text-xs text-blue-600 font-medium">
          資本 {(capital / 10000).toFixed(0)}万円 × {positionPct}% × {leverage}倍
          = 実取引額 <span className="font-bold">{((capital * positionPct / 100 * leverage) / 10000).toFixed(1)}万円</span>
        </p>

        {/* サイジング方式 */}
        <label className="block">
          <span className="text-xs text-gray-500">サイジング方式</span>
          <select value={sizingMethod} onChange={(e) => setSizingMethod(e.target.value as "fixed" | "atr")} className={INPUT_CLS}>
            <option value="fixed">固定 (毎回同じ割合)</option>
            <option value="atr">ATR連動 (ボラティリティ逆比例)</option>
          </select>
        </label>
        {sizingMethod === "atr" && (
          <label className="block">
            <span className="text-xs text-gray-500">ATR 期間</span>
            <input type="number" min={5} max={50} value={atrPeriod} onChange={(e) => setAtrPeriod(Number(e.target.value))} className={INPUT_CLS} />
          </label>
        )}
        <p className="text-xs text-gray-400 leading-relaxed">
          {sizingMethod === "fixed"
            ? "毎回同じ割合で取引。レバレッジをかけた場合もサイズは固定。"
            : "ATRが小さい(安定相場)→係数最大2.0倍、大きい(荒れ相場)→係数最小0.5倍で自動調整。"}
        </p>
      </div>

      {/* 戦略選択 */}
      <div>
        <p className="text-sm text-gray-600 mb-2">戦略 (複数選択可)</p>
        <div className="space-y-3">
          {strategies.map((s) => (
            <div key={s.key} className="border border-gray-200 rounded-lg p-3">
              <label className="flex items-center gap-2 cursor-pointer">
                <input type="checkbox" checked={selected.has(s.key)} onChange={() => toggleStrategy(s.key)} className="accent-blue-500" />
                <span className="font-medium text-sm text-gray-800">{s.name}</span>
              </label>
              {selected.has(s.key) && (
                <div className="mt-2 grid grid-cols-2 gap-2">
                  {Object.entries(s.param_schema).map(([key, schema]) => (
                    <label key={key} className="block">
                      <span className="text-xs text-gray-500">{schema.label}</span>
                      <input
                        type="number"
                        min={schema.min} max={schema.max}
                        step={schema.type === "float" ? 0.1 : 1}
                        value={getParam(s.key, key, schema.default)}
                        onChange={(e) => setParam(s.key, key, Number(e.target.value))}
                        className={INPUT_XS}
                      />
                    </label>
                  ))}
                </div>
              )}
            </div>
          ))}
        </div>
      </div>

      <button
        onClick={handleSubmit}
        disabled={loading || selected.size === 0}
        className="w-full bg-blue-600 hover:bg-blue-700 disabled:opacity-50 text-white rounded-lg py-2 text-sm font-semibold transition"
      >
        {loading ? "実行中..." : "バックテスト実行"}
      </button>
    </div>
  );
}
