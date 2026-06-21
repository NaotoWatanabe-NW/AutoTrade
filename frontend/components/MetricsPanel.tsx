"use client";

import { BacktestResult } from "@/lib/api";

const COLORS = ["#3b82f6", "#10b981", "#f59e0b", "#ef4444"];

interface Props {
  results: BacktestResult[];
}

const fmt = (v: number, digits = 2) => v.toFixed(digits);

export default function MetricsPanel({ results }: Props) {
  const rows = [
    { key: "total_return_pct", label: "総収益率",       unit: "%",   digits: 2 },
    { key: "sharpe_ratio",     label: "シャープレシオ", unit: "",    digits: 3 },
    { key: "max_drawdown_pct", label: "最大ドローダウン", unit: "%", digits: 2 },
    { key: "n_trades",         label: "取引回数",       unit: "回",  digits: 0 },
    { key: "win_rate_pct",     label: "勝率",           unit: "%",   digits: 1 },
    { key: "profit_factor",    label: "プロフィットファクター", unit: "", digits: 3 },
  ] as const;

  return (
    <div className="bg-white rounded-xl shadow p-5 overflow-x-auto">
      <h2 className="text-lg font-bold text-gray-700 mb-4">パフォーマンス指標</h2>
      <table className="w-full text-sm">
        <thead>
          <tr className="border-b">
            <th className="text-left py-1 pr-4 text-gray-400 font-normal">指標</th>
            {results.map((r, i) => (
              <th
                key={i}
                className="text-right py-1 px-3 font-semibold"
                style={{ color: COLORS[i % COLORS.length] }}
              >
                {r.strategy}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map(({ key, label, unit, digits }) => (
            <tr key={key} className="border-b last:border-0 hover:bg-gray-50">
              <td className="py-1.5 pr-4 text-gray-500">{label}</td>
              {results.map((r, i) => {
                const raw = r.metrics[key] as number;
                const isReturn = key === "total_return_pct";
                const color = isReturn
                  ? raw >= 0 ? "text-emerald-600" : "text-red-500"
                  : "text-gray-800";
                return (
                  <td key={i} className={`text-right py-1.5 px-3 font-mono ${color}`}>
                    {digits === 0 ? raw : fmt(raw, digits)}{unit}
                  </td>
                );
              })}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
