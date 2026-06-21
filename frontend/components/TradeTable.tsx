"use client";

import { useState } from "react";
import { BacktestResult, Trade } from "@/lib/api";

const COLORS = ["#3b82f6", "#10b981", "#f59e0b", "#ef4444"];
const PAGE_SIZE = 20;

interface Props {
  results: BacktestResult[];
}

export default function TradeTable({ results }: Props) {
  const [activeIdx, setActiveIdx] = useState(0);
  const [page, setPage] = useState(0);

  const result = results[activeIdx];
  const trades = result?.trades ?? [];
  const paged = trades.slice(page * PAGE_SIZE, (page + 1) * PAGE_SIZE);
  const total = trades.length;

  const fmtDate  = (s: string) => s.slice(0, 16).replace("T", " ");
  const fmtPrice = (v: number) => v.toFixed(3);
  const fmtJpy   = (v: number) =>
    v.toLocaleString("ja-JP", { maximumFractionDigits: 0 });

  return (
    <div className="bg-white rounded-xl shadow p-5">
      <div className="flex items-center justify-between mb-4">
        <h2 className="text-lg font-bold text-gray-700">取引履歴</h2>
        <div className="flex gap-2">
          {results.map((r, i) => (
            <button
              key={i}
              onClick={() => { setActiveIdx(i); setPage(0); }}
              className="text-xs px-3 py-1 rounded-full border font-medium transition"
              style={{
                background: activeIdx === i ? COLORS[i % COLORS.length] : "transparent",
                color: activeIdx === i ? "#fff" : COLORS[i % COLORS.length],
                borderColor: COLORS[i % COLORS.length],
              }}
            >
              {r.strategy}
            </button>
          ))}
        </div>
      </div>

      <div className="overflow-x-auto">
        <table className="w-full text-xs">
          <thead>
            <tr className="border-b text-gray-500">
              <th className="text-left py-1.5 pr-2">エントリー</th>
              <th className="text-left py-1.5 pr-2">決済</th>
              <th className="text-center py-1.5 pr-2">方向</th>
              <th className="text-right py-1.5 pr-2">エントリー価格</th>
              <th className="text-right py-1.5 pr-2">決済価格</th>
              <th className="text-right py-1.5 pr-2">数量 (単位)</th>
              <th className="text-right py-1.5 pr-2">証拠金 (円)</th>
              <th className="text-right py-1.5 pr-2">実取引額 (円)</th>
              <th className="text-right py-1.5 pr-2">倍率</th>
              <th className="text-right py-1.5 pr-2">損益 (円)</th>
              <th className="text-right py-1.5">損益率</th>
            </tr>
          </thead>
          <tbody>
            {paged.map((t: Trade, i) => (
              <tr key={i} className="border-b last:border-0 hover:bg-gray-50">
                <td className="py-1.5 pr-2 font-mono text-gray-700">{fmtDate(t.entry_date)}</td>
                <td className="py-1.5 pr-2 font-mono text-gray-700">{fmtDate(t.exit_date)}</td>
                <td className="py-1.5 pr-2 text-center">
                  <span className={`px-1.5 py-0.5 rounded text-white ${t.direction === "Long" ? "bg-emerald-500" : "bg-red-400"}`}>
                    {t.direction === "Long" ? "買" : "売"}
                  </span>
                </td>
                <td className="py-1.5 pr-2 text-right font-mono text-gray-800">{fmtPrice(t.entry_price)}</td>
                <td className="py-1.5 pr-2 text-right font-mono text-gray-800">{fmtPrice(t.exit_price)}</td>
                <td className="py-1.5 pr-2 text-right font-mono text-gray-800">{fmtJpy(t.units)}</td>
                <td className="py-1.5 pr-2 text-right font-mono text-gray-800">¥{fmtJpy(t.margin)}</td>
                <td className="py-1.5 pr-2 text-right font-mono text-gray-800">¥{fmtJpy(t.notional)}</td>
                <td className="py-1.5 pr-2 text-right text-gray-600">{t.leverage}x</td>
                <td className={`py-1.5 pr-2 text-right font-mono font-medium ${t.pnl >= 0 ? "text-emerald-600" : "text-red-500"}`}>
                  {t.pnl >= 0 ? "+" : ""}¥{fmtJpy(t.pnl)}
                </td>
                <td className={`py-1.5 text-right font-mono ${t.pnl_pct >= 0 ? "text-emerald-600" : "text-red-500"}`}>
                  {t.pnl_pct >= 0 ? "+" : ""}{t.pnl_pct.toFixed(2)}%
                </td>
              </tr>
            ))}
            {paged.length === 0 && (
              <tr>
                <td colSpan={11} className="py-6 text-center text-gray-400">取引なし</td>
              </tr>
            )}
          </tbody>
        </table>
      </div>

      {total > PAGE_SIZE && (
        <div className="flex items-center justify-between mt-3 text-xs text-gray-500">
          <span>{total}件中 {page * PAGE_SIZE + 1}〜{Math.min((page + 1) * PAGE_SIZE, total)}件</span>
          <div className="flex gap-2">
            <button onClick={() => setPage((p) => Math.max(0, p - 1))} disabled={page === 0} className="px-2 py-1 border rounded disabled:opacity-40">前</button>
            <button onClick={() => setPage((p) => p + 1)} disabled={(page + 1) * PAGE_SIZE >= total} className="px-2 py-1 border rounded disabled:opacity-40">次</button>
          </div>
        </div>
      )}
    </div>
  );
}
