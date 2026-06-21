"use client";

import {
  ComposedChart,
  Line,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  Legend,
  ResponsiveContainer,
} from "recharts";
import { BacktestResult, PricePoint } from "@/lib/api";

const COLORS = ["#3b82f6", "#10b981", "#f59e0b", "#ef4444"];
const RATE_COLOR = "#94a3b8";

interface Props {
  results: BacktestResult[];
  priceData: PricePoint[];
}

function mergeData(results: BacktestResult[], priceData: PricePoint[]) {
  const map = new Map<string, Record<string, number>>();

  // レートデータを先にセット
  for (const { date, close } of priceData) {
    map.set(date, { rate: close });
  }

  // 各戦略の equity を追加
  for (const r of results) {
    for (const { date, equity } of r.equity_curve) {
      const row = map.get(date) ?? {};
      row[r.strategy] = equity;
      map.set(date, row);
    }
  }

  return Array.from(map.entries())
    .sort(([a], [b]) => (a < b ? -1 : 1))
    .map(([date, vals]) => ({ date, ...vals }));
}

const fmtJpy = (v: number) =>
  new Intl.NumberFormat("ja-JP", { style: "currency", currency: "JPY", maximumFractionDigits: 0 }).format(v);

export default function EquityChart({ results, priceData }: Props) {
  const data = mergeData(results, priceData);

  return (
    <div className="bg-white rounded-xl shadow p-5">
      <h2 className="text-lg font-bold text-gray-700 mb-4">資産曲線 / レート</h2>
      <ResponsiveContainer width="100%" height={380}>
        <ComposedChart data={data} margin={{ top: 4, right: 60, left: 16, bottom: 0 }}>
          <CartesianGrid strokeDasharray="3 3" stroke="#f0f0f0" />
          <XAxis
            dataKey="date"
            tick={{ fontSize: 11 }}
            tickFormatter={(v: string) => v.slice(0, 7)}
            interval="preserveStartEnd"
          />
          {/* 左軸: 資産 */}
          <YAxis
            yAxisId="equity"
            tickFormatter={(v: number) => `¥${(v / 10000).toFixed(0)}万`}
            tick={{ fontSize: 11 }}
            width={72}
          />
          {/* 右軸: レート */}
          <YAxis
            yAxisId="rate"
            orientation="right"
            tickFormatter={(v: number) => v.toFixed(2)}
            tick={{ fontSize: 11, fill: RATE_COLOR }}
            width={56}
            label={{ value: "レート", angle: 90, position: "insideRight", offset: 12, fill: RATE_COLOR, fontSize: 11 }}
          />
          <Tooltip
            formatter={(value, name) => {
              if (name === "レート") return [`${Number(value).toFixed(3)}`, name];
              return [fmtJpy(Number(value)), name];
            }}
          />
          <Legend />
          {/* レートライン */}
          <Line
            yAxisId="rate"
            type="monotone"
            dataKey="rate"
            name="レート"
            stroke={RATE_COLOR}
            dot={false}
            strokeWidth={1}
            strokeDasharray="4 2"
          />
          {/* 各戦略の資産曲線 */}
          {results.map((r, i) => (
            <Line
              key={r.strategy}
              yAxisId="equity"
              type="monotone"
              dataKey={r.strategy}
              stroke={COLORS[i % COLORS.length]}
              dot={false}
              strokeWidth={2}
            />
          ))}
        </ComposedChart>
      </ResponsiveContainer>
    </div>
  );
}
