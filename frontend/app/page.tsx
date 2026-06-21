"use client";

import { useEffect, useState } from "react";
import { fetchStrategies, runBacktest, StrategyInfo, BacktestResult, PricePoint } from "@/lib/api";
import StrategyForm from "@/components/StrategyForm";
import EquityChart from "@/components/EquityChart";
import MetricsPanel from "@/components/MetricsPanel";
import TradeTable from "@/components/TradeTable";

export default function Home() {
  const [strategies, setStrategies] = useState<StrategyInfo[]>([]);
  const [results, setResults] = useState<BacktestResult[]>([]);
  const [priceData, setPriceData] = useState<PricePoint[]>([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [initError, setInitError] = useState<string | null>(null);

  useEffect(() => {
    fetchStrategies()
      .then(setStrategies)
      .catch(() => setInitError("バックエンドに接続できません。uvicorn app:app を起動してください。"));
  }, []);

  const handleRun = async (payload: Parameters<typeof runBacktest>[0]) => {
    setLoading(true);
    setError(null);
    try {
      const res = await runBacktest(payload);
      setResults(res.results);
      setPriceData(res.price_data ?? []);
    } catch (e: unknown) {
      setError(e instanceof Error ? e.message : "エラーが発生しました");
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="min-h-screen bg-gray-50">
      <header className="bg-white shadow-sm px-6 py-3 flex items-center gap-3">
        <span className="text-xl font-bold text-blue-600">AutoTrade</span>
        <span className="text-sm text-gray-400">FX バックテスト シミュレーター</span>
      </header>

      <main className="max-w-7xl mx-auto px-4 py-6 grid grid-cols-[300px_1fr] gap-6 items-start">
        <aside>
          {initError ? (
            <div className="bg-red-50 border border-red-200 text-red-700 rounded-xl p-4 text-sm">
              {initError}
            </div>
          ) : strategies.length === 0 ? (
            <div className="bg-white rounded-xl shadow p-5 text-gray-400 text-sm">読み込み中...</div>
          ) : (
            <StrategyForm strategies={strategies} onRun={handleRun} loading={loading} />
          )}
        </aside>

        <section className="space-y-6">
          {error && (
            <div className="bg-red-50 border border-red-200 text-red-700 rounded-xl p-4 text-sm">
              {error}
            </div>
          )}

          {results.length === 0 && !loading && !error && (
            <div className="bg-white rounded-xl shadow p-12 text-center text-gray-300 text-sm">
              左の設定を入力して「バックテスト実行」を押してください
            </div>
          )}

          {loading && (
            <div className="bg-white rounded-xl shadow p-12 text-center text-gray-400 text-sm animate-pulse">
              データ取得・バックテスト実行中...
            </div>
          )}

          {results.length > 0 && !loading && (
            <>
              <MetricsPanel results={results} />
              <EquityChart results={results} priceData={priceData} />
              <TradeTable results={results} />
            </>
          )}
        </section>
      </main>
    </div>
  );
}
