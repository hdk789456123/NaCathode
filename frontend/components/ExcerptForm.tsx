'use client'

import { useState, type FormEvent } from 'react'
import { requestJson } from '@/lib/api/client'

type Reading = {
  material_mention: string
  property: 'specific_capacity' | 'capacity_retention'
  value: number
  unit: string
  c_rate: number | null
  cycle_number: number | null
}

export function ExcerptForm() {
  const [rows, setRows] = useState<Reading[] | null>(null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  function clear() {
    setRows(null)
    setError('')
  }
  async function extract(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    if (busy) return
    const data = new FormData(event.currentTarget)
    const excerpt = String(data.get('excerpt') ?? '').trim()
    clear()
    if (!excerpt) {
      setError('请填写论文原文。')
      return
    }
    setBusy(true)
    try {
      const result = await requestJson<{ measurements: Reading[] }>('/tasks/extract-text', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ property: data.get('property'), excerpt }),
      })
      setRows(result.measurements)
    } catch (e) {
      setError(e instanceof Error ? e.message : '抽取失败')
    } finally {
      setBusy(false)
    }
  }

  return <form onSubmit={extract} onChange={clear} className="space-y-4 text-sm">
    <p className="rounded-xl bg-amber-50 p-3 text-amber-950">
      微调 14B 需单独部署。启用后，提交会将指标和片段发送至百炼，按量计费。结果只在此处展示，不写入图谱。
    </p>
    <fieldset disabled={busy} className="grid gap-4">
      <label>性能指标
        <select name="property" className="mt-1 block w-full rounded-lg border p-2">
          <option value="specific_capacity">比容量 mAh/g</option>
          <option value="capacity_retention">容量保持率 %</option>
        </select>
      </label>
      <label>英文论文片段（最多 1,100 字符）
        <textarea name="excerpt" required maxLength={1100} rows={5}
          className="mt-1 block w-full rounded-lg border p-3"
          placeholder="NFM delivered 120 and 90 mAh/g at 1 and 2 C, respectively." />
      </label>
      <button type="submit" className="rounded-lg bg-slate-900 p-3 text-white disabled:opacity-60">
        {busy ? '正在抽取…' : '提交片段并抽取'}
      </button>
    </fieldset>
    {error && <p role="alert" className="text-red-700">{error}</p>}
    {rows && <section aria-live="polite" className="space-y-2">
      <p>{rows.length ? '微调 14B 抽取结果，请对照原文核对样品和条件。' : '模型未提取到所选指标。'}</p>
      {rows.map((row, index) => (
        <article key={index} className="rounded-xl border p-3">
          <strong>{row.material_mention} · {row.property === 'specific_capacity' ? '比容量' : '容量保持率'} {row.value} {row.unit}</strong>
          <p className="mt-1 text-slate-600">
            倍率 {row.c_rate == null ? '未标注' : row.c_rate + ' C'} · 循环次数 {row.cycle_number ?? '未标注'}
          </p>
        </article>
      ))}
    </section>}
  </form>
}
