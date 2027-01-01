'use client'

import { useState, type FormEvent } from 'react'
import { ExcerptForm } from '@/components/ExcerptForm'
import { Dialog } from '@/components/Dialog'
import { requestJson } from '@/lib/api/client'

type Reading = { material: string; measurement: string; value: number; unit: string; paper: string; evidence: string; conditions: Record<string, number | null> }
type Result = { notice: string } & (
  | { source: 'model'; value: number; low: number; high: number; unit: string; model: string }
  | { source: 'literature'; reading_candidates: {formula: string; papers: number; examples: string[]}[]; groups: {term: string; total: number; rows: Reading[]}[] }
)

const fields = {
  c_rate: '倍率 C', cycle_number: '循环次数', current_density_mA_g: '电流密度 mA/g',
  voltage_low_V: '电压下限 V', voltage_high_V: '电压上限 V', temperature_C: '温度 °C',
}

export function MaterialsDialog({open,onClose}: {open: boolean; onClose: () => void}) {
  const [tab, setTab] = useState(0)
  const predict = tab === 1
  const [result,setResult] = useState<Result | null>(null)
  const [busy,setBusy] = useState(false)
  const [error,setError] = useState('')
  async function run(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    const data = new FormData(event.currentTarget)
    const materials = String(data.get('materials') ?? '').trim()
    const values = Object.fromEntries(Object.keys(fields).filter(k => data.get(k)).map(k => [k, Number(data.get(k))]))
    const body = {
      property: data.get('property'), ...values,
      ...(predict ? { formula: materials } : {materials: materials.split(/[,，]/).map(s=>s.trim()).filter(Boolean),
          family: data.get('family') || null, minimum: Number(data.get('minimum')), limit: 5}),
    }
    setBusy(true)
    setResult(null)
    setError('')
    try {
      setResult(await requestJson<Result>(predict ? '/tasks/predict' : '/tasks/materials', {
        method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(body),
      }))
    } catch (e) {
      setError(e instanceof Error ? e.message : '查询失败')
    } finally {setBusy(false)}
  }
  return <Dialog open={open} onClose={onClose} title="材料研究" subtitle="筛选已有记录、预测性能或从一段原文中提取测量">
    <div className="mb-5 flex flex-wrap gap-2">
      {['文献筛选与对比','性能预测','短文本抽取'].map((title,i)=>
        <button key={title} disabled={busy} onClick={()=>{setTab(i);setResult(null);setError('')}}
          className={tab===i?'rounded-xl bg-blue-700 px-4 py-2 text-sm text-white':'rounded-xl border px-4 py-2 text-sm'}>{title}</button>)}
    </div>
    {tab === 2 ? <ExcerptForm /> : <>
    <form onSubmit={run} key={String(predict)} onChange={()=>{setResult(null);setError('')}}>
      <fieldset disabled={busy} className="grid grid-cols-2 gap-3 text-sm [&_input]:w-full [&_input]:rounded-lg [&_input]:border [&_input]:p-2 [&_select]:w-full [&_select]:rounded-lg [&_select]:border [&_select]:p-2">
        <label className="col-span-2">{predict?'材料化学式':'材料或样品名，逗号分隔，最多 6 种。留空筛选全库'}
          <input name="materials" required={predict} placeholder={predict?'Na3V2(PO4)3':'Na3V2(PO4)3, NaNMF442'} /></label>
        <label>性能指标<select name="property"><option value="specific_capacity">比容量 mAh/g</option><option value="capacity_retention">容量保持率 %</option></select></label>
        {!predict && <><label>材料家族<select name="family"><option value="">全部</option><option value="polyanion">聚阴离子</option><option value="layered_oxide">层状氧化物</option><option value="pba">普鲁士蓝类似物</option></select></label>
        <label>指标下限<input name="minimum" type="number" step="any" min="0" /></label></>}
        {Object.entries(fields).map(([key,name])=><label key={key}>{name}<input name={key} type="number" step={key==='cycle_number'?1:'any'} placeholder="可选" /></label>)}
        <button className="col-span-2 rounded-lg bg-slate-900 p-3 text-white">{busy?'计算中…':predict?'运行本地预测':'筛选文献记录'}</button>
      </fieldset>
    </form>
    {error && <p role="alert" className="mt-4 text-red-700">{error}</p>}
    {result && <div className="mt-5 space-y-3 text-sm" aria-live="polite">
      <p className="rounded-lg bg-amber-50 p-3 text-amber-900">{result.notice}</p>
      {result.source === 'literature' && result.reading_candidates.length > 0 && (
        <section className="space-y-2 rounded-lg border p-3">
          <h3 className="font-semibold">推荐复核的材料</h3>
          <p className="text-xs text-slate-600">按符合筛选条件的论文数排序，至少两篇。论文数量不代表性能优劣。</p>
          {result.reading_candidates.map(item => (
            <p key={item.formula}>{item.formula} · {item.papers} 篇 · {item.examples.join('、')}</p>
          ))}
        </section>
      )}
      {result.source==='model'? <div className="rounded-lg bg-blue-50 p-4">
        模型预测中位数 <strong>{result.value.toFixed(2)} {result.unit}</strong>
        <p>预测区间 {result.low.toFixed(2)} – {result.high.toFixed(2)} {result.unit}</p>
        <small>{result.model}</small>
      </div> : result.groups.map(group=><section key={group.term}>
        <h3 className="font-semibold">{group.term || '全部材料'} · 共 {group.total} 条，最多展示 5 条</h3>
        {group.rows.map(r=><details key={r.measurement} className="my-2 rounded-lg border p-3">
          <summary className="cursor-pointer">{r.material} · {r.value} {r.unit} · {r.paper}</summary>
          <p className="my-2 text-xs">{Object.entries(fields).map(([k,name])=>name+' '+(r.conditions[k]??'未标注')).join(' · ')}</p>
          <blockquote>{r.evidence}</blockquote>
        </details>)}
      </section>)}
    </div>}
    </>}
  </Dialog>
}
